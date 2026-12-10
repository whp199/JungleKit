# SPDX-License-Identifier: AGPL-3.0-or-later
"""Virtual terminal replay verification for Canvas + AnsiEncoder.

Replays raw ANSI escape streams into a strict 24-bit VT100 emulator and asserts
exact cell-by-cell equivalence with Canvas across full frames, partial diffs,
half-blocks, overlays, resizes, and 1-row self-heal recovery.

Run with: python3 -I tests/vterm_check.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# The listening switches of junglekit/audio/tracks.py are the caller's business, not a test's
for _switch in ("JUNGLEKIT_SAMPLES", "JUNGLEKIT_WRITTEN"):
    os.environ.pop(_switch, None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.canvas import AnsiEncoder, Canvas


class VTerm:
    """Minimal strict 24-bit ANSI virtual terminal."""

    def __init__(self, w: int, h: int):
        self.resize(w, h)

    def resize(self, w: int, h: int):
        self.w = w
        self.h = h
        self.ch = np.full((h, w), " ", dtype="<U1")
        self.fg = np.zeros((h, w, 3), dtype=np.int16)
        self.bg = np.zeros((h, w, 3), dtype=np.int16)
        self.cx = 0
        self.cy = 0
        self.cur_fg = (255, 255, 255)
        self.cur_bg = (0, 0, 0)
        self.sync_depth = 0

    def feed(self, stream: str):
        i = 0
        n = len(stream)
        while i < n:
            c = stream[i]
            if c == "\x1b":
                assert i + 1 < n and stream[i + 1] == "[", f"Unsupported non-CSI escape at {i}: {stream[i:i+8]!r}"
                j = i + 2
                while j < n and not ("@" <= stream[j] <= "~"):
                    j += 1
                assert j < n, "Unterminated CSI sequence"
                params = stream[i + 2 : j]
                cmd = stream[j]
                self._exec_csi(params, cmd)
                i = j + 1
            else:
                code = ord(c)
                assert code >= 0x20 and code != 0x7F and not (0x80 <= code <= 0x9F), (
                    f"Illegal control character {c!r} ({hex(code)}) in ANSI stream"
                )
                if 0 <= self.cy < self.h and 0 <= self.cx < self.w:
                    self.ch[self.cy, self.cx] = c
                    self.fg[self.cy, self.cx] = self.cur_fg
                    self.bg[self.cy, self.cx] = self.cur_bg
                # No autowrap (?7l): clamp or advance
                if self.cx < self.w:
                    self.cx += 1
                i += 1
        assert self.sync_depth == 0, f"Unbalanced ?2026h/?2026l sync depth: {self.sync_depth}"

    def _exec_csi(self, params: str, cmd: str):
        if params.startswith("?"):
            mode = params[1:]
            if mode == "2026" and cmd == "h":
                self.sync_depth += 1
                return
            if mode == "2026" and cmd == "l":
                self.sync_depth -= 1
                return
            if mode in ("25", "7", "1049") and cmd in ("h", "l"):
                return
            raise AssertionError(f"Unexpected private CSI ?{mode}{cmd}")

        if cmd in ("H", "f"):
            parts = params.split(";") if params else []
            r = int(parts[0]) if len(parts) >= 1 and parts[0] else 1
            c = int(parts[1]) if len(parts) >= 2 and parts[1] else 1
            self.cy = max(0, min(self.h - 1, r - 1))
            self.cx = max(0, min(self.w - 1, c - 1))
        elif cmd == "J":
            if params in ("", "2"):
                self.ch[:] = " "
                self.fg[:] = self.cur_fg
                self.bg[:] = self.cur_bg
        elif cmd == "K":
            self.ch[self.cy, self.cx :] = " "
            self.fg[self.cy, self.cx :] = self.cur_fg
            self.bg[self.cy, self.cx :] = self.cur_bg
        elif cmd == "m":
            nums = [int(p) if p else 0 for p in params.split(";")] if params else [0]
            k = 0
            while k < len(nums):
                code = nums[k]
                if code == 0:
                    self.cur_fg = (255, 255, 255)
                    self.cur_bg = (0, 0, 0)
                    k += 1
                elif code == 38 and k + 4 < len(nums) and nums[k + 1] == 2:
                    self.cur_fg = (nums[k + 2], nums[k + 3], nums[k + 4])
                    k += 5
                elif code == 48 and k + 4 < len(nums) and nums[k + 1] == 2:
                    self.cur_bg = (nums[k + 2], nums[k + 3], nums[k + 4])
                    k += 5
                else:
                    raise AssertionError(f"Unsupported SGR sequence: \\x1b[{params}m")
        else:
            raise AssertionError(f"Unsupported CSI command: \\x1b[{params}{cmd}")


def _encode(enc: AnsiEncoder, cv: Canvas) -> str:
    if hasattr(enc, "encode"):
        out = enc.encode(cv)
    else:
        out = enc.render(cv)
    return out.decode("utf-8") if isinstance(out, bytes) else out


def _assert_matches(vt: VTerm, cv: Canvas, label: str):
    assert (vt.h, vt.w) == (cv.h, cv.w), f"{label}: size mismatch {(vt.w, vt.h)} vs {(cv.w, cv.h)}"
    # Quantized expected RGB (7-bit: & 0xFE, allow +-2 tolerance for rounding convention)
    exp_fg = (np.clip(cv.fg, 0.0, 1.0) * 255.0 + 0.5).astype(np.int16) & 0xFE
    exp_bg = (np.clip(cv.bg, 0.0, 1.0) * 255.0 + 0.5).astype(np.int16) & 0xFE
    got_fg = vt.fg & 0xFE
    got_bg = vt.bg & 0xFE

    # Compare chars (sanitized control chars become spaces)
    ch_mismatch = np.argwhere(vt.ch != cv.ch)
    assert len(ch_mismatch) == 0, (
        f"{label}: {len(ch_mismatch)} char mismatches; first at (y,x)={tuple(ch_mismatch[0])} "
        f"vterm={vt.ch[tuple(ch_mismatch[0])]!r} canvas={cv.ch[tuple(ch_mismatch[0])]!r}"
    )

    bg_diff = np.abs(got_bg - exp_bg)
    assert bg_diff.max() <= 2, f"{label}: bg RGB mismatch max={bg_diff.max()}"

    # For non-space glyphs, fg must also match closely (space foreground is visually invisible)
    non_space = cv.ch != " "
    if np.any(non_space):
        fg_diff = np.abs(got_fg[non_space] - exp_fg[non_space])
        assert fg_diff.max() <= 2, f"{label}: fg RGB mismatch max={fg_diff.max()}"


def test_vterm_replay_sequence():
    rng = np.random.default_rng(1337)
    w, h = 48, 16
    cv = Canvas(w, h)
    vt = VTerm(w, h)
    enc = AnsiEncoder()

    # Frame 1: Full colorful ASCII scene
    px = rng.uniform(0.0, 1.0, size=(2 * h, w, 3)).astype(np.float32)
    cv.blit_pixels(px, mode="ascii", edges=True)
    vt.feed(_encode(enc, cv))
    _assert_matches(vt, cv, "frame1_ascii_full")

    # Frame 2: Targeted partial diffs (single, adjacent, gap<=3, gap>3, last col)
    cv.put(0, 0, "!", fg=(1.0, 0.1, 0.2), bg=(0.0, 0.0, 0.1))
    cv.put(5, 3, "A", fg=(0.1, 1.0, 0.2), bg=(0.1, 0.0, 0.0))
    cv.put(8, 3, "B", fg=(0.1, 1.0, 0.2), bg=(0.1, 0.0, 0.0))  # gap of 2
    cv.put(30, 3, "C", fg=(0.2, 0.5, 1.0), bg=(0.0, 0.1, 0.1))  # large gap
    cv.put(w - 1, h - 1, "#", fg=(1.0, 1.0, 0.0), bg=(0.2, 0.0, 0.2))  # bottom-right corner
    vt.feed(_encode(enc, cv))
    _assert_matches(vt, cv, "frame2_partial_diffs")

    # Frame 3: Half-block HI-RES mode
    yy, xx = np.mgrid[0 : 2 * h, 0:w].astype(np.float32)
    px2 = np.stack([
        0.5 + 0.5 * np.sin(xx * 0.2),
        0.5 + 0.5 * np.cos(yy * 0.2),
        np.clip((xx + yy) / (w + 2 * h), 0.0, 1.0),
    ], axis=-1).astype(np.float32)
    cv.blit_pixels(px2, mode="blocks")
    vt.feed(_encode(enc, cv))
    _assert_matches(vt, cv, "frame3_blocks")

    # Frame 4: Translucent HUD overlay with Unicode box & meters
    cv.shade(4, 3, 30, 8, factor=0.35, tint=(0.04, 0.02, 0.08))
    cv.box(4, 3, 30, 8, fg=(0.48, 0.83, 1.0), style="round", title="◆ JUNGLEKIT")
    cv.text(6, 5, "AMEN ▏▎▍▌▋▊▉█ 174 BPM", fg=(1.0, 0.62, 0.77))
    vt.feed(_encode(enc, cv))
    _assert_matches(vt, cv, "frame4_overlay")

    # Frame 5: Terminal corruption self-heal test!
    corrupt_row = 7
    vt.ch[corrupt_row, :] = "?"
    vt.fg[corrupt_row, :] = 0
    vt.bg[corrupt_row, :] = 0
    for _ in range(h):
        vt.feed(_encode(enc, cv))
    _assert_matches(vt, cv, "frame5_self_heal_recovery")

    # Frame 6: Resize to smaller and then larger
    for nw, nh in [(20, 8), (64, 22)]:
        cv = Canvas(nw, nh)
        vt.resize(nw, nh)
        px_r = rng.uniform(0.0, 1.0, size=(2 * nh, nw, 3)).astype(np.float32)
        cv.blit_pixels(px_r, mode="blocks")
        cv.text(1, 1, f"{nw}x{nh}", fg=(1.0, 1.0, 1.0), bg=(0.0, 0.0, 0.0))
        vt.feed(_encode(enc, cv))
        _assert_matches(vt, cv, f"frame6_resize_{nw}x{nh}")

    print("  [ok] full replay, partial diffs, blocks, overlays, self-heal, resizes")


def main() -> int:
    print("Running vterm_check.py ...")
    test_vterm_replay_sequence()
    print("ALL vterm_check TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
