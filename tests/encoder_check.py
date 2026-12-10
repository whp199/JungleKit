# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone tests for junglekit.canvas (Canvas, AnsiEncoder, blit_pixels, save_png).

Run with: python3 -I tests/encoder_check.py
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

# The listening switches of junglekit/audio/tracks.py are the caller's business, not a test's
for _switch in ("JUNGLEKIT_SAMPLES", "JUNGLEKIT_WRITTEN"):
    os.environ.pop(_switch, None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.canvas import AnsiEncoder, Canvas, save_png


CSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
CUP_RE = re.compile(r"\x1b\[(\d+);(\d+)H")


def _encode(enc: AnsiEncoder, cv: Canvas, **kw) -> str:
    if hasattr(enc, "encode"):
        out = enc.encode(cv, **kw)
    elif hasattr(enc, "render"):
        out = enc.render(cv, **kw)
    else:
        raise AssertionError("AnsiEncoder has neither .encode() nor .render()")
    return out.decode("utf-8") if isinstance(out, bytes) else out


def test_sync_framing_and_diffing():
    cv = Canvas(32, 10)
    cv.clear((0.05, 0.05, 0.1))
    cv.text(2, 2, "JUNGLEKIT", fg=(0.2, 0.9, 1.0))

    enc = AnsiEncoder()
    frame1 = _encode(enc, cv)
    assert "\x1b[?2026h" in frame1, "Missing synchronized output start ?2026h"
    assert "\x1b[?2026l" in frame1, "Missing synchronized output end ?2026l"
    assert frame1.index("\x1b[?2026h") < frame1.index("\x1b[?2026l")

    # Identical frame should be much smaller than full frame (at most 1 self-heal row)
    frame2 = _encode(enc, cv)
    assert len(frame2) < len(frame1) * 0.45, (
        f"Diffing ineffective: full={len(frame1)} bytes, identical={len(frame2)} bytes"
    )
    print(f"  [ok] sync framing & diffing (full={len(frame1)}B, idle={len(frame2)}B)")


def test_7bit_quantization():
    cv = Canvas(20, 6)
    # 100 / 255 and 101 / 255 both quantize to 100 under (& 0xFE)
    cv.fill(0, 0, 20, 6, "X", fg=(100 / 255.0, 200 / 255.0, 50 / 255.0), bg=(10 / 255.0, 20 / 255.0, 30 / 255.0))
    enc = AnsiEncoder()
    _encode(enc, cv)

    # Nudge within same 7-bit bucket (+1/255 on even byte -> same & 0xFE)
    cv.fill(0, 0, 20, 6, "X", fg=(101 / 255.0, 201 / 255.0, 51 / 255.0), bg=(11 / 255.0, 21 / 255.0, 31 / 255.0))
    # Call encode with heal disabled if supported, else check only <= 1 row emitted
    try:
        out = _encode(enc, cv, heal=False)
        cups = CUP_RE.findall(out)
        assert len(cups) == 0, f"7-bit quantization emitted changes for 1-LSB shift: {len(cups)} CUPs"
    except TypeError:
        out = _encode(enc, cv)
        rows_touched = {int(r) for r, _ in CUP_RE.findall(out)}
        assert len(rows_touched) <= 1, f"7-bit quantization touched {len(rows_touched)} rows (>1 self-heal)"
    print("  [ok] 7-bit RGB quantization (& 0xFE)")


def test_gap_bridging():
    cv = Canvas(40, 6)
    cv.clear((0.0, 0.0, 0.0))
    enc = AnsiEncoder()
    _encode(enc, cv)

    # Small gap of 2 unchanged cells between col 4 and col 7 (<= 3 gap bridge)
    cv.put(4, 2, "A", fg=(1.0, 0.2, 0.2), bg=(0.0, 0.0, 0.0))
    cv.put(7, 2, "B", fg=(1.0, 0.2, 0.2), bg=(0.0, 0.0, 0.0))
    out_small = _encode(enc, cv)
    row3_cups = [int(c) for r, c in CUP_RE.findall(out_small) if int(r) == 3]
    assert len(row3_cups) == 1, f"Expected <=3 gap to bridge into 1 CUP on row 3, got {row3_cups}"

    # Large gap (> 3 unchanged cells) between col 2 and col 25 -> 2 CUPs on row 4
    cv.put(2, 3, "C", fg=(0.2, 1.0, 0.2), bg=(0.0, 0.0, 0.0))
    cv.put(25, 3, "D", fg=(0.2, 1.0, 0.2), bg=(0.0, 0.0, 0.0))
    out_large = _encode(enc, cv)
    row4_cups = [int(c) for r, c in CUP_RE.findall(out_large) if int(r) == 4]
    assert len(row4_cups) >= 2, f"Expected large gap to emit >=2 CUPs on row 4, got {row4_cups}"
    print("  [ok] <=3 cell gap bridging")


def test_self_heal():
    h = 8
    cv = Canvas(20, h)
    cv.clear((0.1, 0.1, 0.1))
    cv.text(1, 1, "HEAL TEST", fg=(0.9, 0.9, 0.9))
    enc = AnsiEncoder()
    _encode(enc, cv)

    healed_rows = set()
    for _ in range(h):
        out = _encode(enc, cv)
        for r, _ in CUP_RE.findall(out):
            healed_rows.add(int(r))
    assert healed_rows == set(range(1, h + 1)), (
        f"1-row self-heal over {h} idle frames missed rows: expected 1..{h}, got {sorted(healed_rows)}"
    )
    print("  [ok] 1-row/frame self-heal covers all rows")


def test_control_char_sanitization():
    cv = Canvas(30, 8)
    cv.clear((0.0, 0.0, 0.0))

    # Attempt terminal escape injection via Canvas.put, Canvas.text, and direct cv.ch write!
    evil_chars = [
        "\x1b",  # ESC
        "\x07",  # BEL
        "\x00",  # NUL
        "\x08",  # BS
        "\r",    # CR
        "\n",    # LF
        "\x7f",  # DEL
        "\x9b",  # C1 CSI
        "\x90",  # C1 DCS
        "\x9d",  # C1 OSC
    ]
    for i, ch in enumerate(evil_chars):
        cv.put(i, 1, ch, fg=(1.0, 1.0, 1.0))
    # Direct write into underlying numpy array simulating rogue scene bug
    cv.ch[2, 0] = "\x1b"
    cv.ch[2, 1] = "]"
    cv.ch[2, 2] = "0"
    cv.ch[2, 3] = ";"
    cv.ch[2, 4] = "P"
    cv.ch[2, 5] = "\x07"
    cv.text(0, 3, "\x1b]52;c;ZWF2aWw=\x07\x9b2J", fg=(1.0, 0.5, 0.5))

    enc = AnsiEncoder()
    out = _encode(enc, cv)

    # Strip all legitimate CSI sequences emitted by AnsiEncoder
    stripped = CSI_RE.sub("", out)
    # After removing valid CSI sequences, NO C0 (<0x20), DEL (0x7f), or C1 (0x80..0x9f) may remain!
    bad = [
        (idx, repr(ch), hex(ord(ch)))
        for idx, ch in enumerate(stripped)
        if ord(ch) < 0x20 or ord(ch) == 0x7F or (0x80 <= ord(ch) <= 0x9F)
    ]
    assert not bad, f"Control characters leaked into ANSI output: {bad[:10]}"
    assert "\x1b]" not in out, "OSC sequence leaked into ANSI output!"
    print("  [ok] C0/C1 control-char sanitization (zero terminal injection)")


def test_blit_pixels_and_save_png():
    w, h = 40, 16
    cv = Canvas(w, h)
    # Create colorful synthetic gradient + bright diagonal line for Sobel edge test
    yy, xx = np.mgrid[0 : 2 * h, 0:w].astype(np.float32)
    px = np.zeros((2 * h, w, 3), dtype=np.float32)
    px[..., 0] = xx / max(1, w - 1)
    px[..., 1] = yy / max(1, 2 * h - 1)
    px[..., 2] = 0.5 + 0.5 * np.sin(xx * 0.25)
    # Bright stripe
    diag = np.abs(yy - xx * 0.8) < 1.5
    px[diag] = 1.0

    for mode, edges in [("ascii", False), ("ascii", True), ("blocks", False)]:
        cv.blit_pixels(px, mode=mode, edges=edges)
        assert np.all(np.isfinite(cv.fg)) and np.all(np.isfinite(cv.bg))
        assert cv.fg.min() >= -1e-5 and cv.fg.max() <= 1.0001
        assert cv.bg.min() >= -1e-5 and cv.bg.max() <= 1.0001
        if mode == "blocks":
            unique = set(cv.ch.ravel().tolist())
            assert unique <= {"▀", " "}, f"blocks mode emitted unexpected glyphs: {unique}"

    # Primitives smoke
    cv.shade(2, 2, 16, 6, factor=0.4, tint=(0.05, 0.0, 0.1))
    cv.box(2, 2, 16, 6, fg=(0.3, 0.9, 1.0), style="round", title="TEST")
    cv.text(4, 4, "OK ◆", fg=(1.0, 1.0, 1.0))

    # save_png test in temp directory
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "test.png"
        save_png(cv, str(out_png))
        assert out_png.exists(), "save_png did not create file"
        data = out_png.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header"
        from PIL import Image
        im = Image.open(out_png)
        assert im.width > 100 and im.height > 100, f"Unexpected PNG size: {im.size}"
        arr = np.asarray(im)
        assert arr.std() > 5.0, "Rendered PNG appears completely flat/blank"
    print("  [ok] blit_pixels (ascii/edges/blocks), primitives & save_png")


def main() -> int:
    print("Running encoder_check.py ...")
    test_sync_framing_and_diffing()
    test_7bit_quantization()
    test_gap_bridging()
    test_self_heal()
    test_control_char_sanitization()
    test_blit_pixels_and_save_png()
    print("ALL encoder_check TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
