#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Objective audio analysis for JungleKit sound design (NumPy + optional Pillow).

Since sound design here is iterated without ears in the loop, this tool turns
audio into numbers and pictures that can be compared against references:

  audio_report.py stats  FILE [--start S --dur D]        loudness / dynamics / stereo / tempo
  audio_report.py ltas   FILE [FILE...] [--png out.png]  1/3-octave long-term spectrum table/plot
  audio_report.py spec   FILE --png out.png [--start S --dur D] [--fmax HZ] [--side]
  audio_report.py shot   FILE --png out.png              one-shot: waveform + spectrogram + envelope + partials
  audio_report.py compare A.wav B.wav                    LTAS / loudness / width deltas (A - B)

All commands accept 16/24/32-bit PCM or float32 WAV (mono or stereo).
"""
from __future__ import annotations

import argparse
import math
import struct
import sys

import numpy as np

THIRD_OCT = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
             1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000]


# --------------------------------------------------------------------------- I/O

def wav_info(path):
    """Return (sr, channels, sampwidth_bytes, fmt_tag, data_offset, n_frames)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"{path}: not a RIFF/WAVE file")
        fmt = None
        while True:
            ck = f.read(8)
            if len(ck) < 8:
                raise ValueError(f"{path}: no data chunk")
            cid, size = ck[:4], struct.unpack("<I", ck[4:])[0]
            if cid == b"fmt ":
                raw = f.read(size + (size & 1))
                tag, ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", raw[:16])
                if tag == 0xFFFE and len(raw) >= 26:
                    tag = struct.unpack("<H", raw[24:26])[0]
                fmt = (sr, ch, bits // 8, tag)
            elif cid == b"data":
                if fmt is None:
                    raise ValueError(f"{path}: data before fmt")
                off = f.tell()
                f.seek(0, 2)
                avail = f.tell() - off
                if size == 0 or size > avail:
                    size = avail
                sr, ch, sw, tag = fmt
                return sr, ch, sw, tag, off, size // (sw * ch)
            else:
                f.seek(size + (size & 1), 1)


def load_wav(path, start=0.0, dur=None):
    """Load a WAV segment -> (sr, float32 array shaped (2, N)); mono is duplicated."""
    sr, ch, sw, tag, off, n = wav_info(path)
    a = max(0, min(n, int(round(start * sr))))
    b = n if dur is None else max(a, min(n, a + int(round(dur * sr))))
    cnt = b - a
    if cnt <= 0:
        return sr, np.zeros((2, 0), np.float32)
    with open(path, "rb") as f:
        f.seek(off + a * sw * ch)
        raw = f.read(cnt * sw * ch)
    if tag == 3 and sw == 4:
        x = np.frombuffer(raw, "<f4").astype(np.float32)
    elif tag == 3 and sw == 8:
        x = np.frombuffer(raw, "<f8").astype(np.float32)
    elif sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b3 = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b3[:, 0] | (b3[:, 1] << 8) | (b3[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / float(1 << 31)
    elif sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"{path}: unsupported sample format (tag={tag}, bytes={sw})")
    x = x[: (len(x) // ch) * ch].reshape(-1, ch).T
    if ch == 1:
        x = np.vstack([x, x])
    return sr, np.ascontiguousarray(x[:2])


def write_wav(path, x, sr=48000):
    """Write float array (2, N) or (N,) as 16-bit PCM WAV."""
    import wave
    x = np.asarray(x)
    if x.ndim == 1:
        x = np.vstack([x, x])
    pcm = (np.clip(x.T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


# --------------------------------------------------------------------------- analysis

def db(x, floor=1e-12):
    return 10.0 * np.log10(np.maximum(x, floor))


def k_weight_power(freqs):
    """|H(f)|^2 of the BS.1770 K-weighting (analog-prototype approximation)."""
    f = np.maximum(freqs, 1e-3)
    # Stage 1: high shelf +4 dB, fc ~1681.97 Hz, Q 0.7071
    g = 10.0 ** (3.99984385397 / 20.0)
    f0, q = 1681.9744509555319, 0.7071752369554193
    s = 1j * f / f0
    h1 = (g * s * s + math.sqrt(g) * s / q + 1.0) / (s * s + s / q + 1.0)
    # Stage 2: RLB high-pass fc ~38.135 Hz, Q 0.5
    f1, q1 = 38.13547087613982, 0.5003270373253953
    s2 = 1j * f / f1
    h2 = (s2 * s2) / (s2 * s2 + s2 / q1 + 1.0)
    return np.abs(h1 * h2) ** 2


def loudness(x, sr, block=0.4, hop=0.1):
    """Approximate BS.1770 integrated loudness and block series -> (I_lufs, blocks_lufs)."""
    n = x.shape[1]
    bl, hp = int(block * sr), int(hop * sr)
    if n < bl:
        pad = np.zeros((2, bl - n), x.dtype)
        x = np.concatenate([x, pad], axis=1)
        n = bl
    nb = 1 + (n - bl) // hp
    w = k_weight_power(np.fft.rfftfreq(bl, 1.0 / sr))
    z = np.empty(nb)
    for i in range(nb):
        seg = x[:, i * hp: i * hp + bl].astype(np.float64)
        p = np.abs(np.fft.rfft(seg, axis=1)) ** 2
        p[:, 1:-1] *= 2.0
        z[i] = float(np.sum(p * w[None, :])) / (bl * bl)
    l = -0.691 + db(z)
    gate = l > -70.0
    if not np.any(gate):
        return -120.0, l
    rel = -0.691 + db(np.mean(z[gate])) - 10.0
    g2 = gate & (l > rel)
    if not np.any(g2):
        return -120.0, l
    return float(-0.691 + db(np.mean(z[g2]))), l


def welch(x, sr, nfft=8192):
    """Welch PSD of mid and side -> (freqs, P_mid, P_side, P_l, P_r, cross_lr_real)."""
    hop = nfft // 2
    win = np.hanning(nfft).astype(np.float64)
    n = x.shape[1]
    if n < nfft:
        x = np.concatenate([x, np.zeros((2, nfft - n), x.dtype)], axis=1)
        n = nfft
    nfr = 1 + (n - nfft) // hop
    pm = np.zeros(nfft // 2 + 1)
    ps = np.zeros_like(pm)
    pl = np.zeros_like(pm)
    pr = np.zeros_like(pm)
    cx = np.zeros_like(pm)
    step = max(1, nfr // 4000)  # cap work on very long files
    used = 0
    for i in range(0, nfr, step):
        seg = x[:, i * hop: i * hop + nfft].astype(np.float64) * win[None, :]
        sp = np.fft.rfft(seg, axis=1)
        l, r = sp[0], sp[1]
        pl += np.abs(l) ** 2
        pr += np.abs(r) ** 2
        cx += (l * np.conj(r)).real
        m, s = 0.5 * (l + r), 0.5 * (l - r)
        pm += np.abs(m) ** 2
        ps += np.abs(s) ** 2
        used += 1
    norm = used * float(np.sum(win ** 2))
    return (np.fft.rfftfreq(nfft, 1.0 / sr), pm / norm, ps / norm, pl / norm, pr / norm, cx / norm)


def third_octave(freqs, p, centers=THIRD_OCT):
    out = []
    for fc in centers:
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        m = (freqs >= lo) & (freqs < hi)
        out.append(float(np.sum(p[m])) if np.any(m) else 0.0)
    return np.array(out)


def ltas(x, sr):
    """Return dict with 1/3-oct band levels (dB) for total, mid, side + per-band correlation."""
    f, pm, ps, pl, pr, cx = welch(x, sr)
    tot = third_octave(f, pl + pr)
    mid = third_octave(f, pm)
    side = third_octave(f, ps)
    cl = third_octave(f, pl)
    cr = third_octave(f, pr)
    cc = third_octave(f, cx)
    corr = cc / np.sqrt(np.maximum(cl * cr, 1e-30))
    return {"tot": db(tot), "mid": db(mid), "side": db(side), "corr": corr}


def band_energy_split(x, sr):
    """Energy share (%) in musically meaningful bands + stereo correlation per band."""
    f, pm, ps, pl, pr, cx = welch(x, sr)
    edges = [(20, 60, "sub"), (60, 120, "bass"), (120, 300, "lowmid"), (300, 1000, "mid"),
             (1000, 4000, "himid"), (4000, 10000, "pres"), (10000, 20000, "air")]
    tot = float(np.sum((pl + pr)[(f >= 20) & (f < 20000)])) + 1e-30
    rows = []
    for lo, hi, name in edges:
        m = (f >= lo) & (f < hi)
        e = float(np.sum((pl + pr)[m]))
        c = float(np.sum(cx[m])) / math.sqrt(max(float(np.sum(pl[m])) * float(np.sum(pr[m])), 1e-30))
        sm = float(np.sum(ps[m])) / max(float(np.sum(pm[m])), 1e-30)
        rows.append((name, lo, hi, 10 * math.log10(e / tot + 1e-30), c, 10 * math.log10(sm + 1e-30)))
    return rows


def onset_envelope(x, sr, nfft=1024, hop=256):
    mono = 0.5 * (x[0] + x[1]).astype(np.float64)
    n = len(mono)
    if n < nfft + hop:
        return np.zeros(1), sr / hop
    nfr = 1 + (n - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    mag = np.abs(np.fft.rfft(mono[idx] * np.hanning(nfft)[None, :], axis=1))
    lm = np.log1p(200.0 * mag)
    flux = np.maximum(0.0, lm[1:] - lm[:-1]).sum(axis=1)
    return flux, sr / hop


def tempo_estimate(x, sr, lo=120.0, hi=200.0):
    env, fr = onset_envelope(x, sr)
    if len(env) < 64:
        return 0.0, 0.0
    env = env - env.mean()
    nfft = 1 << int(math.ceil(math.log2(len(env) * 2)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(env, nfft)) ** 2)[: len(env)]
    ac /= max(ac[0], 1e-12)
    best, best_bpm = -1.0, 0.0
    for bpm in np.arange(lo, hi + 0.01, 0.1):
        beat = 60.0 / bpm * fr
        score = 0.0
        for mult, wgt in ((0.5, 0.6), (1.0, 1.0), (2.0, 0.9), (4.0, 0.8), (8.0, 0.5)):
            lag = beat * mult
            i0 = int(lag)
            if i0 + 1 >= len(ac):
                continue
            fr_ = lag - i0
            score += wgt * (ac[i0] * (1 - fr_) + ac[i0 + 1] * fr_)
        if score > best:
            best, best_bpm = score, float(bpm)
    return best_bpm, best


def basic_stats(x, sr):
    xx = x.astype(np.float64)
    peak = float(np.max(np.abs(xx))) if xx.size else 0.0
    rms = math.sqrt(float(np.mean(xx ** 2))) if xx.size else 0.0
    dc = xx.mean(axis=1) if xx.size else np.zeros(2)
    I, blocks = loudness(x, sr)
    st_i, st = loudness(x, sr, block=3.0, hop=1.0)
    act = blocks[blocks > -70]
    clip = int(np.sum(np.abs(xx) >= 0.999))
    l, r = xx[0], xx[1]
    corr = float(np.sum(l * r) / math.sqrt(max(np.sum(l * l) * np.sum(r * r), 1e-30)))
    m, s = 0.5 * (l + r), 0.5 * (l - r)
    width = 10 * math.log10(max(float(np.mean(s * s)), 1e-30) / max(float(np.mean(m * m)), 1e-30))
    d = {
        "dur_s": x.shape[1] / sr,
        "peak_dbfs": 20 * math.log10(max(peak, 1e-9)),
        "rms_dbfs": 20 * math.log10(max(rms, 1e-9)),
        "crest_db": 20 * math.log10(max(peak, 1e-9) / max(rms, 1e-9)),
        "lufs_i": I,
        "plr_db": 20 * math.log10(max(peak, 1e-9)) - I,
        "mom_p10": float(np.percentile(act, 10)) if len(act) else -120.0,
        "mom_p50": float(np.percentile(act, 50)) if len(act) else -120.0,
        "mom_p95": float(np.percentile(act, 95)) if len(act) else -120.0,
        "lra_approx": (float(np.percentile(st[st > -70], 95) - np.percentile(st[st > -70], 10))
                       if np.sum(st > -70) > 3 else 0.0),
        "clipped_samples": clip,
        "dc_l": float(dc[0]), "dc_r": float(dc[1]),
        "lr_corr": corr,
        "side_minus_mid_db": width,
    }
    return d


def spectral_centroid_series(x, sr, nfft=2048, hop=512):
    mono = 0.5 * (x[0] + x[1]).astype(np.float64)
    if len(mono) < nfft:
        mono = np.concatenate([mono, np.zeros(nfft - len(mono))])
    nfr = 1 + (len(mono) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    mag = np.abs(np.fft.rfft(mono[idx] * np.hanning(nfft)[None, :], axis=1))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    return (mag * f[None, :]).sum(axis=1) / np.maximum(mag.sum(axis=1), 1e-12)


def partials(x, sr, count=12, fmin=25.0):
    """Strongest spectral peaks of a one-shot with rough T60 per partial."""
    mono = 0.5 * (x[0] + x[1]).astype(np.float64)
    n = len(mono)
    nfft = 1 << int(math.ceil(math.log2(max(n, 4096))))
    sp = np.abs(np.fft.rfft(mono * np.hanning(n), nfft))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    sp[f < fmin] = 0.0
    out = []
    work = sp.copy()
    for _ in range(count):
        i = int(np.argmax(work))
        if work[i] <= 0:
            break
        fpk = f[i]
        lvl = 20 * math.log10(work[i] / (sp.max() + 1e-30) + 1e-30)
        # decay: narrow-band envelope via STFT bin tracking
        t60 = _partial_t60(mono, sr, fpk)
        out.append((fpk, lvl, t60))
        lo, hi = fpk / 2 ** (1 / 12), fpk * 2 ** (1 / 12)
        work[(f >= lo) & (f <= hi)] = 0.0
    return sorted(out)


def _partial_t60(mono, sr, fpk, nfft=2048, hop=256):
    if len(mono) < nfft * 2:
        return float("nan")
    nfr = 1 + (len(mono) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    t = np.arange(nfft) / sr
    probe = np.exp(-2j * np.pi * fpk * t) * np.hanning(nfft)
    env = np.abs(mono[idx] @ probe)
    e = 20 * np.log10(env / (env.max() + 1e-30) + 1e-12)
    pk = int(np.argmax(e))
    seg = e[pk:]
    below = np.nonzero(seg < -30.0)[0]
    if len(below) == 0:
        end = len(seg) - 1
        if end < 4 or seg[end] > -3.0:
            return float("inf")
        return float(end * hop / sr * (-60.0 / seg[end]))
    k = int(below[0])
    return float(k * hop / sr * 2.0)


# --------------------------------------------------------------------------- pictures

_CMAP_ANCH = np.array([
    [0, 0, 4], [20, 11, 53], [58, 12, 96], [96, 19, 110], [133, 33, 107], [169, 46, 94],
    [203, 65, 73], [230, 93, 47], [247, 131, 17], [252, 173, 18], [245, 219, 76], [252, 255, 164],
], dtype=np.float64)


def colormap(v):
    v = np.clip(v, 0.0, 1.0) * (len(_CMAP_ANCH) - 1)
    i = np.minimum(v.astype(np.int64), len(_CMAP_ANCH) - 2)
    fr = (v - i)[..., None]
    return (_CMAP_ANCH[i] * (1 - fr) + _CMAP_ANCH[i + 1] * fr).astype(np.uint8)


def log_spectrogram(sig, sr, nfft=4096, hop=None, rows=320, fmin=25.0, fmax=20000.0, max_cols=1600):
    """dB magnitude spectrogram resampled onto a log-frequency axis -> (img[rows, cols], hop_s)."""
    sig = sig.astype(np.float64)
    n = len(sig)
    if hop is None:
        hop = max(64, int(n / max_cols))
        hop = min(hop, nfft // 2) if n > nfft * 4 else max(32, min(hop, nfft // 8))
    if n < nfft:
        sig = np.concatenate([sig, np.zeros(nfft - n)])
        n = nfft
    nfr = 1 + (n - nfft) // hop
    win = np.hanning(nfft)
    fbin = np.fft.rfftfreq(nfft, 1.0 / sr)
    fmax = min(fmax, sr / 2)
    fr = np.geomspace(fmin, fmax, rows + 1)
    img = np.empty((rows, nfr), np.float32)
    lo_idx = np.searchsorted(fbin, fr[:-1])
    hi_idx = np.searchsorted(fbin, fr[1:])
    centers = np.sqrt(fr[:-1] * fr[1:])
    cpos = centers / (sr / nfft)
    chunk = 512
    for a in range(0, nfr, chunk):
        b = min(nfr, a + chunk)
        idx = np.arange(nfft)[None, :] + hop * np.arange(a, b)[:, None]
        mag = np.abs(np.fft.rfft(sig[idx] * win[None, :], axis=1)) / (win.sum() / 2)
        for r in range(rows):
            if hi_idx[r] - lo_idx[r] >= 2:
                img[r, a:b] = mag[:, lo_idx[r]:hi_idx[r]].max(axis=1)
            else:
                i0 = int(min(cpos[r], mag.shape[1] - 2))
                t = cpos[r] - i0
                img[r, a:b] = mag[:, i0] * (1 - t) + mag[:, i0 + 1] * t
    return 20 * np.log10(img + 1e-9), hop / sr, fr


def _font():
    from PIL import ImageFont
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def render_spec_png(path, x, sr, title="", fmax=20000.0, fmin=25.0, side=False, nfft=4096,
                    db_range=90.0, top_db=None, rows=320, wave_strip=True):
    from PIL import Image, ImageDraw
    mid = 0.5 * (x[0] + x[1])
    panels = [("mid", mid)]
    if side:
        panels.append(("side", 0.5 * (x[0] - x[1])))
    specs = [log_spectrogram(p, sr, nfft=nfft, rows=rows, fmin=fmin, fmax=fmax) for _, p in panels]
    top = top_db if top_db is not None else max(float(s[0].max()) for s in specs)
    cols = specs[0][0].shape[1]
    ml, mr, mt, mb = 52, 10, 20, 18
    strip = 60 if wave_strip else 0
    W = ml + cols + mr
    H = mt + strip + len(panels) * (rows + 8) + mb
    im = Image.new("RGB", (W, H), (12, 12, 16))
    dr = ImageDraw.Draw(im)
    fnt = _font()
    dur = x.shape[1] / sr
    dr.text((ml, 4), f"{title}  [{dur:.2f}s, top {top:.1f} dB, range {db_range:.0f} dB]", fill=(230, 230, 230), font=fnt)
    y0 = mt
    if wave_strip:
        m64 = mid.astype(np.float64)
        n = len(m64)
        edges = np.linspace(0, n, cols + 1).astype(np.int64)
        for c in range(cols):
            seg = m64[edges[c]:max(edges[c] + 1, edges[c + 1])]
            hi, lo = float(seg.max()), float(seg.min())
            ya = y0 + strip / 2 - hi * strip / 2
            yb = y0 + strip / 2 - lo * strip / 2
            dr.line([(ml + c, ya), (ml + c, yb)], fill=(120, 200, 255))
        dr.line([(ml, y0 + strip / 2), (ml + cols, y0 + strip / 2)], fill=(60, 60, 70))
        y0 += strip
    for (name, _), (sdb, hop_s, fr) in zip(panels, specs):
        v = (sdb - (top - db_range)) / db_range
        rgb = colormap(v[::-1])
        im.paste(Image.fromarray(rgb, "RGB"), (ml, y0))
        for ftick in (30, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 16000):
            if ftick < fr[0] or ftick > fr[-1]:
                continue
            rr = np.log(ftick / fr[0]) / np.log(fr[-1] / fr[0]) * rows
            yy = y0 + rows - rr
            dr.line([(ml - 4, yy), (ml, yy)], fill=(200, 200, 200))
            lab = f"{ftick // 1000}k" if ftick >= 1000 else str(ftick)
            dr.text((4, yy - 5), lab, fill=(200, 200, 200), font=fnt)
        dr.text((ml + 4, y0 + 2), name, fill=(255, 255, 255), font=fnt)
        tstep = _nice_step(dur / 10.0)
        t = 0.0
        while t <= dur + 1e-9:
            xx = ml + t / max(dur, 1e-9) * cols
            dr.line([(xx, y0 + rows), (xx, y0 + rows + 3)], fill=(200, 200, 200))
            dr.text((xx + 2, y0 + rows + 2 if name == panels[-1][0] else y0 + rows - 10), f"{t:g}",
                    fill=(200, 200, 200), font=fnt)
            t += tstep
        y0 += rows + 8
    im.save(path)
    return path


def _nice_step(v):
    if v <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 5, 10):
        if v <= m * e:
            return m * e
    return 10 * e


def render_ltas_png(path, curves, title="LTAS (1/3 oct, normalised to 250Hz-4k mean)"):
    """curves: list of (label, db_array over THIRD_OCT)."""
    from PIL import Image, ImageDraw
    W, H = 980, 460
    ml, mr, mt, mb = 48, 150, 24, 28
    im = Image.new("RGB", (W, H), (14, 14, 18))
    dr = ImageDraw.Draw(im)
    fnt = _font()
    dr.text((ml, 6), title, fill=(230, 230, 230), font=fnt)
    lo_db, hi_db = -48.0, 18.0
    fx = lambda f: ml + (math.log(f / 20.0) / math.log(22000.0 / 20.0)) * (W - ml - mr)
    fy = lambda d: mt + (hi_db - d) / (hi_db - lo_db) * (H - mt - mb)
    for d in range(int(lo_db), int(hi_db) + 1, 6):
        dr.line([(ml, fy(d)), (W - mr, fy(d))], fill=(40, 40, 48) if d else (90, 90, 100))
        dr.text((6, fy(d) - 5), f"{d:+d}", fill=(170, 170, 170), font=fnt)
    for f in (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        dr.line([(fx(f), mt), (fx(f), H - mb)], fill=(40, 40, 48))
        dr.text((fx(f) - 8, H - mb + 4), f"{f / 1000:g}k" if f >= 1000 else f"{f:g}", fill=(170, 170, 170), font=fnt)
    pal = [(255, 180, 60), (90, 200, 255), (130, 255, 130), (255, 110, 160), (200, 160, 255), (240, 240, 240),
           (255, 90, 90), (90, 255, 220)]
    ref_idx = [i for i, f in enumerate(THIRD_OCT) if 250 <= f <= 4000]
    for k, (label, arr) in enumerate(curves):
        a = np.asarray(arr, dtype=np.float64)
        a = a - float(np.mean(a[ref_idx]))
        pts = [(fx(f), fy(max(lo_db, min(hi_db, v)))) for f, v in zip(THIRD_OCT, a)]
        col = pal[k % len(pal)]
        dr.line(pts, fill=col, width=2)
        dr.text((W - mr + 8, mt + 14 * k), label[:22], fill=col, font=fnt)
    im.save(path)
    return path


def render_shot_png(path, x, sr, title=""):
    """One-shot view: waveform, short-window spectrogram, dB envelope."""
    from PIL import Image, ImageDraw
    mid = 0.5 * (x[0] + x[1]).astype(np.float64)
    n = len(mid)
    nfft = 1024 if n < sr * 1.5 else 2048
    sdb, hop_s, fr = log_spectrogram(mid, sr, nfft=nfft, hop=max(16, n // 1100), rows=300, fmin=25.0,
                                     fmax=min(20000.0, sr / 2))
    cols = sdb.shape[1]
    ml, mr, mt, mb = 52, 10, 20, 18
    strip, envh, rows = 110, 110, 300
    W, H = ml + cols + mr, mt + strip + rows + envh + mb + 16
    im = Image.new("RGB", (W, H), (12, 12, 16))
    dr = ImageDraw.Draw(im)
    fnt = _font()
    dur = n / sr
    dr.text((ml, 4), f"{title} [{dur * 1000:.0f} ms, peak {20 * math.log10(np.abs(mid).max() + 1e-9):.1f} dBFS]",
            fill=(230, 230, 230), font=fnt)
    edges = np.linspace(0, n, cols + 1).astype(np.int64)
    pk = max(1e-9, float(np.abs(mid).max()))
    for c in range(cols):
        seg = mid[edges[c]:max(edges[c] + 1, edges[c + 1])] / pk
        dr.line([(ml + c, mt + strip / 2 - seg.max() * strip / 2), (ml + c, mt + strip / 2 - seg.min() * strip / 2)],
                fill=(120, 200, 255))
    y0 = mt + strip + 4
    top = float(sdb.max())
    rgb = colormap(((sdb - (top - 80.0)) / 80.0)[::-1])
    im.paste(Image.fromarray(rgb, "RGB"), (ml, y0))
    for ftick in (30, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        if ftick < fr[0] or ftick > fr[-1]:
            continue
        yy = y0 + rows - np.log(ftick / fr[0]) / np.log(fr[-1] / fr[0]) * rows
        dr.text((4, yy - 5), f"{ftick // 1000}k" if ftick >= 1000 else str(ftick), fill=(200, 200, 200), font=fnt)
        dr.line([(ml - 4, yy), (ml, yy)], fill=(200, 200, 200))
    y1 = y0 + rows + 6
    # dB envelope (5 ms RMS)
    w = max(8, int(0.005 * sr))
    e2 = np.convolve(mid ** 2, np.ones(w) / w, mode="same")
    edb = 10 * np.log10(e2 / (e2.max() + 1e-30) + 1e-12)
    for d in (0, -20, -40, -60):
        yy = y1 + (-d) / 70.0 * envh
        dr.line([(ml, yy), (ml + cols, yy)], fill=(40, 40, 48))
        dr.text((4, yy - 5), f"{d}", fill=(200, 200, 200), font=fnt)
    pts = []
    for c in range(cols):
        seg = edb[edges[c]:max(edges[c] + 1, edges[c + 1])]
        pts.append((ml + c, y1 + min(70.0, -float(seg.max())) / 70.0 * envh))
    dr.line(pts, fill=(255, 190, 80), width=1)
    tstep = _nice_step(dur / 10.0)
    t = 0.0
    while t <= dur + 1e-9:
        xx = ml + t / max(dur, 1e-9) * cols
        dr.text((xx + 2, H - mb), f"{t * 1000:g}ms" if dur < 2 else f"{t:g}s", fill=(200, 200, 200), font=fnt)
        dr.line([(xx, y1), (xx, y1 + envh)], fill=(30, 30, 36))
        t += tstep
    im.save(path)
    return path


# --------------------------------------------------------------------------- CLI

def _seg_args(p):
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--dur", type=float, default=None)


def cmd_stats(a):
    sr, x = load_wav(a.file, a.start, a.dur)
    d = basic_stats(x, sr)
    bpm, conf = tempo_estimate(x, sr)
    print(f"file: {a.file}  [{a.start:g}s +{d['dur_s']:.1f}s]  sr={sr}")
    print(f"  loudness  I={d['lufs_i']:.1f} LUFS  momentary p10/p50/p95={d['mom_p10']:.1f}/{d['mom_p50']:.1f}/{d['mom_p95']:.1f}"
          f"  LRA~{d['lra_approx']:.1f} LU")
    print(f"  peak={d['peak_dbfs']:.2f} dBFS  rms={d['rms_dbfs']:.1f} dBFS  crest={d['crest_db']:.1f} dB  PLR={d['plr_db']:.1f}"
          f"  clipped={d['clipped_samples']}")
    print(f"  stereo    corr={d['lr_corr']:+.3f}  side-mid={d['side_minus_mid_db']:.1f} dB  dc=({d['dc_l']:+.5f},{d['dc_r']:+.5f})")
    print(f"  tempo     ~{bpm:.1f} BPM (score {conf:.2f})")
    print("  band      range(Hz)      share(dB)  corr   side-mid(dB)")
    for name, lo, hi, e, c, sm in band_energy_split(x, sr):
        print(f"  {name:8s} {lo:>6d}-{hi:<6d}  {e:7.1f}   {c:+.2f}   {sm:6.1f}")


def cmd_ltas(a):
    curves = []
    for path in a.files:
        sr, x = load_wav(path, a.start, a.dur)
        curves.append((path.split("/")[-1], ltas(x, sr)))
    ref_idx = [i for i, f in enumerate(THIRD_OCT) if 250 <= f <= 4000]
    print("1/3-oct LTAS, dB relative to each file's 250Hz-4kHz mean (total L+R power); side-mid dB in parens")
    print("  fc(Hz)  " + "  ".join(f"{lab[:16]:>16s}" for lab, _ in curves))
    for i, fc in enumerate(THIRD_OCT):
        row = []
        for _, d in curves:
            norm = float(np.mean(d["tot"][ref_idx]))
            row.append(f"{d['tot'][i] - norm:+7.1f} ({d['side'][i] - d['mid'][i]:+6.1f})")
        print(f"  {fc:>6g}  " + "  ".join(f"{r:>16s}" for r in row))
    if a.png:
        render_ltas_png(a.png, [(lab, d["tot"]) for lab, d in curves])
        print("wrote", a.png)


def cmd_spec(a):
    sr, x = load_wav(a.file, a.start, a.dur)
    render_spec_png(a.png, x, sr, title=a.title or a.file.split("/")[-1] + f" @{a.start:g}s", fmax=a.fmax,
                    side=a.side, nfft=a.nfft, db_range=a.range)
    print("wrote", a.png)


def cmd_shot(a):
    sr, x = load_wav(a.file, a.start, a.dur)
    if a.png:
        render_shot_png(a.png, x, sr, title=a.title or a.file.split("/")[-1])
        print("wrote", a.png)
    d = basic_stats(x, sr)
    cen = spectral_centroid_series(x, sr, nfft=1024, hop=256)
    print(f"file: {a.file}  dur={d['dur_s'] * 1000:.0f} ms  peak={d['peak_dbfs']:.1f} dBFS  rms={d['rms_dbfs']:.1f}"
          f"  crest={d['crest_db']:.1f} dB  corr={d['lr_corr']:+.2f}  dc=({d['dc_l']:+.4f},{d['dc_r']:+.4f})")
    k = max(1, len(cen) // 8)
    print("  centroid(Hz) over time:", " ".join(f"{float(np.mean(cen[i:i + k])):.0f}" for i in range(0, len(cen), k)))
    print("  strongest partials  (Hz, rel dB, ~T60 s):")
    for f, lvl, t60 in partials(x, sr, count=a.partials):
        print(f"    {f:9.1f}  {lvl:6.1f}  {t60:6.2f}")


def cmd_compare(a):
    sa, xa = load_wav(a.a, a.start, a.dur)
    sb, xb = load_wav(a.b, a.start_b if a.start_b is not None else a.start, a.dur)
    da, dbb = basic_stats(xa, sa), basic_stats(xb, sb)
    la, lb = ltas(xa, sa), ltas(xb, sb)
    ref_idx = [i for i, f in enumerate(THIRD_OCT) if 250 <= f <= 4000]
    print(f"A={a.a}\nB={a.b}")
    for k in ("lufs_i", "crest_db", "plr_db", "lra_approx", "lr_corr", "side_minus_mid_db"):
        print(f"  {k:18s} A={da[k]:8.2f}  B={dbb[k]:8.2f}  A-B={da[k] - dbb[k]:+7.2f}")
    na, nb = float(np.mean(la["tot"][ref_idx])), float(np.mean(lb["tot"][ref_idx]))
    print("  fc(Hz)   A(dB)   B(dB)   A-B    | side-mid A   B")
    worst = 0.0
    for i, fc in enumerate(THIRD_OCT):
        va, vb = la["tot"][i] - na, lb["tot"][i] - nb
        if 40 <= fc <= 12500:
            worst = max(worst, abs(va - vb))
        print(f"  {fc:>6g}  {va:+6.1f}  {vb:+6.1f}  {va - vb:+6.1f}   | {la['side'][i] - la['mid'][i]:+6.1f}  "
              f"{lb['side'][i] - lb['mid'][i]:+6.1f}")
    print(f"  max |A-B| 40Hz..12.5k = {worst:.1f} dB")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stats"); p.add_argument("file"); _seg_args(p); p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("ltas"); p.add_argument("files", nargs="+"); _seg_args(p); p.add_argument("--png")
    p.set_defaults(fn=cmd_ltas)
    p = sub.add_parser("spec"); p.add_argument("file"); _seg_args(p); p.add_argument("--png", required=True)
    p.add_argument("--fmax", type=float, default=20000.0); p.add_argument("--side", action="store_true")
    p.add_argument("--nfft", type=int, default=4096); p.add_argument("--range", type=float, default=90.0)
    p.add_argument("--title", default=""); p.set_defaults(fn=cmd_spec)
    p = sub.add_parser("shot"); p.add_argument("file"); _seg_args(p); p.add_argument("--png")
    p.add_argument("--partials", type=int, default=12); p.add_argument("--title", default="")
    p.set_defaults(fn=cmd_shot)
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b"); _seg_args(p)
    p.add_argument("--start-b", type=float, default=None); p.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
