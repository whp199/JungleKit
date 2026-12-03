# SPDX-License-Identifier: AGPL-3.0-or-later
"""Procedural musical synthesizers for JungleKit.

Includes 9 authentic pure-NumPy instruments:
  1. RhodesSynth   — Jazzy Fender Rhodes electric piano (FM tine + bark + tremolo)
  2. ReeseSynth    — Stereo detuned Reese bass + ZDF filter sweep + mono sub
  3. Sub808Synth   — Heavy Jungle 808 sub & clipped Phonk 808 bass slides
  4. Cowbell808Synth — Authentic TR-808 cowbell (exact 1:1.4815 ratio + BPF)
  5. DrumSynth     — Distorted Gabber kick, punchy 909/trap kicks, snares, claps, hats
  6. Acid303Synth  — Squelchy high-Q resonant TB-303 acid bassline synth
  7. DubFXSynth    — Reggae/Jungle Dub Siren, minor dub skank stabs, noise risers
  8. PadSynth      — Lush dual-formant atmospheric stereo chord pad
  9. VinylGrit     — Memphis lo-fi vinyl crackle & warm tape hiss bed
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dsp import (
    BLOCK,
    SR,
    TAU,
    OnePoleHP,
    OnePoleLP,
    ZDFSVF,
    apply_bitcrush,
    asym_clip,
    midi_to_hz,
    pan_gains,
    polyblep,
    soft_clip,
)

# Lush chord interval voicings (semitones above root)
CHORD_INTERVALS: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "dom7": (0, 4, 7, 10),
    "min9": (0, 3, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "min11": (0, 3, 7, 10, 14, 17),
    "dom7s9": (0, 4, 7, 10, 15),
    "sus2": (0, 2, 7, 12),
    "sus4": (0, 5, 7, 10),
    "dim7": (0, 3, 6, 9),
    "phryg": (0, 1, 7, 10),
    "dubm": (0, 3, 7, 10, 12),
}


def chord_notes(root_midi: float, quality: str = "min9") -> Tuple[float, ...]:
    """Expand a root MIDI note and chord quality string into MIDI notes."""
    ivs = CHORD_INTERVALS.get(quality.lower(), CHORD_INTERVALS["min9"])
    return tuple(float(root_midi) + iv for iv in ivs)


# ---------------------------------------------------------------------------
# 1. Jazzy Fender Rhodes Electric Piano
# ---------------------------------------------------------------------------

@dataclass
class _RhodesVoice:
    freq: float
    vel: float
    pan: float
    decay_s: float
    delay_samp: int
    phase: float = 0.0
    mod_phase: float = 0.0
    age: int = 0
    alive: bool = True


class RhodesSynth:
    """Polyphonic jazzy Rhodes electric piano with FM tine, bark, and stereo tremolo."""

    def __init__(self, max_voices: int = 16):
        self.max_voices = max_voices
        self.voices: List[_RhodesVoice] = []
        self._trem_phase = 0.0
        self._lp = OnePoleLP(fc=7200.0, channels=2)
        self.last_pitch_hz: float = 261.63
        self.last_root_midi: int = 53
        self.last_quality: str = "min9"

    def reset(self) -> None:
        self.voices.clear()
        self._lp.reset()

    def trigger(
        self,
        midi: float,
        *,
        chord: Optional[str] = None,
        gain: float = 0.78,
        pan: float = 0.0,
        release: float = 1.6,
        offset: int = 0,
        strum_ms: float = 11.0,
    ) -> None:
        notes = chord_notes(midi, chord) if chord else (float(midi),)
        # Keep jazzy Rhodes chord voicings in the golden midrange (above bass/Reese)
        if chord and notes and notes[0] < 57.0:
            notes = tuple(m + 12.0 for m in notes)
        vel = max(0.05, min(1.3, float(gain)))
        dec = max(0.25, min(3.8, float(release)))
        self.last_root_midi = int(round(midi))
        if chord:
            self.last_quality = chord
        self.last_pitch_hz = float(midi_to_hz(notes[-1]))

        n_notes = len(notes)
        strum_samp = int(strum_ms * 0.001 * SR)
        for i, m in enumerate(notes):
            # Spread voices gently across stereo field like miked tines
            spread = ((i / max(1, n_notes - 1)) - 0.5) * 0.45 if n_notes > 1 else 0.0
            p = max(-0.85, min(0.85, pan + spread))
            v = _RhodesVoice(
                freq=float(midi_to_hz(m)),
                vel=vel / (1.0 + 0.28 * max(0, n_notes - 1)),
                pan=p,
                decay_s=dec * (1.08 - 0.06 * i),
                delay_samp=max(0, int(offset)) + i * strum_samp,
            )
            self.voices.append(v)
        if len(self.voices) > self.max_voices:
            self.voices = self.voices[-self.max_voices :]

    def render(self, n_block: int = BLOCK, tremolo_hz: float = 4.4, tremolo_depth: float = 0.34) -> np.ndarray:
        out = np.zeros((2, n_block), dtype=np.float64)
        if not self.voices:
            return out

        alive: List[_RhodesVoice] = []
        for v in self.voices:
            if v.delay_samp >= n_block:
                v.delay_samp -= n_block
                alive.append(v)
                continue
            start = v.delay_samp
            v.delay_samp = 0
            m = n_block - start
            t_idx = np.arange(m, dtype=np.float64)
            t = (v.age + t_idx) / SR
            v.age += m

            # Attack + long warm piano decay
            atk = 1.0 - np.exp(-t / 0.0035)
            env = atk * np.exp(-t / v.decay_s)
            if float(env[-1]) < 1e-4 and v.age > int(0.05 * SR):
                v.alive = False

            # Fundamental + subtle 2nd harmonic warmth + FM bell tine (7:1 ratio, 65ms decay)
            ph = v.phase + (TAU * v.freq / SR) * t_idx
            v.phase = float((v.phase + TAU * v.freq * m / SR) % TAU)
            mod_ratio = 7.0 if v.freq < 520.0 else 5.0
            mph = v.mod_phase + (TAU * v.freq * mod_ratio / SR) * t_idx
            v.mod_phase = float((v.mod_phase + TAU * v.freq * mod_ratio * m / SR) % TAU)

            tine_env = np.exp(-t / 0.072)
            fm_idx = 0.72 * v.vel * tine_env
            body = np.sin(ph + fm_idx * np.sin(mph))
            warm2 = 0.22 * np.sin(2.0 * ph + 0.25) * np.exp(-t / (v.decay_s * 0.60))
            bell3 = 0.14 * np.sin(3.0 * ph + 0.6) * tine_env
            # Soft hammer click
            thump = 0.14 * np.sin(TAU * 420.0 * t) * np.exp(-t / 0.007)
            sig = (body + warm2 + bell3 + thump) * env * v.vel
            # Velocity-responsive electromechanical Rhodes bark
            sig = asym_clip(sig, drive=1.1 + 0.80 * v.vel, bias=0.14) * 0.82

            gl, gr = pan_gains(v.pan)
            out[0, start:] += sig * gl
            out[1, start:] += sig * gr
            if v.alive:
                alive.append(v)
        self.voices = alive

        # Classic Fender Rhodes Suitcase stereo autopan / tremolo
        t_b = np.arange(n_block, dtype=np.float64)
        lfo = np.sin(self._trem_phase + (TAU * tremolo_hz / SR) * t_b)
        self._trem_phase = float((self._trem_phase + TAU * tremolo_hz * n_block / SR) % TAU)
        out[0] *= 1.0 - tremolo_depth * 0.5 * (1.0 - lfo)
        out[1] *= 1.0 - tremolo_depth * 0.5 * (1.0 + lfo)
        return self._lp.process(out, fc=6800.0)


# ---------------------------------------------------------------------------
# 2. Filtered Detuned Reese Bass (Stereo Saws + ZDF Sweep + Clean Mono Sub)
# ---------------------------------------------------------------------------

class ReeseSynth:
    """Monophonic classic D&B/Jungle Reese bass with stereo detuned saws & mono sub."""

    def __init__(self):
        self.freq = 55.0
        self.target_freq = 55.0
        self.slide_s = 0.065
        self.cutoff = 420.0
        self.res = 2.2
        self.gain = 0.0
        self.env = 0.0
        self.gate_rem = 0
        self.release_s = 0.22
        self._ph = np.array([0.0, 0.31, 0.67], dtype=np.float64)
        self._sub_ph = 0.0
        self._lfo_ph = 0.0
        self._svf = ZDFSVF(fc=420.0, q=2.2, mode="lp", channels=2, drive=0.55)
        self._hp = OnePoleHP(fc=135.0, channels=2)
        self.last_pitch_hz = 55.0

    def reset(self) -> None:
        self.env = 0.0
        self.gate_rem = 0
        self._svf.reset()
        self._hp.reset()

    def trigger(
        self,
        midi: float,
        *,
        gain: float = 0.85,
        cutoff: float = 480.0,
        resonance: float = 2.2,
        slide: float = 0.065,
        duration_s: float = 0.65,
        release: float = 0.24,
    ) -> None:
        hz = float(midi_to_hz(midi))
        if self.env < 0.05:
            self.freq = hz
        self.target_freq = hz
        self.last_pitch_hz = hz
        self.slide_s = max(0.004, float(slide))
        self.cutoff = max(90.0, min(6000.0, float(cutoff)))
        self.res = max(0.7, min(10.0, float(resonance)))
        self.gain = max(0.0, min(1.4, float(gain)))
        self.release_s = max(0.04, float(release))
        self.gate_rem = max(int(0.06 * SR), int(duration_s * SR))

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        if self.env < 1e-4 and self.gate_rem <= 0:
            return np.zeros((2, n_block), dtype=np.float64)

        t_idx = np.arange(n_block, dtype=np.float64)
        # Smooth exponential portamento
        tau_p = max(0.003, self.slide_s)
        f_curve = self.target_freq + (self.freq - self.target_freq) * np.exp(-t_idx / (tau_p * SR))
        self.freq = float(f_curve[-1])

        # Envelope
        if self.gate_rem > 0:
            hold = min(n_block, self.gate_rem)
            self.gate_rem -= hold
            env = np.empty(n_block, dtype=np.float64)
            # Smooth attack towards 1.0 during gate
            a_atk = np.exp(-np.arange(hold, dtype=np.float64) / (0.014 * SR))
            env[:hold] = 1.0 - (1.0 - self.env) * a_atk
            e_end = float(env[hold - 1])
            if hold < n_block:
                env[hold:] = e_end * np.exp(-np.arange(1, n_block - hold + 1, dtype=np.float64) / (self.release_s * SR))
        else:
            env = self.env * np.exp(-np.arange(1, n_block + 1, dtype=np.float64) / (self.release_s * SR))
        self.env = float(env[-1])

        # 3 detuned PolyBLEP saws (0c, -16c, +17c) with subtle stereo chorus spread
        detune = (1.0, 0.9908, 1.0099)
        saws = np.empty((3, n_block), dtype=np.float64)
        for i, d in enumerate(detune):
            dt = (f_curve * d) / SR
            ph = (self._ph[i] + np.cumsum(dt)) % 1.0
            self._ph[i] = float(ph[-1])
            saws[i] = (2.0 * ph - 1.0) - polyblep(ph, dt)

        # Stereo saw mids (L gets saw0 + saw1, R gets saw0 + saw2)
        stereo = np.empty((2, n_block), dtype=np.float64)
        stereo[0] = (0.48 * saws[0] + 0.56 * saws[1] + 0.18 * saws[2])
        stereo[1] = (0.48 * saws[0] + 0.18 * saws[1] + 0.56 * saws[2])

        # Slow breathing LFO filter sweep around target cutoff
        lfo = np.sin(self._lfo_ph + (TAU * 0.65 / SR) * t_idx)
        self._lfo_ph = float((self._lfo_ph + TAU * 0.65 * n_block / SR) % TAU)
        fc_arr = np.clip(self.cutoff * (0.68 + 0.52 * (0.5 + 0.5 * lfo)) * (0.45 + 0.65 * env), 90.0, 6500.0)
        filt = self._svf.process(stereo, fc=fc_arr, q=self.res, sub_blocks=4)
        # Keep stereo saws clean above 135 Hz so they don't phase-cancel the sub
        mids = self._hp.process(asym_clip(filt, drive=1.45, bias=0.10), fc=135.0)

        # Clean rock-solid mono fundamental sub-sine + tiny 2nd harmonic warmth
        sub_inc = TAU * f_curve / SR
        sub_ph = self._sub_ph + np.cumsum(sub_inc)
        self._sub_ph = float(sub_ph[-1] % TAU)
        sub = np.sin(sub_ph) * 0.72 + 0.12 * np.sin(2.0 * sub_ph)

        out = np.empty((2, n_block), dtype=np.float64)
        out[0] = (mids[0] * 0.68 + sub) * env * self.gain * 0.85
        out[1] = (mids[1] * 0.68 + sub) * env * self.gain * 0.85
        return out


# ---------------------------------------------------------------------------
# 3. Heavy 808 Sub & Clipped 808 Bass Slides (Jungle & Phonk)
# ---------------------------------------------------------------------------

class Sub808Synth:
    """Monophonic 808 sub with pitch punch, legato slides, and clipped Phonk overdrive."""

    def __init__(self):
        self.freq = 44.0
        self.target_freq = 44.0
        self.slide_s = 0.055
        self.shape = 0.25      # 0..0.35 = warm jungle 808; 0.4..1.0 = clipped phonk growl
        self.cutoff = 620.0
        self.gain = 0.9
        self.env = 0.0
        self.decay_s = 0.95
        self.punch_age = 100000
        self.phase = 0.0
        self._lp = ZDFSVF(fc=620.0, q=0.95, mode="lp", channels=1)
        self.last_pitch_hz = 44.0

    def reset(self) -> None:
        self.env = 0.0
        self._lp.reset()

    def trigger(
        self,
        midi: float,
        *,
        gain: float = 0.92,
        shape: float = 0.25,
        slide: float = 0.05,
        release: float = 0.92,
        cutoff: float = 650.0,
        legato: bool = False,
    ) -> None:
        hz = float(midi_to_hz(midi))
        if not legato or self.env < 0.08:
            self.freq = hz
            self.punch_age = 0
            self.env = 1.0
        else:
            # Legato glide (Phonk/Jungle 808 slide!)
            self.env = max(self.env, 0.82)
        self.target_freq = hz
        self.last_pitch_hz = hz
        self.slide_s = max(0.008, float(slide))
        self.shape = max(0.0, min(1.0, float(shape)))
        self.decay_s = max(0.14, min(2.4, float(release)))
        self.cutoff = max(140.0, min(3200.0, float(cutoff)))
        self.gain = max(0.0, min(1.4, float(gain)))

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        if self.env < 1e-4:
            return np.zeros((2, n_block), dtype=np.float64)

        t_idx = np.arange(n_block, dtype=np.float64)
        # Smooth glide towards target note
        tau_s = max(0.005, self.slide_s)
        f_base = self.target_freq + (self.freq - self.target_freq) * np.exp(-t_idx / (tau_s * SR))
        self.freq = float(f_base[-1])

        # Classic 808 transient pitch drop (adds chest thump on note onset)
        t_punch = (self.punch_age + t_idx) / SR
        self.punch_age += n_block
        f_inst = f_base * (1.0 + 1.15 * np.exp(-t_punch / 0.019))

        # Amplitude envelope (2 ms clickless attack, long sustained 808 tail)
        atk = np.minimum(1.0, (t_punch + 0.0005) / 0.0025)
        env = self.env * np.exp(-t_idx / (self.decay_s * SR)) * atk
        self.env = float(env[-1]) * math.exp(-1.0 / (self.decay_s * SR))

        ph = self.phase + np.cumsum(TAU * f_inst / SR)
        self.phase = float(ph[-1] % TAU)

        # Core sine + tiny triangle harmonic for presence on headphones/laptops
        core = np.sin(ph) + 0.14 * np.sin(2.0 * ph) + 0.06 * np.sin(3.0 * ph)
        sig = core * env

        if self.shape > 0.35:
            # Clipped Phonk 808 growl: asymmetric overdrive -> warm resonant LPF (~550 Hz)
            drive = 1.6 + 6.5 * (self.shape - 0.35)
            sat = asym_clip(sig, drive=drive, bias=0.18)
            sig = self._lp.process(sat, fc=self.cutoff, q=1.15) * 0.92
            # Reinforce clean fundamental sub underneath clipped growl
            sig = 0.65 * sig + 0.48 * np.sin(ph) * env
        else:
            # Warm Jungle tube 808 sub
            drive = 1.05 + 1.8 * self.shape
            sig = asym_clip(sig, drive=drive, bias=0.08)

        mono = sig * self.gain * 0.90
        return np.vstack([mono, mono])


# ---------------------------------------------------------------------------
# 4. Authentic Roland TR-808 Cowbell (Exact 1 : 1.4815 Ratio + Tracking BPF)
# ---------------------------------------------------------------------------

@dataclass
class _CowbellVoice:
    freq: float
    vel: float
    pan: float
    decay_s: float
    offset: int
    age: int = 0
    ph1: float = 0.0
    ph2: float = 0.23
    svf: ZDFSVF = field(default_factory=lambda: ZDFSVF(fc=720.0, q=3.4, mode="bp", channels=1))
    alive: bool = True


class Cowbell808Synth:
    """Authentic TR-808 Cowbell for Memphis / Drift Phonk melodic leads.

    Two PolyBLEP square waves locked to the exact hardware 1 : 1.4815 ratio
    -> swing-VCA asymmetric saturation -> tracking resonant BPF (Q~3.5)
    -> dual-stage envelope (32 ms transient clack + 360 ms metallic ring).
    """

    RATIO: float = 1.4815

    def __init__(self, max_voices: int = 6):
        self.max_voices = max_voices
        self.voices: List[_CowbellVoice] = []
        self.last_pitch_hz: float = 540.0

    def reset(self) -> None:
        self.voices.clear()

    def trigger(
        self,
        midi: float = 73.0,
        *,
        gain: float = 0.9,
        pan: float = 0.0,
        release: float = 0.36,
        offset: int = 0,
    ) -> None:
        hz = float(midi_to_hz(midi))
        self.last_pitch_hz = hz
        # Slightly choke overlapping cowbells so rapid phonk riffs stay crisp
        for v in self.voices:
            v.decay_s = min(v.decay_s, 0.08)
        bpf_fc = max(320.0, min(6000.0, hz * 1.32))
        voice = _CowbellVoice(
            freq=hz,
            vel=max(0.05, min(1.4, float(gain))),
            pan=float(pan),
            decay_s=max(0.09, min(0.85, float(release))),
            offset=max(0, int(offset)),
            svf=ZDFSVF(fc=bpf_fc, q=3.4, mode="bp", channels=1),
        )
        self.voices.append(voice)
        if len(self.voices) > self.max_voices:
            self.voices = self.voices[-self.max_voices :]

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        out = np.zeros((2, n_block), dtype=np.float64)
        if not self.voices:
            return out

        alive: List[_CowbellVoice] = []
        for v in self.voices:
            if v.offset >= n_block:
                v.offset -= n_block
                alive.append(v)
                continue
            start = v.offset
            v.offset = 0
            m = n_block - start
            t_idx = np.arange(m, dtype=np.float64)
            t = (v.age + t_idx) / SR
            v.age += m

            # Exact locked 1 : 1.4815 PolyBLEP square oscillator pair
            dt1 = v.freq / SR
            dt2 = (v.freq * self.RATIO) / SR
            p1 = (v.ph1 + dt1 * t_idx) % 1.0
            p2 = (v.ph2 + dt2 * t_idx) % 1.0
            v.ph1 = float((v.ph1 + dt1 * m) % 1.0)
            v.ph2 = float((v.ph2 + dt2 * m) % 1.0)

            sq1 = np.where(p1 < 0.5, 1.0, -1.0) + polyblep(p1, dt1) - polyblep((p1 + 0.5) % 1.0, dt1)
            sq2 = np.where(p2 < 0.5, 1.0, -1.0) + polyblep(p2, dt2) - polyblep((p2 + 0.5) % 1.0, dt2)
            raw = 0.52 * sq1 + 0.48 * sq2

            # Swing-VCA soft-clip saturation -> tracking resonant BPF
            sat = asym_clip(raw, drive=1.85, bias=0.14)
            bp = v.svf.process(sat, fc=v.freq * 1.32, q=3.4)

            # Dual-stage 808 envelope: fast transient clack (32 ms) + metallic ring
            atk = 1.0 - np.exp(-t / 0.0009)
            env = atk * (0.58 * np.exp(-t / 0.032) + 0.55 * np.exp(-t / v.decay_s))
            if float(env[-1]) < 1e-4 and v.age > int(0.05 * SR):
                v.alive = False

            # Tape drive warmth
            sig = asym_clip(bp * env * 2.1, drive=1.75, bias=0.10) * v.vel * 0.72
            gl, gr = pan_gains(v.pan)
            out[0, start:] += sig * gl
            out[1, start:] += sig * gr
            if v.alive:
                alive.append(v)
        self.voices = alive
        return out


# ---------------------------------------------------------------------------
# 5. Distorted Gabber Kick & Electronic Drum One-Shots (909/Trap/Breakcore)
# ---------------------------------------------------------------------------

def _synth_gabber_kick(rng: np.random.Generator, pitch_scale: float = 1.0) -> np.ndarray:
    """Authentic Distorted Gabber Kick: 909 pitch drop -> clip -> 800 Hz peak -> clip."""
    L = int(0.32 * SR)
    t = np.arange(L, dtype=np.float64) / SR
    f = (48.0 + 245.0 * np.exp(-t / 0.028)) * pitch_scale
    ph = TAU * np.cumsum(f) / SR
    env = (1.0 - np.exp(-t / 0.0008)) * np.exp(-t / 0.175)
    core = np.sin(ph) * env

    # Stage 1: hard clip + subtle wavefold crunch
    s1 = np.tanh(core * 4.8) + 0.16 * np.sin(core * 5.2)
    # Resonant 800 Hz nasal gabber mid-bite + 320 Hz scoop (via fast FFT EQ)
    nfft = 1 << (L - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    nasal = 1.0 + 1.55 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 1.0) / 820.0)) / 0.35) ** 2)
    scoop = 1.0 - 0.42 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 1.0) / 310.0)) / 0.40) ** 2)
    lp = 1.0 / np.sqrt(1.0 + (freqs / 5600.0) ** 4)
    eq = np.fft.irfft(np.fft.rfft(s1, n=nfft) * (nasal * scoop * lp), n=nfft)[:L]
    # Stage 2: asymmetric hard-ish clipper
    s2 = asym_clip(eq, drive=3.2, bias=0.16) * env * 0.95
    return np.vstack([s2, s2])


def _synth_punch_kick(rng: np.random.Generator, punchy: bool = False) -> np.ndarray:
    """Punchy 909 / trap kick with tight click and sub weight."""
    L = int(0.24 * SR)
    t = np.arange(L, dtype=np.float64) / SR
    f = 45.0 + (165.0 if punchy else 135.0) * np.exp(-t / 0.022)
    ph = TAU * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.135) * (1.0 - np.exp(-t / 0.001))
    click = rng.standard_normal(L) * np.exp(-t / 0.0025) * (0.45 if punchy else 0.25)
    sig = asym_clip(body + click, drive=2.3 if punchy else 1.45, bias=0.12) * 0.92
    return np.vstack([sig, sig])


def _synth_clap(rng: np.random.Generator) -> np.ndarray:
    """Classic staggered 4-burst analog handclap with wide stereo tail."""
    L = int(0.22 * SR)
    t = np.arange(L, dtype=np.float64) / SR
    noise = rng.standard_normal((2, L))
    # Bandpass around 1.25 kHz via FFT
    nfft = 1 << (L - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    w = np.maximum(f, 1.0) / 1350.0
    H = (1j * w / 1.4) / (1.0 + 1j * w / 1.4 - w * w)
    bp = np.fft.irfft(np.fft.rfft(noise, n=nfft, axis=-1) * H, n=nfft, axis=-1)[:, :L]
    env = np.zeros(L, dtype=np.float64)
    for d_ms, amp, dec in ((0.0, 0.95, 0.007), (9.0, 0.85, 0.008), (18.5, 0.90, 0.009), (27.0, 0.78, 0.068)):
        dt = t - d_ms * 0.001
        env += np.where(dt >= 0.0, amp * np.exp(-dt / dec), 0.0)
    return asym_clip(bp * env[None, :] * 1.9, drive=1.5) * 0.82


def _synth_trap_hat(rng: np.random.Generator, open_hat: bool = False) -> np.ndarray:
    """Crisp metallic 808/909 hi-hat for Phonk triplet/32nd trap rolls."""
    dec = 0.165 if open_hat else 0.032
    L = int(max(0.08, dec * 4.0) * SR)
    t = np.arange(L, dtype=np.float64) / SR
    ratios = (1.0, 1.37, 1.71, 2.13, 2.66, 3.29)
    metal = sum(np.tanh(2.5 * np.sin(TAU * 425.0 * r * t)) for r in ratios) / len(ratios)
    noise = rng.standard_normal((2, L))
    mix = np.vstack([metal * 0.65 + noise[0] * 0.55, metal * 0.65 + noise[1] * 0.55])
    nfft = 1 << (L - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    hp = 1.0 / np.sqrt(1.0 + (7200.0 / np.maximum(f, 1.0)) ** 4)
    filt = np.fft.irfft(np.fft.rfft(mix, n=nfft, axis=-1) * hp, n=nfft, axis=-1)[:, :L]
    env = (1.0 - np.exp(-t / 0.0005)) * np.exp(-t / dec)
    return filt * env[None, :] * 0.75


def _synth_electronic_snare(rng: np.random.Generator) -> np.ndarray:
    """Punchy electronic trap/D&B snare (tight body + bright crack)."""
    L = int(0.22 * SR)
    t = np.arange(L, dtype=np.float64) / SR
    f = 205.0 * (1.0 + 0.35 * np.exp(-t / 0.008))
    body = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / 0.068)
    noise = rng.standard_normal((2, L))
    nfft = 1 << (L - 1).bit_length()
    fr = np.fft.rfftfreq(nfft, 1.0 / SR)
    bp = (1.0 / np.sqrt(1.0 + (1200.0 / np.maximum(fr, 1.0)) ** 4)) * (1.0 / np.sqrt(1.0 + (fr / 9500.0) ** 4))
    wires = np.fft.irfft(np.fft.rfft(noise, n=nfft, axis=-1) * bp, n=nfft, axis=-1)[:, :L] * np.exp(-t / 0.115)[None, :]
    out = np.vstack([body * 0.72 + wires[0] * 0.85, body * 0.72 + wires[1] * 0.85])
    return asym_clip(out, drive=1.7, bias=0.10) * 0.88


@dataclass
class _OneShotVoice:
    buf: np.ndarray
    pos: float
    speed: float
    gain: float
    pan: float
    crush: float
    coarse: int
    offset: int
    alive: bool = True


class DrumSynth:
    """Polyphonic one-shot drum synth (gabber, kick, phonk kick, snare, clap, hh, oh)."""

    def __init__(self, seed: int = 909):
        rng = np.random.default_rng(seed)
        self.samples: Dict[str, np.ndarray] = {
            "bd": _synth_punch_kick(rng, punchy=False),
            "kick": _synth_punch_kick(rng, punchy=False),
            "pkick": _synth_punch_kick(rng, punchy=True),
            "gabber": _synth_gabber_kick(rng, pitch_scale=1.0),
            "sd": _synth_electronic_snare(rng),
            "snare": _synth_electronic_snare(rng),
            "cp": _synth_clap(rng),
            "clap": _synth_clap(rng),
            "hh": _synth_trap_hat(rng, open_hat=False),
            "oh": _synth_trap_hat(rng, open_hat=True),
        }
        self.voices: List[_OneShotVoice] = []

    def reset(self) -> None:
        self.voices.clear()

    def trigger(
        self,
        name: str,
        *,
        gain: float = 0.9,
        speed: float = 1.0,
        pan: float = 0.0,
        crush: float = 0.0,
        coarse: int = 1,
        offset: int = 0,
    ) -> None:
        buf = self.samples.get(name)
        if buf is None:
            return
        spd = max(0.25, min(4.0, abs(float(speed))))
        self.voices.append(
            _OneShotVoice(
                buf=buf,
                pos=0.0,
                speed=spd,
                gain=max(0.0, min(1.5, float(gain))),
                pan=float(pan),
                crush=float(crush),
                coarse=max(1, int(round(coarse))),
                offset=max(0, int(offset)),
            )
        )
        if len(self.voices) > 20:
            self.voices = self.voices[-20:]

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        out = np.zeros((2, n_block), dtype=np.float64)
        if not self.voices:
            return out
        alive: List[_OneShotVoice] = []
        for v in self.voices:
            if v.offset >= n_block:
                v.offset -= n_block
                alive.append(v)
                continue
            start = v.offset
            v.offset = 0
            buf_n = v.buf.shape[1]
            rem = int(math.ceil((buf_n - 1 - v.pos) / v.speed))
            avail = min(n_block - start, rem)
            if avail <= 0:
                continue
            p = v.pos + np.arange(avail, dtype=np.float64) * v.speed
            v.pos += avail * v.speed
            i0 = np.clip(np.floor(p).astype(np.int64), 0, buf_n - 2)
            fr = p - i0
            seg = v.buf[:, i0] * (1.0 - fr)[None, :] + v.buf[:, i0 + 1] * fr[None, :]
            if v.crush > 0.5 or v.coarse > 1:
                seg = apply_bitcrush(seg, crush=v.crush, coarse=v.coarse)
            gl, gr = pan_gains(v.pan)
            out[0, start : start + avail] += seg[0] * (v.gain * gl * 1.4142)
            out[1, start : start + avail] += seg[1] * (v.gain * gr * 1.4142)
            if v.pos < buf_n - 1.5:
                alive.append(v)
        self.voices = alive
        return out


# ---------------------------------------------------------------------------
# 6. Resonant 303 Acid Bassline Synth
# ---------------------------------------------------------------------------

class Acid303Synth:
    """Monophonic TB-303 style acid bassline with squelchy high-Q ZDF sweep & accent."""

    def __init__(self):
        self.freq = 65.4
        self.target_freq = 65.4
        self.slide_s = 0.055
        self.phase = 0.0
        self.amp_env = 0.0
        self.flt_env = 0.0
        self.decay_s = 0.22
        self.cutoff = 340.0
        self.res = 7.5
        self.env_mod = 2400.0
        self.shape = 0.0       # 0 = saw, 1 = square
        self.gain = 0.8
        self.pan = 0.0
        self._svf = ZDFSVF(fc=400.0, q=7.5, mode="lp", channels=1, drive=0.45)
        self.last_pitch_hz = 65.4

    def reset(self) -> None:
        self.amp_env = 0.0
        self.flt_env = 0.0
        self._svf.reset()

    def trigger(
        self,
        midi: float,
        *,
        gain: float = 0.85,
        cutoff: float = 360.0,
        resonance: float = 7.5,
        release: float = 0.24,
        slide: float = 0.055,
        shape: float = 0.0,
        pan: float = 0.0,
    ) -> None:
        hz = float(midi_to_hz(midi))
        accent = gain > 0.92
        if self.amp_env < 0.12:
            self.freq = hz
        self.target_freq = hz
        self.last_pitch_hz = hz
        self.slide_s = max(0.005, float(slide))
        self.cutoff = max(120.0, min(3600.0, float(cutoff)))
        self.res = max(1.2, min(14.0, float(resonance) * (1.22 if accent else 1.0)))
        self.decay_s = max(0.06, min(0.85, float(release)))
        self.env_mod = (3400.0 if accent else 2100.0)
        self.shape = max(0.0, min(1.0, float(shape)))
        self.gain = max(0.0, min(1.4, float(gain)))
        self.pan = float(pan)
        self.amp_env = 1.0
        self.flt_env = 1.15 if accent else 0.92

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        if self.amp_env < 1e-4:
            return np.zeros((2, n_block), dtype=np.float64)

        t_idx = np.arange(n_block, dtype=np.float64)
        f_curve = self.target_freq + (self.freq - self.target_freq) * np.exp(-t_idx / (self.slide_s * SR))
        self.freq = float(f_curve[-1])

        dt = f_curve / SR
        ph = (self.phase + np.cumsum(dt)) % 1.0
        self.phase = float(ph[-1])

        saw = (2.0 * ph - 1.0) - polyblep(ph, dt)
        sq = np.where(ph < 0.5, 1.0, -1.0) + polyblep(ph, dt) - polyblep((ph + 0.5) % 1.0, dt)
        osc = saw * (1.0 - self.shape) + sq * self.shape

        amp = self.amp_env * np.exp(-t_idx / (self.decay_s * SR))
        fenv = self.flt_env * np.exp(-t_idx / (max(0.04, self.decay_s * 0.62) * SR))
        self.amp_env = float(amp[-1]) * math.exp(-1.0 / (self.decay_s * SR))
        self.flt_env = float(fenv[-1]) * math.exp(-1.0 / (max(0.04, self.decay_s * 0.62) * SR))

        fc_arr = np.clip(self.cutoff + self.env_mod * (fenv * fenv), 100.0, 9500.0)
        filt = self._svf.process(osc, fc=fc_arr, q=self.res, sub_blocks=8)
        sig = asym_clip(filt * amp, drive=2.2, bias=0.15) * self.gain * 0.76
        gl, gr = pan_gains(self.pan)
        return np.vstack([sig * gl, sig * gr])


# ---------------------------------------------------------------------------
# 7. Dub Siren, Minor Skank Chord Stabs & Build Risers
# ---------------------------------------------------------------------------

class DubFXSynth:
    """Reggae/Jungle Dub Siren, bandpassed dub minor skank stabs, and noise risers."""

    def __init__(self, seed: int = 777):
        self.rng = np.random.default_rng(seed)
        # Dub siren state
        self._siren_rem = 0
        self._siren_total = 1
        self._siren_ph = 0.0
        self._siren_lfo = 0.0
        self._siren_base = 520.0
        self._siren_rate = 6.2
        self._siren_gain = 0.65
        self._siren_pan = 0.0
        self._siren_bp = ZDFSVF(fc=950.0, q=1.5, mode="bp", channels=1)

        # Dub skank chord voices (staccato bandpassed minor stabs)
        self._stabs: List[Tuple[Tuple[float, ...], float, float, int, int, float]] = []
        self._stab_bp = ZDFSVF(fc=1350.0, q=1.4, mode="bp", channels=2)

        # Tension riser noise sweep
        self._riser_rem = 0
        self._riser_total = 1
        self._riser_gain = 0.5
        self._riser_svf = ZDFSVF(fc=600.0, q=2.4, mode="bp", channels=2)

    def reset(self) -> None:
        self._siren_rem = 0
        self._stabs.clear()
        self._riser_rem = 0
        self._siren_bp.reset()
        self._stab_bp.reset()
        self._riser_svf.reset()

    def trigger_siren(
        self,
        midi: float = 72.0,
        *,
        gain: float = 0.65,
        duration_s: float = 0.85,
        rate_hz: float = 6.2,
        pan: float = 0.0,
    ) -> None:
        self._siren_base = max(240.0, min(1400.0, float(midi_to_hz(midi))))
        self._siren_rate = max(1.5, min(16.0, float(rate_hz)))
        self._siren_gain = max(0.0, min(1.2, float(gain)))
        self._siren_pan = float(pan)
        self._siren_total = max(BLOCK, int(duration_s * SR))
        self._siren_rem = self._siren_total
        self._siren_lfo = 0.0

    def trigger_skank(
        self,
        midi: float = 53.0,
        *,
        chord: str = "dubm",
        gain: float = 0.72,
        pan: float = 0.0,
        duration_s: float = 0.14,
    ) -> None:
        freqs = tuple(float(midi_to_hz(m)) for m in chord_notes(midi, chord))
        self._stabs.append((freqs, max(0.0, min(1.3, float(gain))), float(pan), 0, max(int(0.05 * SR), int(duration_s * SR)), 0.0))
        if len(self._stabs) > 6:
            self._stabs = self._stabs[-6:]

    def trigger_riser(self, duration_s: float = 3.5, gain: float = 0.52) -> None:
        self._riser_total = max(BLOCK, int(duration_s * SR))
        self._riser_rem = self._riser_total
        self._riser_gain = max(0.0, min(1.0, float(gain)))

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        out = np.zeros((2, n_block), dtype=np.float64)
        t_idx = np.arange(n_block, dtype=np.float64)

        # 1. Dub Siren (LFO-swept vintage square/sine -> bandpass + tape grit)
        if self._siren_rem > 0:
            m = min(n_block, self._siren_rem)
            prog = 1.0 - (self._siren_rem - np.arange(m, dtype=np.float64)) / max(1, self._siren_total)
            self._siren_rem -= m
            lfo = np.sin(self._siren_lfo + (TAU * self._siren_rate / SR) * np.arange(m, dtype=np.float64))
            self._siren_lfo = float((self._siren_lfo + TAU * self._siren_rate * m / SR) % TAU)
            # Sweeps 0.75x .. 1.95x base freq with classic descending tail
            f = self._siren_base * (0.85 + 0.55 * (0.5 + 0.5 * lfo)) * (1.0 - 0.18 * prog)
            dt = f / SR
            ph = (self._siren_ph + np.cumsum(dt)) % 1.0
            self._siren_ph = float(ph[-1])
            sq = np.where(ph < 0.5, 1.0, -1.0) + polyblep(ph, dt) - polyblep((ph + 0.5) % 1.0, dt)
            sig = 0.65 * sq + 0.35 * np.sin(TAU * ph)
            env = np.minimum(1.0, prog / 0.04) * np.minimum(1.0, (1.0 - prog) / 0.14)
            bp = self._siren_bp.process(sig * env, fc=1050.0, q=1.35)
            sat = asym_clip(bp * 1.4, drive=1.6, bias=0.12) * self._siren_gain * 0.62
            gl, gr = pan_gains(self._siren_pan)
            out[0, :m] += sat * gl
            out[1, :m] += sat * gr

        # 2. Dub Minor Skank Chord Stabs (staccato organ/brass slice -> bandpass)
        if self._stabs:
            stab_bus = np.zeros((2, n_block), dtype=np.float64)
            kept = []
            for freqs, g, p, age, total, _ in self._stabs:
                rem = total - age
                if rem <= 0:
                    continue
                m = min(n_block, rem)
                t = (age + np.arange(m, dtype=np.float64)) / SR
                chord_sig = np.zeros(m, dtype=np.float64)
                for k, hz in enumerate(freqs):
                    # Organ/brass-like rich odd+even harmonics
                    ph = TAU * hz * t + k * 0.7
                    chord_sig += 0.60 * np.sin(ph) + 0.32 * np.tanh(2.2 * np.sin(ph)) + 0.18 * np.sin(2.0 * ph)
                chord_sig /= max(1.0, math.sqrt(len(freqs)))
                env = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / max(0.035, (total / SR) * 0.42))
                s = asym_clip(chord_sig * env, drive=1.7, bias=0.10) * g * 0.70
                gl, gr = pan_gains(p)
                stab_bus[0, :m] += s * gl
                stab_bus[1, :m] += s * gr
                if age + m < total:
                    kept.append((freqs, g, p, age + m, total, 0.0))
            self._stabs = kept
            out += self._stab_bp.process(stab_bus, fc=1320.0, q=1.25) * 1.35

        # 3. Stereo Bandpassed Build Riser
        if self._riser_rem > 0:
            m = min(n_block, self._riser_rem)
            prog = 1.0 - (self._riser_rem - np.arange(m, dtype=np.float64)) / max(1, self._riser_total)
            self._riser_rem -= m
            noise = self.rng.standard_normal((2, m))
            fc_arr = 280.0 * (22.0 ** prog)
            env = (prog ** 1.6) * np.minimum(1.0, (1.0 - prog) / 0.04) * self._riser_gain * 0.55
            # Pad to n_block if needed
            if m < n_block:
                nz = np.zeros((2, n_block), dtype=np.float64)
                nz[:, :m] = noise * env[None, :]
                fc_full = np.full(n_block, float(fc_arr[-1]), dtype=np.float64)
                fc_full[:m] = fc_arr
                out += self._riser_svf.process(nz, fc=fc_full, q=2.6, sub_blocks=4)
            else:
                out += self._riser_svf.process(noise * env[None, :], fc=fc_arr, q=2.6, sub_blocks=4)

        return out


# ---------------------------------------------------------------------------
# 8. Lush Dual-Formant Atmospheric Stereo Pad
# ---------------------------------------------------------------------------

class PadSynth:
    """Evolving atmospheric stereo chord pad with dual drifting vocal formants."""

    def __init__(self):
        self._freqs: List[float] = list(midi_to_hz(np.array(chord_notes(53, "min9"))))
        self._phases = np.zeros((2, 6), dtype=np.float64)  # L/R detuned oscillators for up to 6 chord notes
        self._lfo1 = 0.0
        self._lfo2 = 1.7
        self._env = 0.0
        self._target_env = 0.0
        self._gain = 0.55
        self._f1 = ZDFSVF(fc=540.0, q=2.2, mode="bp", channels=2)
        self._f2 = ZDFSVF(fc=1480.0, q=2.6, mode="bp", channels=2)
        self._warm_lp = OnePoleLP(fc=1650.0, channels=2)
        self.last_root_midi: int = 53
        self.last_quality: str = "min9"

    def reset(self) -> None:
        self._env = 0.0
        self._target_env = 0.0
        self._f1.reset()
        self._f2.reset()
        self._warm_lp.reset()

    def trigger(
        self,
        midi: float,
        *,
        chord: str = "min9",
        gain: float = 0.58,
        cutoff: float = 1800.0,
    ) -> None:
        notes = chord_notes(midi, chord)[:6]
        self._freqs = [float(midi_to_hz(m)) for m in notes]
        self._gain = max(0.0, min(1.2, float(gain)))
        self._target_env = 1.0
        self._warm_lp.fc = max(400.0, min(5500.0, float(cutoff)))
        self.last_root_midi = int(round(midi))
        self.last_quality = chord

    def release(self) -> None:
        self._target_env = 0.0

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        if self._env < 1e-4 and self._target_env < 1e-4:
            return np.zeros((2, n_block), dtype=np.float64)

        tau = 0.35 if self._target_env > self._env else 0.95
        a = 1.0 - math.exp(-n_block / SR / tau)
        prev_e = self._env
        self._env += (self._target_env - self._env) * a
        env = prev_e + (self._env - prev_e) * (np.arange(n_block, dtype=np.float64) / n_block)

        t_idx = np.arange(n_block, dtype=np.float64)
        raw = np.zeros((2, n_block), dtype=np.float64)
        n_n = len(self._freqs)
        norm = 1.0 / max(1.0, math.sqrt(n_n))

        for i, hz in enumerate(self._freqs):
            # Subtle stereo detune (±7 cents) for wide lush string/choir cloud
            fl = hz * (0.9962 + 0.0005 * (i % 3))
            fr = hz * (1.0038 - 0.0005 * (i % 3))
            dt_l = fl / SR
            dt_r = fr / SR
            pl = (self._phases[0, i] + dt_l * t_idx) % 1.0
            pr = (self._phases[1, i] + dt_r * t_idx) % 1.0
            self._phases[0, i] = float((self._phases[0, i] + dt_l * n_block) % 1.0)
            self._phases[1, i] = float((self._phases[1, i] + dt_r * n_block) % 1.0)
            # Softened saw + warm fundamental sine
            sl = 0.55 * (2.0 * pl - 1.0 - polyblep(pl, dt_l)) + 0.45 * np.sin(TAU * pl)
            sr = 0.55 * (2.0 * pr - 1.0 - polyblep(pr, dt_r)) + 0.45 * np.sin(TAU * pr)
            raw[0] += sl * norm
            raw[1] += sr * norm

        # Dual slowly-drifting vocal formants (ah -> oo -> ee shimmer)
        self._lfo1 = (self._lfo1 + TAU * 0.14 * n_block / SR) % TAU
        self._lfo2 = (self._lfo2 + TAU * 0.09 * n_block / SR) % TAU
        fc1 = 520.0 + 180.0 * math.sin(self._lfo1)
        fc2 = 1420.0 + 480.0 * math.sin(self._lfo2)
        form1 = self._f1.process(raw, fc=fc1, q=2.1)
        form2 = self._f2.process(raw, fc=fc2, q=2.5)
        warm = self._warm_lp.process(raw, fc=self._warm_lp.fc)

        mix = (warm * 0.55 + form1 * 0.52 + form2 * 0.34) * (env * self._gain * 0.65)[None, :]
        return soft_clip(mix, drive=1.05)


# ---------------------------------------------------------------------------
# 9. Memphis Lo-Fi Vinyl Crackle & Warm Tape Hiss Bed
# ---------------------------------------------------------------------------

class VinylGrit:
    """Continuous stereo vinyl crackle, dust pops, and warm analog tape hiss."""

    def __init__(self, seed: int = 1995):
        self.rng = np.random.default_rng(seed)
        self._hiss_bp = ZDFSVF(fc=4200.0, q=0.75, mode="bp", channels=2)
        self._pop_bp = ZDFSVF(fc=3600.0, q=2.4, mode="bp", channels=2)
        self._rumble_lp = OnePoleLP(fc=95.0, channels=2)

    def reset(self) -> None:
        self._hiss_bp.reset()
        self._pop_bp.reset()
        self._rumble_lp.reset()

    def render(self, n_block: int = BLOCK, intensity: float = 0.5) -> np.ndarray:
        inten = max(0.0, min(1.5, float(intensity)))
        if inten < 1e-4:
            return np.zeros((2, n_block), dtype=np.float64)

        # Warm stereo tape hiss
        w = self.rng.standard_normal((2, n_block))
        hiss = self._hiss_bp.process(w, fc=4400.0, q=0.68) * 0.042

        # Sparse vinyl dust ticks (~18/sec) + rare warm pops (~2.5/sec)
        ticks = np.zeros((2, n_block), dtype=np.float64)
        n_ticks = self.rng.poisson(0.45 * inten)
        if n_ticks > 0:
            pos = self.rng.integers(0, n_block, size=n_ticks)
            ch = self.rng.integers(0, 2, size=n_ticks)
            amps = self.rng.uniform(0.18, 0.72, size=n_ticks) * self.rng.choice([-1.0, 1.0], size=n_ticks)
            ticks[ch, pos] += amps
        crackle = self._pop_bp.process(ticks, fc=3400.0, q=2.2) * 0.45

        # Tiny warm turntable rumble
        rumble = self._rumble_lp.process(self.rng.standard_normal((2, n_block)), fc=85.0) * 0.015

        return (hiss + crackle + rumble) * inten
