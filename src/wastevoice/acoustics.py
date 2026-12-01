"""Room-acoustic measurements from a recorded impulse response.

An "impulse response" here can be a recorded hand clap, balloon pop, or a
deconvolved sweep. Estimates from a phone and a clap are rough: good for
comparing conditions with the same setup, NOT a substitute for standardized
absorption measurements (ISO 354 / ISO 10534-2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

OCTAVE_BANDS_HZ = (125, 250, 500, 1000, 2000, 4000)


@dataclass
class AcousticResult:
    rt60_t20: Optional[float]  # seconds, from -5..-25 dB, extrapolated to -60 dB
    rt60_t30: Optional[float]  # seconds, from -5..-35 dB, extrapolated to -60 dB
    drr_db: Optional[float]  # direct-to-reverberant ratio, dB
    dynamic_range_db: float  # decay range available above the noise floor


def load_mono(path: str) -> Tuple[np.ndarray, int]:
    data, sr = sf.read(path, always_2d=True)
    return data.mean(axis=1).astype(np.float64), int(sr)


def trim_to_peak(x: np.ndarray, pre_samples: int = 0) -> np.ndarray:
    """Start the response at its loudest sample (the direct sound)."""
    start = max(int(np.argmax(np.abs(x))) - pre_samples, 0)
    return x[start:]


def schroeder_decay_db(ir: np.ndarray) -> np.ndarray:
    """Backward-integrated energy decay curve in dB (0 dB at t=0)."""
    energy = ir ** 2
    edc = np.cumsum(energy[::-1])[::-1]
    edc = edc / max(edc[0], 1e-20)
    return 10.0 * np.log10(np.maximum(edc, 1e-20))


def _rt_from_decay(decay_db: np.ndarray, sr: int, lo: float, hi: float) -> Optional[float]:
    """Fit a line between `lo` and `hi` dB (e.g. -5 and -25) and extrapolate to -60 dB."""
    idx = np.where((decay_db <= lo) & (decay_db >= hi))[0]
    if len(idx) < 10:
        return None
    t = idx / sr
    slope, _ = np.polyfit(t, decay_db[idx], 1)  # dB per second (negative)
    if slope >= 0:
        return None
    return float(-60.0 / slope)


def drr_db(ir: np.ndarray, sr: int, direct_ms: float = 2.5) -> Optional[float]:
    """Energy in the first `direct_ms` after the peak vs. everything after."""
    n = int(sr * direct_ms / 1000.0)
    if n < 1 or len(ir) <= n:
        return None
    direct = np.sum(ir[:n] ** 2)
    reverb = np.sum(ir[n:] ** 2)
    if reverb <= 0 or direct <= 0:
        return None
    return float(10.0 * np.log10(direct / reverb))


def analyze_ir(ir: np.ndarray, sr: int) -> AcousticResult:
    ir = trim_to_peak(ir)
    decay = schroeder_decay_db(ir)
    return AcousticResult(
        rt60_t20=_rt_from_decay(decay, sr, -5.0, -25.0),
        rt60_t30=_rt_from_decay(decay, sr, -5.0, -35.0),
        drr_db=drr_db(ir, sr),
        dynamic_range_db=float(-decay[: max(len(decay) - 1, 1)].min()),
    )


def octave_band_rt60(ir: np.ndarray, sr: int) -> Dict[int, Optional[float]]:
    """T20-based RT60 per octave band (bands near Nyquist are skipped)."""
    out: Dict[int, Optional[float]] = {}
    for fc in OCTAVE_BANDS_HZ:
        lo, hi = fc / np.sqrt(2), fc * np.sqrt(2)
        if hi >= sr / 2:
            continue
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
        band = signal.sosfiltfilt(sos, ir)
        out[fc] = analyze_ir(band, sr).rt60_t20
    return out


def analyze_file(path: str) -> AcousticResult:
    ir, sr = load_mono(path)
    return analyze_ir(ir, sr)


def synthetic_ir(rt60: float, sr: int = 16000, seconds: Optional[float] = None, seed: int = 0) -> np.ndarray:
    """Exponentially decaying noise with a known RT60 (used for tests/demos)."""
    seconds = seconds or max(rt60 * 1.5, 0.5)
    t = np.arange(int(sr * seconds)) / sr
    rng = np.random.default_rng(seed)
    return rng.standard_normal(len(t)) * 10.0 ** (-3.0 * t / rt60)
