"""Shared feature code. The SAME file runs in training, in the app and on the Jetson.

Plain-language glossary
- Window: a 1-second slice of sensor readings. We slide it forward 0.2 s at a time (the stride),
  so neighbouring windows overlap and a fault is seen several times.
- RMS: root-mean-square, the "average strength" of a vibration.
- Kurtosis: how spiky the signal is (impacts from a damaged bearing raise it).
- Crest factor: highest peak divided by RMS (another spikiness measure).
- FFT: turns a window into "how much vibration at each frequency". Only honest when the
  sampling rate is high enough (>= 100 Hz here), otherwise it is skipped.
"""
from __future__ import annotations
import numpy as np

WINDOW_S = 1.0
STRIDE_S = 0.2
FFT_MIN_FS = 100.0          # below this sampling rate FFT features are skipped
N_BANDS = 5                 # FFT band-energy ratios, edges are fractions of Nyquist
BAND_EDGES = [0.0, 0.02, 0.06, 0.15, 0.35, 1.0]

VIB_PREFIXES = ("vib_", "shock")          # channels summarised with the full vibration statistics
OPERATING = ("amps", "rpm", "temperature", "mic", "hall", "tach")


def is_vibration(role: str) -> bool:
    return role.startswith(VIB_PREFIXES)


MIN_WINDOW_SAMPLES = 32     # fewer samples make kurtosis, crest factor and std meaningless


def window_plan(n_samples: int, fs: float | None) -> tuple[int, int]:
    """Window and stride in samples. Known rate: 1 s / 0.2 s, but never fewer than MIN_WINDOW_SAMPLES
    (slow data gets a longer window). Unknown rate: sample-count windows."""
    if fs:
        win = int(round(WINDOW_S * fs))
        stride = max(1, int(round(STRIDE_S * fs)))
        if win < MIN_WINDOW_SAMPLES:
            win = MIN_WINDOW_SAMPLES
            stride = max(1, win // 5)
        return win, stride
    for cand in (5000, 500, 50):
        if cand <= n_samples / 2:
            return cand, max(1, cand // 5)
    win = max(4, n_samples // 2)
    return win, max(1, win // 5)


def frame(x: np.ndarray, win: int, stride: int) -> np.ndarray:
    """(n_samples,) -> (n_windows, win) view; empty array if the signal is shorter than a window."""
    if len(x) < win:
        return np.empty((0, win))
    n = 1 + (len(x) - win) // stride
    idx = np.arange(win)[None, :] + stride * np.arange(n)[:, None]
    return x[idx]


def _stats(w: np.ndarray, prefix: str, out: dict, full: bool = True):
    mean = w.mean(1)
    std = w.std(1)
    rms = np.sqrt((w ** 2).mean(1))
    out[f"{prefix}_mean"], out[f"{prefix}_std"], out[f"{prefix}_rms"] = mean, std, rms
    out[f"{prefix}_max"] = np.abs(w).max(1)
    if full:
        c = w - mean[:, None]
        m2 = (c ** 2).mean(1)
        m4 = (c ** 4).mean(1)
        out[f"{prefix}_kurt"] = np.where(m2 > 1e-18, m4 / np.maximum(m2, 1e-18) ** 2, 0.0)
        out[f"{prefix}_crest"] = np.where(rms > 1e-12, out[f"{prefix}_max"] / np.maximum(rms, 1e-12), 0.0)


def all_window_features(channels: dict[str, np.ndarray], fs: float | None,
                        win: int, stride: int) -> tuple[dict[str, np.ndarray], bool]:
    """Compute every candidate feature for every window. Returns ({name: (n_windows,)}, fft_used)."""
    out: dict[str, np.ndarray] = {}
    framed = {r: frame(np.asarray(v, float), win, stride) for r, v in channels.items()}
    vib_roles = [r for r in framed if r.startswith("vib_")]
    for r, w in framed.items():
        if w.shape[0] == 0:
            continue
        if is_vibration(r):
            _stats(w, r, out, full=True)
        elif r == "temperature":
            _stats(w, r, out, full=False)
        elif r == "amps":
            _stats(w, r, out, full=False)
        else:
            out[f"{r}_mean"], out[f"{r}_std"] = w.mean(1), w.std(1)
    fft_used = False
    if len(vib_roles) >= 2 and framed[vib_roles[0]].shape[0] > 0:
        mag = np.sqrt(sum(framed[r] ** 2 for r in vib_roles))
        _stats(mag, "mag", out, full=False)
        out.pop("mag_max", None)
    elif len(vib_roles) == 1 and framed[vib_roles[0]].shape[0] > 0:
        mag = framed[vib_roles[0]]
    else:
        mag = None
    if mag is not None and fs and fs >= FFT_MIN_FS and mag.shape[1] >= 16:
        x = mag - mag.mean(1, keepdims=True)
        spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
        spec[:, 0] = 0
        freqs = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
        out["fft_dom_hz"] = freqs[spec.argmax(1)]
        tot = spec.sum(1) + 1e-18
        nyq = fs / 2
        for i in range(N_BANDS):
            lo, hi = BAND_EDGES[i] * nyq, BAND_EDGES[i + 1] * nyq
            sel = (freqs >= lo) & (freqs < hi if i < N_BANDS - 1 else freqs <= hi)
            out[f"fft_band{i + 1}"] = spec[:, sel].sum(1) / tot
        fft_used = True
    return out, fft_used


def choose_feature_names(available: dict[str, np.ndarray]) -> list[str]:
    """Order matters: it is part of the model. Sorted by a stable rule, then saved in feature_config.json."""
    return sorted(available.keys())


def extract(channels: dict[str, np.ndarray], fs: float | None, win: int, stride: int,
            feature_names: list[str]) -> np.ndarray:
    """Matrix (n_windows, len(feature_names)) in the exact saved order. Missing feature -> error."""
    feats, _ = all_window_features(channels, fs, win, stride)
    missing = [n for n in feature_names if n not in feats]
    if missing:
        raise ValueError(f"Features missing from this recording: {missing[:5]}")
    if not feature_names:
        return np.empty((0, 0))
    return np.column_stack([feats[n] for n in feature_names])


def operating_extras(channels: dict[str, np.ndarray], win: int, stride: int) -> dict[str, np.ndarray]:
    """Values the hard safety limits (Layer 1) read. Not model inputs unless also listed as features."""
    ex = {}
    for role, name in (("amps", "amps_max"), ("temperature", "temperature_max")):
        if role in channels:
            w = frame(np.asarray(channels[role], float), win, stride)
            if w.shape[0]:
                ex[name] = w.max(1)
    for role, name in (("rpm", "rpm_mean"), ("amps", "amps_mean")):
        if role in channels:
            w = frame(np.asarray(channels[role], float), win, stride)
            if w.shape[0]:
                ex[name] = w.mean(1)
    return ex


# ---- MaFaulDa cached feature layout ---------------------------------------------------------
# data/mafaulda_features.csv stores 47 unnamed columns f0..f46. Layout recovered from the data:
#   f0-f35  six accelerometer channels (underhang x,y,z then overhang x,y,z) x
#           [mean, std, rms, max, kurtosis, crest]   (checked: crest = max / rms)
#   f36-f38 magnitude of the underhang x/y/z channels: mean, std, rms (checked against f2, f8, f14)
#   f39     dominant FFT frequency in Hz
#   f40-f46 seven further spectral/auxiliary values whose exact definition cannot be recovered
#           without the raw files, so they are named aux_0..aux_6.
MAFAULDA_CHANNELS = ["under_x", "under_y", "under_z", "over_x", "over_y", "over_z"]
MAFAULDA_FEATURE_NAMES = (
    [f"{c}_{s}" for c in MAFAULDA_CHANNELS for s in ("mean", "std", "rms", "max", "kurt", "crest")]
    + ["under_mag_mean", "under_mag_std", "under_mag_rms", "fft_dom_hz"]
    + [f"aux_{i}" for i in range(7)]
)
assert len(MAFAULDA_FEATURE_NAMES) == 47
