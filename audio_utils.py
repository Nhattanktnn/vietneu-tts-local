from __future__ import annotations

import numpy as np


def _wsola_time_stretch(audio: np.ndarray, rate: float, sr: int = 48000) -> np.ndarray:
    """Fast, zero-JIT pure-NumPy WSOLA pitch-preserving time-stretch for speech.

    Avoids librosa/numba cold-start stalls (~45s on low-end CPUs) and produces
    crisp, phase-coherent speech without vocoder reverb.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = len(x)
    win = int(sr * 0.032)  # 32 ms window (~1536 samples at 48kHz)
    if win % 2 == 1:
        win += 1
    hop_syn = win // 2  # 50% overlap (16 ms)
    hop_ana = max(1, int(round(hop_syn * rate)))
    search = max(1, int(sr * 0.008))  # +-8 ms similarity search window

    if n < win + search * 2:
        return x

    out_len = max(win, int(round(n / rate)) + win)
    y = np.zeros(out_len, dtype=np.float32)
    w_sum = np.zeros(out_len, dtype=np.float32)
    window = np.hanning(win).astype(np.float32)

    # First frame
    y[:win] += x[:win] * window
    w_sum[:win] += window

    ana_pos = hop_ana
    syn_pos = hop_syn
    prev_end = hop_syn  # natural continuation in input of previous placed frame

    # Subsample factor for super-fast vectorized BLAS correlation (6x -> 8 kHz)
    stride = 6
    x_sub = np.ascontiguousarray(x[::stride], dtype=np.float32)
    win_sub = len(x[:win:stride])
    # O(1) sliding window energy via prefix sum instead of recomputing einsum every frame
    csum = np.empty(len(x_sub) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(x_sub.astype(np.float64) ** 2, out=csum[1:])

    while ana_pos + win <= n and syn_pos + win <= out_len:
        if prev_end + win <= n:
            ref = x[prev_end : prev_end + win : stride]
            lo_s = max(0, (ana_pos - search) // stride)
            hi_s = min(len(x_sub) - win_sub, (ana_pos + search) // stride)
            if hi_s > lo_s and len(ref) == win_sub:
                seg = x_sub[lo_s : hi_s + win_sub]
                mats = np.lib.stride_tricks.sliding_window_view(seg, win_sub)
                dots = mats @ ref
                n_cand = mats.shape[0]
                energies = csum[lo_s + win_sub : lo_s + win_sub + n_cand] - csum[lo_s : lo_s + n_cand]
                norms = np.sqrt(np.maximum(energies, 0.0) + 1e-8)
                best_idx = int(np.argmax(dots / norms))
                best_pos = min((lo_s + best_idx) * stride, n - win)
            else:
                best_pos = ana_pos
        else:
            best_pos = ana_pos

        y[syn_pos : syn_pos + win] += x[best_pos : best_pos + win] * window
        w_sum[syn_pos : syn_pos + win] += window

        prev_end = best_pos + hop_syn
        ana_pos += hop_ana
        syn_pos += hop_syn

    valid_len = min(syn_pos + hop_syn, out_len)
    y = y[:valid_len]
    w_sum = w_sum[:valid_len]
    mask = w_sum > 1e-4
    y[mask] /= w_sum[mask]
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def apply_speed(audio: np.ndarray, speed: float = 1.0, sr: int = 48000) -> np.ndarray:
    """Pitch-preserving time-stretch using instant pure-NumPy WSOLA."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) < 2048 or abs(float(speed) - 1.0) < 0.01:
        return arr
    rate = float(np.clip(speed, 0.5, 2.0))
    return _wsola_time_stretch(arr, rate=rate, sr=sr)


def apply_speed_and_pitch(
    audio: np.ndarray,
    *,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    sr: int = 48000,
) -> np.ndarray:
    """Apply speed and/or pitch shift (in semitones) in a single WSOLA + soxr pass."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    spd = float(np.clip(speed, 0.5, 2.0))
    semi = float(np.clip(pitch_semitones, -4.0, 4.0))
    if len(arr) < 2048 or (abs(spd - 1.0) < 0.01 and abs(semi) < 0.05):
        return arr

    if abs(semi) < 0.05:
        return _wsola_time_stretch(arr, rate=spd, sr=sr)

    import soxr

    pitch_factor = float(2.0 ** (semi / 12.0))
    # Combine speed and pitch compensation into one WSOLA pass, then resample for pitch
    combined_rate = float(np.clip(spd / pitch_factor, 0.4, 2.5))
    stretched = _wsola_time_stretch(arr, rate=combined_rate, sr=sr) if abs(combined_rate - 1.0) >= 0.01 else arr
    shifted = soxr.resample(stretched, int(round(sr * pitch_factor)), sr, quality="HQ")
    return np.clip(np.asarray(shifted, dtype=np.float32).reshape(-1), -1.0, 1.0)


def normalize_loudness(
    audio: np.ndarray,
    *,
    target_rms_db: float = -18.0,
    peak_limit: float = 0.94,
) -> np.ndarray:
    """Balance perceived volume consistently across sentences and voices."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-6:
        return arr

    active = arr[np.abs(arr) > (peak * 0.05)]
    if len(active) < 64:
        active = arr
    rms = float(np.sqrt(np.mean(active * active)))
    if rms < 1e-6:
        return arr

    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = target_rms / rms
    gain = min(gain, 6.0)
    if peak * gain > peak_limit:
        gain = peak_limit / peak

    out = arr * np.float32(gain)
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def apply_edge_fade(audio: np.ndarray, sr: int, fade_ms: float = 5.0) -> np.ndarray:
    """Apply subtle fade-in/out at boundaries to eliminate clicks."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = min(int(sr * fade_ms / 1000.0), len(arr) // 2)
    if n <= 1:
        return arr
    out = arr.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out
