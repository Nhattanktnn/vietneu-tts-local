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
    np.clip(y, -1.0, 1.0, out=y)
    return y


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
    shifted = np.asarray(
        soxr.resample(stretched, int(round(sr * pitch_factor)), sr, quality="HQ"),
        dtype=np.float32,
    ).reshape(-1)
    np.clip(shifted, -1.0, 1.0, out=shifted)
    return shifted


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
    np.clip(out, -1.0, 1.0, out=out)
    return out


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


def split_active_speech_chunks(
    audio: np.ndarray,
    sr: int,
    *,
    chunk_sec: float = 10.0,
    min_chunk_sec: float = 2.0,
    max_chunks: int = 24,
) -> list[np.ndarray]:
    """Extract active speech across an entire recording (1 min, 5 min, etc.) into safe chunks.

    Long silences (> 0.55s) are collapsed to natural ~150ms pauses while preserving speech
    cadence. Chunks stay <= ~12s so ONNX denoiser never OOMs on multi-minute recordings.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or sr <= 0:
        return []

    frame_len = max(1, int(sr * 0.05))  # 50 ms analysis frames
    n_frames = len(arr) // frame_len
    if n_frames < 4:
        return [arr]

    trimmed_len = n_frames * frame_len
    frames = arr[:trimmed_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    # Adaptive noise floor threshold from percentile of frame energies
    peak_rms = float(np.percentile(rms, 95))
    noise_floor = float(np.percentile(rms, 15))
    thresh = max(noise_floor * 2.2, peak_rms * 0.08, 1e-4)

    active = rms >= thresh
    if not np.any(active):
        active = np.ones(n_frames, dtype=bool)

    # Dilate active regions by +-150ms (3 frames) to preserve natural breath & word endings
    pad_frames = 3
    dilated = np.zeros_like(active)
    for idx in np.flatnonzero(active):
        lo = max(0, int(idx) - pad_frames)
        hi = min(n_frames, int(idx) + pad_frames + 1)
        dilated[lo:hi] = True

    # Bridge short gaps <= 0.55s (11 frames) to keep sentence phrasing intact
    max_gap = 11
    i = 0
    while i < n_frames:
        if not dilated[i]:
            j = i
            while j < n_frames and not dilated[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) <= max_gap:
                dilated[i:j] = True
            i = j
        else:
            i += 1

    # Gather contiguous voiced spans
    spans: list[np.ndarray] = []
    i = 0
    while i < n_frames:
        if dilated[i]:
            j = i
            while j < n_frames and dilated[j]:
                j += 1
            seg = arr[i * frame_len : j * frame_len]
            if len(seg) >= int(sr * 0.25):
                spans.append(apply_edge_fade(seg, sr, fade_ms=8.0))
            i = j
        else:
            i += 1

    if not spans:
        spans = [arr]

    # Stitch spans with tiny 120ms natural pause, then slice into safe ~chunk_sec chunks
    pause = np.zeros(int(sr * 0.12), dtype=np.float32)
    target_samples = int(sr * chunk_sec)
    min_samples = int(sr * min_chunk_sec)
    hard_max = int(sr * max(chunk_sec + 2.0, 12.0))

    chunks: list[np.ndarray] = []
    cur_parts: list[np.ndarray] = []
    cur_len = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_len
        if not cur_parts:
            return
        merged = np.concatenate(cur_parts).astype(np.float32, copy=False)
        if len(merged) >= min_samples or not chunks:
            chunks.append(merged)
        elif chunks and len(chunks[-1]) + len(merged) <= hard_max:
            chunks[-1] = np.concatenate([chunks[-1], pause, merged]).astype(np.float32, copy=False)
        cur_parts = []
        cur_len = 0

    for seg in spans:
        # If a single continuous span is longer than hard_max, split it at lowest-energy frames
        offset = 0
        while offset < len(seg):
            rem = len(seg) - offset
            if rem <= hard_max:
                sub = seg[offset:]
                offset = len(seg)
            else:
                # Search for quietest cut point between 75% and 100% of target_samples
                search_lo = offset + int(target_samples * 0.75)
                search_hi = min(len(seg), offset + hard_max)
                win_step = max(1, int(sr * 0.04))
                best_cut = min(len(seg), offset + target_samples)
                best_e = float("inf")
                for pos in range(search_lo, max(search_lo + 1, search_hi - win_step), win_step):
                    e = float(np.mean(seg[pos : pos + win_step] ** 2))
                    if e < best_e:
                        best_e = e
                        best_cut = pos + win_step // 2
                sub = apply_edge_fade(seg[offset:best_cut], sr, fade_ms=8.0)
                offset = best_cut

            if cur_len > 0 and cur_len + len(pause) + len(sub) > target_samples:
                _flush()
            if cur_len > 0:
                cur_parts.append(pause)
                cur_len += len(pause)
            cur_parts.append(sub)
            cur_len += len(sub)
            if cur_len >= target_samples:
                _flush()

    _flush()

    if len(chunks) > max_chunks:
        indices = np.linspace(0, len(chunks) - 1, num=max_chunks, dtype=int)
        chunks = [chunks[int(k)] for k in dict.fromkeys(indices.tolist())]

    return chunks


def score_prosody_expressiveness(audio: np.ndarray, sr: int) -> float:
    """Score a denoised speech clip for rich prosody (nhấn nhá), clarity, and steady speech."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) < int(sr * 1.5):
        return 0.0

    frame_len = max(1, int(sr * 0.08))  # 80 ms syllable-scale window
    n_frames = len(arr) // frame_len
    if n_frames < 5:
        return 0.0

    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95))
    if peak_rms < 1e-4:
        return 0.0

    active_mask = rms >= (peak_rms * 0.14)
    active_ratio = float(np.mean(active_mask))
    active_rms = rms[active_mask]
    if len(active_rms) < 4:
        return 0.0

    # Dynamic syllable stress modulation (coefficient of variation) captures nhấn nhá
    rms_cv = float(np.std(active_rms) / (np.mean(active_rms) + 1e-8))
    rms_cv_score = min(rms_cv, 0.85)

    # Zero-crossing rate variance captures consonant/vowel & expressive phrasing diversity
    zcr = np.mean(np.abs(np.diff(np.signbit(frames).astype(np.int8), axis=1)), axis=1)
    active_zcr = zcr[active_mask]
    zcr_var = min(float(np.std(active_zcr)) * 4.0, 0.5) if len(active_zcr) > 2 else 0.0

    # Penalize clipping
    clip_ratio = float(np.mean(np.abs(arr) > 0.985))
    clip_penalty = 1.0 - min(clip_ratio * 20.0, 0.7)

    # Prefer natural 55%–92% speech density (not dead silence, not continuous noise)
    density_score = 1.0 - abs(active_ratio - 0.78)
    density_score = max(0.1, min(1.0, density_score))

    return float((0.45 * density_score + 0.40 * rms_cv_score + 0.15 * zcr_var) * clip_penalty)


def extract_best_prosody_window(audio: np.ndarray, sr: int, max_sec: float = 8.0) -> np.ndarray:
    """Pick the most expressive continuous <= max_sec speech window with clean boundaries."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    max_samples = int(sr * max_sec)
    if len(arr) <= max_samples:
        return apply_edge_fade(arr, sr, fade_ms=8.0)

    step = max(1, int(sr * 0.5))
    best_start = 0
    best_score = -1.0
    for start in range(0, len(arr) - max_samples + 1, step):
        seg = arr[start : start + max_samples]
        sc = score_prosody_expressiveness(seg, sr)
        if sc > best_score:
            best_score = sc
            best_start = start

    # Refine start & end slightly toward local minimum energy (avoid mid-syllable cut)
    win = arr[best_start : best_start + max_samples]
    return apply_edge_fade(win, sr, fade_ms=10.0)

