"""Pure-NumPy audio DSP, clip rescue VAD, and anti-clipping mastering.

Addresses three concrete causes of clipped or jarring TTS/AAC audio in code:
  1. Hard peak clipping: replaced with smooth tanh soft-knee true-peak
     limiting capped at -3.5 dBTP (linear ~0.6683) after target RMS loudness
     normalization.
  2. Abrupt word or sentence truncation: adds raised-cosine edge fades and a
     gentle natural decay tail (60-120 ms) so final consonants and vowels
     never snap shut abruptly.
  3. Noisy or long personal recordings (voicemails, family videos): energy
     VAD slices clean 2.0-12.0 s training utterances and logs quality metrics
     (clipping fraction, SNR estimate, DC offset) transparently.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import pathlib
import shutil
import subprocess
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SAMPLE_RATE_HZ = 24000
DEFAULT_TARGET_RMS_DBFS = -19.0
DEFAULT_PEAK_CEILING_DBTP = -3.5


def sha256_file(path: pathlib.Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file.

    Args:
        path: Path to the file to hash.

    Returns:
        64-character hexadecimal SHA-256 digest string.

    Raises:
        OSError: If the file cannot be opened or read.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_ffmpeg() -> Optional[str]:
    """Locate an ffmpeg binary on PATH or standard Unix install locations.

    Returns:
        Path string to an existing ffmpeg executable, or None if unavailable.
    """
    for cand in (
        shutil.which("ffmpeg"),
        str(pathlib.Path.home() / ".local" / "bin" / "ffmpeg"),
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if cand and pathlib.Path(cand).is_file():
            return cand
    return None


def read_pcm16_wav(path: pathlib.Path) -> Tuple[np.ndarray, int]:
    """Read a mono or stereo 16-bit PCM WAV file into float32 mono [-1, 1].

    Args:
        path: Path to an existing PCM16 WAV file.

    Returns:
        Tuple of (mono_float32_waveform, sample_rate_hz).

    Raises:
        ValueError: If the WAV sample width is not 2 bytes (16-bit PCM).
        wave.Error: If the file is not a valid RIFF WAV container.
    """
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(
            f"Unsupported WAV sample width {sw} bytes in {path}; "
            "expected 16-bit PCM."
        )
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, int(sr)


def write_pcm16_wav(
    path: pathlib.Path,
    wav: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
) -> None:
    """Write a float32 mono waveform to a 16-bit PCM WAV file.

    Non-finite samples are replaced with 0.0 and amplitudes are clipped to
    [-1.0, 1.0] before 16-bit quantization. Parent directories are created.

    Args:
        path: Destination WAV file path.
        wav: 1D audio array in floating-point range [-1.0, 1.0].
        sr: Output sample rate in Hz.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def linear_resample(
    wav: np.ndarray,
    src_sr: int,
    dst_sr: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Resample a mono waveform using a pure-NumPy FFT frequency-domain method.

    Args:
        wav: Input mono waveform array.
        src_sr: Source sample rate in Hz.
        dst_sr: Target sample rate in Hz.

    Returns:
        Resampled float32 mono waveform array.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or x.size == 0:
        return x.copy()
    n_out = max(1, int(round(x.size * float(dst_sr) / float(src_sr))))
    spec = np.fft.rfft(x.astype(np.float64))
    out_spec = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    n_copy = min(spec.size, out_spec.size)
    out_spec[:n_copy] = spec[:n_copy]
    y = np.fft.irfft(out_spec, n=n_out) * (float(n_out) / float(x.size))
    return y.astype(np.float32)


def load_any_audio_24k(
    path: pathlib.Path,
    target_sr: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Load a WAV natively or decode any media file via ffmpeg to mono float32.

    Args:
        path: Path to a WAV, MP3, M4A, FLAC, OGG, WEBM, MP4, or MOV file.
        target_sr: Output sample rate in Hz (default 24000).

    Returns:
        Mono float32 waveform normalized to [-1.0, 1.0].

    Raises:
        RuntimeError: If non-PCM16 decoding is required and ffmpeg is missing.
        subprocess.CalledProcessError: If ffmpeg fails to decode the file.
    """
    if path.suffix.lower() == ".wav":
        try:
            wav, sr = read_pcm16_wav(path)
            return linear_resample(wav, sr, target_sr)
        except Exception:
            pass
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError(
            f"ffmpeg is required to decode non-PCM16 audio file: {path}"
        )
    cmd = [
        ff,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True)
    return (
        np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    )


def analyze_audio_quality(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
) -> Dict[str, Any]:
    """Measure clipping fraction, peak dBFS, RMS dBFS, DC offset, and SNR.

    Args:
        wav: Mono waveform array.
        sr: Sample rate in Hz.

    Returns:
        Dictionary containing duration_s, peak_linear, peak_dbfs, rms_dbfs,
        clipped_samples, clipped_fraction, dc_offset, and estimated_snr_db.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return {
            "duration_s": 0.0,
            "peak_linear": 0.0,
            "peak_dbfs": -120.0,
            "rms_dbfs": -120.0,
            "clipped_samples": 0,
            "clipped_fraction": 0.0,
            "dc_offset": 0.0,
            "estimated_snr_db": 0.0,
        }
    dc = float(np.mean(x))
    xc = x - dc
    peak = float(np.max(np.abs(xc)))
    rms = float(np.sqrt(np.mean(xc * xc) + 1e-12))
    clipped = int(np.sum(np.abs(x) >= 0.995))
    frame = max(1, int(0.02 * sr))
    n_frames = xc.size // frame
    if n_frames >= 4:
        blocks = xc[: n_frames * frame].reshape(n_frames, frame)
        e = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        noise_floor = float(np.percentile(e, 15))
        speech_lvl = float(np.percentile(e, 90))
        snr_db = float(
            20.0 * math.log10((speech_lvl + 1e-7) / (noise_floor + 1e-7))
        )
    else:
        snr_db = 0.0
    return {
        "duration_s": round(float(x.size) / float(sr), 3),
        "peak_linear": round(peak, 5),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-6)), 2),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-6)), 2),
        "clipped_samples": clipped,
        "clipped_fraction": round(float(clipped) / float(x.size), 6),
        "dc_offset": round(dc, 6),
        "estimated_snr_db": round(snr_db, 2),
    }


@lru_cache(maxsize=16)
def _cached_hp_block_kernel(
    alpha: float,
    block: int,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Cache immutable FFT response and carry decay powers for 1-pole HPF (T1)."""
    fft_n = 1 << (2 * block - 1).bit_length()
    pows = alpha ** np.arange(block, dtype=np.float64)
    h_spec = np.fft.rfft(pows, n=fft_n)
    a_pows = alpha * pows
    h_spec.setflags(write=False)
    a_pows.setflags(write=False)
    return fft_n, h_spec, a_pows


def _highpass_1pole_block_fft(
    x: np.ndarray,
    alpha: float,
    block: int = 4096,
) -> np.ndarray:
    """Apply exact 1-pole high-pass IIR y[n] = alpha*(y[n-1] + x[n] - x[n-1]).

    Uses cached block-FFT zero-state convolution plus scalar cross-block state
    carry in float64 so throughput stays vectorized with zero extra deps.
    """
    n = x.size
    if n <= 1:
        return x.copy()
    x64 = x.astype(np.float64, copy=False)
    u = np.empty(n, dtype=np.float64)
    u[0] = x64[0]
    u[1:] = alpha * (x64[1:] - x64[:-1])
    b = min(block, n)
    fft_n, h_spec, a_pows = _cached_hp_block_kernel(alpha, b)
    y = np.empty(n, dtype=np.float64)
    carry = 0.0
    for start in range(0, n, b):
        end = min(start + b, n)
        seg = u[start:end]
        m = seg.size
        z = np.fft.irfft(np.fft.rfft(seg, n=fft_n) * h_spec, n=fft_n)[:m]
        if carry != 0.0:
            z += carry * a_pows[:m]
        y[start:end] = z
        carry = float(z[-1])
    return y.astype(np.float32)


def unclipped_master(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    peak_ceiling_dbtp: float = DEFAULT_PEAK_CEILING_DBTP,
    fade_in_ms: float = 12.0,
    fade_out_ms: float = 35.0,
    tail_pad_ms: float = 90.0,
    lead_pad_ms: float = 25.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Master a mono waveform to eliminate hard clipping and abrupt endings.

    Pipeline steps:
      1. Remove DC offset and apply a 40 Hz first-order high-pass filter.
      2. Trim excessive outer silence while preserving breath lead-in and tail.
      3. Normalize active speech frames to target_rms_dbfs (-19 dBFS).
      4. Apply a smooth tanh soft-knee peak limiter strictly below
         peak_ceiling_dbtp (-3.5 dBTP).
      5. Apply raised-cosine edge fades and silence lead/tail padding.

    Args:
        wav: Input mono waveform.
        sr: Sample rate in Hz.
        target_rms_dbfs: Active speech RMS loudness target in dBFS.
        peak_ceiling_dbtp: Strict upper peak ceiling in dBTP.
        fade_in_ms: Leading raised-cosine fade duration in milliseconds.
        fade_out_ms: Trailing raised-cosine fade duration in milliseconds.
        tail_pad_ms: Trailing zero-padding decay tail in milliseconds.
        lead_pad_ms: Leading zero-padding breath buffer in milliseconds.

    Returns:
        Tuple of (mastered_float32_waveform, quality_metrics_dict) where
        quality_metrics_dict includes ceiling_dbtp and hard_clip_free.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x, analyze_audio_quality(x, sr)

    # 1. Remove DC offset and apply 40 Hz 1-pole high-pass rumble filter.
    x = x - float(np.mean(x))
    rc = 1.0 / (2.0 * math.pi * 40.0)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    x = _highpass_1pole_block_fft(x, alpha)

    # 2. Trim only excessive outer dead air while preserving natural breath.
    frame = max(1, int(0.015 * sr))
    n_frames = x.size // frame
    if n_frames >= 6:
        blocks = x[: n_frames * frame].reshape(n_frames, frame)
        rms_f = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        peak_f = float(np.max(rms_f))
        thresh = max(1e-4, peak_f * 0.025)
        active = np.where(rms_f >= thresh)[0]
        if active.size > 0:
            pad_lead = int(0.08 * sr)
            pad_tail = int(0.14 * sr)
            start = max(0, int(active[0]) * frame - pad_lead)
            end = min(x.size, (int(active[-1]) + 1) * frame + pad_tail)
            x = x[start:end]

    # 3. Active-frame RMS normalization so silence pauses stay natural.
    if x.size > frame * 2:
        blocks = x[: (x.size // frame) * frame].reshape(-1, frame)
        e = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        active_e = e[e >= float(np.max(e)) * 0.12]
        if active_e.size:
            active_rms = float(np.sqrt(np.mean(active_e * active_e)))
        else:
            active_rms = float(np.sqrt(np.mean(x * x)))
    else:
        active_rms = float(np.sqrt(np.mean(x * x)))
    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    if active_rms > 1e-6:
        gain = min(12.0, target_rms / active_rms)
        x = x * gain

    # 4. Smooth soft-knee tanh limiter strictly below ceiling (-3.5 dBTP).
    ceiling = 10.0 ** (peak_ceiling_dbtp / 20.0)
    knee = ceiling * 0.72
    abs_x = np.abs(x)
    over = abs_x > knee
    if np.any(over):
        headroom = max(1e-5, ceiling - knee)
        excess = (abs_x[over] - knee) / headroom
        limited = knee + headroom * np.tanh(excess)
        x = x.copy()
        x[over] = np.sign(x[over]) * limited
    # Hard safety guard strictly below ceiling.
    x = np.clip(x, -ceiling * 0.999, ceiling * 0.999).astype(np.float32)

    # 5. Raised-cosine edge fades and breath/decay padding.
    n_in = min(x.size // 4, int(round(sr * fade_in_ms / 1000.0)))
    n_out = min(x.size // 3, int(round(sr * fade_out_ms / 1000.0)))
    if n_in > 1:
        ramp_in = 0.5 * (
            1.0 - np.cos(np.linspace(0.0, math.pi, n_in, dtype=np.float32))
        )
        x[:n_in] *= ramp_in
    if n_out > 1:
        ramp_out = 0.5 * (
            1.0 + np.cos(np.linspace(0.0, math.pi, n_out, dtype=np.float32))
        )
        x[-n_out:] *= ramp_out

    n_lead = max(0, int(round(sr * lead_pad_ms / 1000.0)))
    n_tail = max(0, int(round(sr * tail_pad_ms / 1000.0)))
    lead = np.zeros(n_lead, dtype=np.float32)
    tail = np.zeros(n_tail, dtype=np.float32)
    out = np.concatenate([lead, x, tail]).astype(np.float32)
    metrics = analyze_audio_quality(out, sr)
    metrics["ceiling_dbtp"] = peak_ceiling_dbtp
    metrics["hard_clip_free"] = bool(
        metrics["clipped_samples"] == 0
        and metrics["peak_linear"] <= ceiling + 1e-4
    )
    return out, metrics


def slice_long_recording_vad(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
    min_dur_s: float = 2.0,
    max_dur_s: float = 11.5,
    min_silence_s: float = 0.35,
    pad_s: float = 0.15,
) -> List[Tuple[int, int, np.ndarray]]:
    """Split a long recording into clean speech segments using energy VAD.

    Args:
        wav: Mono waveform array from a long recording.
        sr: Sample rate in Hz.
        min_dur_s: Minimum kept segment duration in seconds.
        max_dur_s: Maximum segment duration before splitting at quiet minima.
        min_silence_s: Minimum silence run in seconds to end a voiced phrase.
        pad_s: Context padding added to each side of a detected segment.

    Returns:
        List of (start_sample, end_sample, clip_waveform) tuples.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return []
    frame = max(1, int(0.02 * sr))
    n_frames = x.size // frame
    if n_frames == 0:
        return []
    blocks = x[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    noise_est = float(np.percentile(rms, 20))
    speech_est = float(np.percentile(rms, 90))
    thresh = max(noise_est * 2.5, speech_est * 0.14, 0.004)
    voiced = rms >= thresh

    # Merge short silences inside phrases.
    min_sil_frames = max(1, int(round(min_silence_s / 0.02)))
    segments: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    sil_run = 0
    for i, v in enumerate(voiced):
        if v:
            if not in_seg:
                seg_start = i
                in_seg = True
            sil_run = 0
        elif in_seg:
            sil_run += 1
            if sil_run >= min_sil_frames:
                seg_end = i - sil_run + 1
                segments.append((seg_start, seg_end))
                in_seg = False
                sil_run = 0
    if in_seg:
        segments.append((seg_start, n_frames))

    # Split overly long segments at local energy minima and filter duration.
    pad_samples = int(round(pad_s * sr))
    min_samples = int(round(min_dur_s * sr))
    max_samples = int(round(max_dur_s * sr))
    clips: List[Tuple[int, int, np.ndarray]] = []
    for fs, fe in segments:
        s0 = max(0, fs * frame - pad_samples)
        e0 = min(x.size, fe * frame + pad_samples)
        cur = s0
        while e0 - cur > max_samples:
            # Find quietest cut point in [cur + 0.55*max, cur + max].
            search_lo = (cur + int(0.55 * max_samples)) // frame
            search_hi = min(n_frames - 1, (cur + max_samples) // frame)
            if search_hi > search_lo:
                rel_min = int(np.argmin(rms[search_lo:search_hi + 1]))
                cut_f = search_lo + rel_min
                cut = min(e0, max(cur + min_samples, cut_f * frame))
            else:
                cut = cur + max_samples
            if cut - cur >= min_samples:
                clips.append((cur, cut, x[cur:cut].copy()))
            cur = cut
        if e0 - cur >= min_samples:
            clips.append((cur, e0, x[cur:e0].copy()))
    return clips


def encode_mp3_if_available(
    wav_path: pathlib.Path,
    mp3_path: pathlib.Path,
    bitrate: str = "192k",
) -> bool:
    """Optionally transcode a WAV file to MP3 via ffmpeg when installed.

    Args:
        wav_path: Path to the source WAV file.
        mp3_path: Destination MP3 path.
        bitrate: Target MP3 bitrate string (e.g. '192k').

    Returns:
        True if ffmpeg succeeded and mp3_path exists, False otherwise.
    """
    ff = find_ffmpeg()
    if not ff:
        return False
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(mp3_path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and mp3_path.is_file()
