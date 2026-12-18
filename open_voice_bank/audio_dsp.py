"""Pure-NumPy audio DSP, clip rescue VAD, and anti-clipping mastering utilities.

Addresses three concrete causes of clipped or jarring TTS/AAC audio in code:
  1. Hard peak clipping: replaced with smooth tanh soft-knee true-peak limiting
     capped at -3.5 dBTP (linear ~0.6683) after target RMS loudness normalization.
  2. Abrupt word or sentence truncation: adds raised-cosine edge fades and a
     gentle natural decay tail (60-120 ms) so final consonants and vowels never
     snap shut abruptly.
  3. Noisy or long personal recordings (voicemails, family videos): energy-based
     VAD slices clean 2.0-12.0 s training utterances and logs quality metrics
     (clipping fraction, SNR estimate, DC offset) transparently.
"""
from __future__ import annotations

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
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_ffmpeg() -> Optional[str]:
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
    """Read mono or stereo PCM16 WAV into float32 mono [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {path}; expected 16-bit PCM.")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, int(sr)


def write_pcm16_wav(path: pathlib.Path, wav: np.ndarray, sr: int = SAMPLE_RATE_HZ) -> None:
    """Write float32 mono waveform to 16-bit PCM WAV."""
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


def linear_resample(wav: np.ndarray, src_sr: int, dst_sr: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """Anti-aliased FFT resample when src_sr != dst_sr (pure NumPy)."""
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


def load_any_audio_24k(path: pathlib.Path, target_sr: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """Load WAV natively or decode MP3/M4A/FLAC/OGG/WEBM via ffmpeg to 24 kHz float32 mono."""
    if path.suffix.lower() == ".wav":
        try:
            wav, sr = read_pcm16_wav(path)
            return linear_resample(wav, sr, target_sr)
        except Exception:
            pass
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError(f"ffmpeg is required to decode non-PCM16 audio file: {path}")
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
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def analyze_audio_quality(wav: np.ndarray, sr: int = SAMPLE_RATE_HZ) -> Dict[str, Any]:
    """Measure clipping fraction, peak dBFS, RMS dBFS, DC offset, and rough SNR."""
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
        snr_db = float(20.0 * math.log10((speech_lvl + 1e-7) / (noise_floor + 1e-7)))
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
    """Eliminate hard clipping and harsh truncated endings while preserving natural timbre.

    Steps:
      1. Remove DC offset and trim excessive outer dead silence while preserving
         a gentle 25 ms breath lead-in and 90 ms unclipped phrase decay tail.
      2. Normalize active speech RMS to target_rms_dbfs (-19 dBFS ~ -18 LUFS).
      3. Apply smooth tanh soft-knee peak limiting strictly below peak_ceiling_dbtp
         (-3.5 dBTP) so zero samples EVER clip or distort on consumer speakers/tablets.
      4. Apply raised-cosine edge fades to prevent DAC clicks at start/end.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x, analyze_audio_quality(x, sr)

    # 1. Remove DC offset and first-order 40 Hz rumble high-pass filter
    x = x - float(np.mean(x))
    rc = 1.0 / (2.0 * math.pi * 40.0)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    hp = np.empty_like(x)
    hp[0] = x[0]
    # Vectorized exact IIR approximation for long arrays via mild diff smoothing if short
    # Exact 1-pole loop in float64 for clean precision
    prev_y = float(x[0])
    prev_x = float(x[0])
    for i in range(1, x.size):
        xi = float(x[i])
        prev_y = alpha * (prev_y + xi - prev_x)
        hp[i] = prev_y
        prev_x = xi
    x = hp

    # 2. Trim only excessive outer dead air (> 180 ms) while preserving natural breath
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

    # 3. Active-frame RMS normalization (ignores silence so pauses stay natural)
    if x.size > frame * 2:
        blocks = x[: (x.size // frame) * frame].reshape(-1, frame)
        e = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        active_e = e[e >= float(np.max(e)) * 0.12]
        active_rms = float(np.sqrt(np.mean(active_e * active_e))) if active_e.size else float(np.sqrt(np.mean(x * x)))
    else:
        active_rms = float(np.sqrt(np.mean(x * x)))
    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    if active_rms > 1e-6:
        gain = min(12.0, target_rms / active_rms)
        x = x * gain

    # 4. Smooth soft-knee tanh limiter strictly below ceiling (-3.5 dBTP)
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
    # Hard safety guard strictly below ceiling
    x = np.clip(x, -ceiling * 0.999, ceiling * 0.999).astype(np.float32)

    # 5. Smooth raised-cosine edge fades + breath/decay padding so endings never snap shut
    n_in = min(x.size // 4, int(round(sr * fade_in_ms / 1000.0)))
    n_out = min(x.size // 3, int(round(sr * fade_out_ms / 1000.0)))
    if n_in > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_in, dtype=np.float32)))
        x[:n_in] *= ramp_in
    if n_out > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_out, dtype=np.float32)))
        x[-n_out:] *= ramp_out

    lead = np.zeros(max(0, int(round(sr * lead_pad_ms / 1000.0))), dtype=np.float32)
    tail = np.zeros(max(0, int(round(sr * tail_pad_ms / 1000.0))), dtype=np.float32)
    out = np.concatenate([lead, x, tail]).astype(np.float32)
    metrics = analyze_audio_quality(out, sr)
    metrics["ceiling_dbtp"] = peak_ceiling_dbtp
    metrics["hard_clip_free"] = bool(metrics["clipped_samples"] == 0 and metrics["peak_linear"] <= ceiling + 1e-4)
    return out, metrics


def slice_long_recording_vad(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
    min_dur_s: float = 2.0,
    max_dur_s: float = 11.5,
    min_silence_s: float = 0.35,
    pad_s: float = 0.15,
) -> List[Tuple[int, int, np.ndarray]]:
    """Split a long recording (home video, voicemail, reading session) into clean training clips.

    Returns list of (start_sample, end_sample, clip_wav).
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

    # Merge short silences inside phrases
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

    # Split overly long segments at local energy minima and filter by [min_dur_s, max_dur_s]
    pad_samples = int(round(pad_s * sr))
    min_samples = int(round(min_dur_s * sr))
    max_samples = int(round(max_dur_s * sr))
    clips: List[Tuple[int, int, np.ndarray]] = []
    for fs, fe in segments:
        s0 = max(0, fs * frame - pad_samples)
        e0 = min(x.size, fe * frame + pad_samples)
        cur = s0
        while e0 - cur > max_samples:
            # Find quietest cut point in [cur + 0.55*max, cur + max]
            search_lo = (cur + int(0.55 * max_samples)) // frame
            search_hi = min(n_frames - 1, (cur + max_samples) // frame)
            if search_hi > search_lo:
                cut_f = search_lo + int(np.argmin(rms[search_lo : search_hi + 1]))
                cut = min(e0, max(cur + min_samples, cut_f * frame))
            else:
                cut = cur + max_samples
            if cut - cur >= min_samples:
                clips.append((cur, cut, x[cur:cut].copy()))
            cur = cut
        if e0 - cur >= min_samples:
            clips.append((cur, e0, x[cur:e0].copy()))
    return clips


def encode_mp3_if_available(wav_path: pathlib.Path, mp3_path: pathlib.Path, bitrate: str = "192k") -> bool:
    """Optionally transcode WAV to MP3 via ffmpeg for lightweight browser/tablet sharing."""
    ff = find_ffmpeg()
    if not ff:
        return False
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-nostdin", "-y", "-v", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", bitrate, str(mp3_path)]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and mp3_path.is_file()
