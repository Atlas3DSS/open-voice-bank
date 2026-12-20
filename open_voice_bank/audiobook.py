"""Audiobook and long-form narration script parser and chapter renderer.

Parses plain-text scripts with optional inline delivery cue tags such as:
  [warm] Chapter One. The harbor was quiet at dawn.
  [whisper] "Did you hear that?" she asked softly.
  [laughing] "Relax, it is only the tide!"
  [clear] Important notice read slowly and cleanly.

Renders each segment with consistent speaker identity, joins segments with
natural paragraph pauses, and masters the complete chapter below -3.5 dBTP
with zero clipping.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .audio_dsp import (
    SAMPLE_RATE_HZ,
    encode_mp3_if_available,
    sha256_file,
    unclipped_master,
    write_pcm16_wav,
)

VALID_EMOTIONS = {
    "neutral",
    "warm",
    "happy",
    "laughing",
    "sad",
    "whisper",
    "clear",
}
TAG_RE = re.compile(r"^\s*\[([a-zA-Z_]+)(?:\s*:\s*([0-9.]+))?\]\s*(.*)$")


def parse_narration_script(
    script_text: str,
    default_emotion: str = "warm",
) -> List[Dict[str, Any]]:
    """Split a multi-paragraph script into ordered synthesis segments.

    Args:
        script_text: Plain-text script optionally containing inline cue tags
            such as [warm], [whisper], [clear], [slow], [natural], or scene
            dividers ('---', '***', '###').
        default_emotion: Initial delivery style when no leading tag is set.

    Returns:
        Ordered list of segment dictionaries containing index, block_index,
        emotion, emotion_strength, cadence, text, and pause_after_ms.
    """
    segments: List[Dict[str, Any]] = []
    cur_emotion = (
        default_emotion if default_emotion in VALID_EMOTIONS else "neutral"
    )
    cur_strength = 0.55
    cur_cadence = "natural"

    raw_blocks = re.split(r"\n\s*\n", str(script_text or "").strip())
    for block_idx, block in enumerate(raw_blocks):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        for line_idx, ln in enumerate(lines):
            if ln in ("---", "***", "###"):
                if segments:
                    segments[-1]["pause_after_ms"] = max(
                        segments[-1]["pause_after_ms"], 950
                    )
                continue
            m = TAG_RE.match(ln)
            text = ln
            if m:
                tag = m.group(1).lower()
                val_s = m.group(2)
                rest = m.group(3).strip()
                if tag in VALID_EMOTIONS:
                    cur_emotion = tag
                    cur_cadence = (
                        "slow_clear" if tag == "clear" else "natural"
                    )
                    if val_s:
                        try:
                            cur_strength = max(
                                0.0, min(1.0, float(val_s))
                            )
                        except ValueError:
                            pass
                    text = rest
                elif tag == "slow":
                    cur_cadence = "slow_clear"
                    text = rest
                elif tag == "natural":
                    cur_cadence = "natural"
                    text = rest
            if not text:
                continue
            # Split long paragraphs into <= 280 char chunks for 12 Hz cadence.
            sub_chunks = _split_long_paragraph(text, max_chars=280)
            for si, chunk in enumerate(sub_chunks):
                is_last_in_block = (line_idx == len(lines) - 1) and (
                    si == len(sub_chunks) - 1
                )
                strength = (
                    0.0 if cur_emotion == "neutral" else cur_strength
                )
                segments.append(
                    {
                        "index": len(segments),
                        "block_index": block_idx,
                        "emotion": cur_emotion,
                        "emotion_strength": strength,
                        "cadence": cur_cadence,
                        "text": chunk,
                        "pause_after_ms": 520 if is_last_in_block else 260,
                    }
                )
    return segments


def _split_long_paragraph(text: str, max_chars: int = 280) -> List[str]:
    """Break a long paragraph on sentence boundaries up to max_chars.

    Args:
        text: Paragraph string to split.
        max_chars: Soft character budget per synthesis chunk.

    Returns:
        List of sentence-grouped text chunks.
    """
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: List[str] = []
    cur = ""
    for s in sentences:
        if not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= max_chars:
            cur = cur + " " + s
        else:
            out.append(cur)
            cur = s
    if cur:
        out.append(cur)
    return out


def render_audiobook_chapter(
    script_text: str,
    synth_fn: Callable[
        [str, str, float, str, int], Tuple[np.ndarray, Dict[str, Any]]
    ],
    out_wav_path: Optional[pathlib.Path] = None,
    make_mp3: bool = True,
    base_seed: int = 7100,
    sr: int = SAMPLE_RATE_HZ,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render a parsed narration script into one mastered, unclipped chapter.

    Args:
        script_text: Plain-text chapter script with optional emotion tags.
        synth_fn: Callable accepting (text, emotion, strength, cadence, seed)
            and returning (waveform, metadata).
        out_wav_path: Optional output WAV path; writes WAV and optionally MP3.
        make_mp3: When True and ffmpeg is installed, also writes a sibling MP3.
        base_seed: Starting PRNG seed incremented once per segment.
        sr: Audio sample rate in Hz.

    Returns:
        Tuple of (mastered_waveform, chapter_metadata).

    Raises:
        ValueError: If script_text produces zero speakable segments.
    """
    segments = parse_narration_script(script_text)
    if not segments:
        raise ValueError(
            "Narration script produced zero speakable segments."
        )

    audio_parts: List[np.ndarray] = []
    timeline: List[Dict[str, Any]] = []
    cursor_s = 0.0

    for idx, seg in enumerate(segments):
        wav, _meta = synth_fn(
            seg["text"],
            seg["emotion"],
            float(seg["emotion_strength"]),
            seg["cadence"],
            base_seed + idx,
        )
        dur_s = len(wav) / float(sr)
        timeline.append(
            {
                "index": idx,
                "t_start_s": round(cursor_s, 3),
                "t_end_s": round(cursor_s + dur_s, 3),
                "duration_s": round(dur_s, 3),
                "emotion": seg["emotion"],
                "cadence": seg["cadence"],
                "text": seg["text"],
            }
        )
        audio_parts.append(wav.astype(np.float32))
        cursor_s += dur_s
        if idx < len(segments) - 1:
            pause_s = float(seg["pause_after_ms"]) / 1000.0
            n_pause = int(round(pause_s * sr))
            audio_parts.append(np.zeros(n_pause, dtype=np.float32))
            cursor_s += pause_s

    combined = np.concatenate(audio_parts).astype(np.float32)
    mastered, qa = unclipped_master(
        combined, sr=sr, tail_pad_ms=120.0, lead_pad_ms=40.0
    )

    out_info: Dict[str, Any] = {
        "schema_version": "ovb_audiobook_chapter_v1",
        "n_segments": len(segments),
        "total_duration_s": qa["duration_s"],
        "audio_qa": qa,
        "timeline": timeline,
    }
    if out_wav_path is not None:
        out_wav_path = pathlib.Path(out_wav_path)
        write_pcm16_wav(out_wav_path, mastered, sr)
        out_info["wav_path"] = str(out_wav_path)
        out_info["wav_sha256"] = sha256_file(out_wav_path)
        if make_mp3:
            mp3_path = out_wav_path.with_suffix(".mp3")
            if encode_mp3_if_available(
                out_wav_path, mp3_path, bitrate="192k"
            ):
                out_info["mp3_path"] = str(mp3_path)
                out_info["mp3_sha256"] = sha256_file(mp3_path)
    return mastered, out_info
