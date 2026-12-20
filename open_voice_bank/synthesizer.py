"""Unclipped sentence-level voice synthesizer and AAC phrase-bank exporter.

Combines:
  1. Portable saved Voice Bank (.safetensors LoRA + trimmed speaker anchor)
  2. Full-sentence non_streaming_mode=True generation (sees entire sentence
     before speaking the first syllable, avoiding choppy word-by-word cadence)
  3. Continuous SO(2048) tangent emotion/cadence shifts (neutral, warm, happy,
     laughing, sad, whisper, clear) with R^T R = I identity preservation
  4. In-code pronunciation override dictionary and terminal-cadence protection
  5. Soft-knee -3.5 dBTP / -19 dBFS unclipped mastering and natural decay tail
"""

from __future__ import annotations

import csv
import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .audio_dsp import (
    SAMPLE_RATE_HZ,
    encode_mp3_if_available,
    sha256_file,
    unclipped_master,
    write_pcm16_wav,
)
from .lora_engine import (
    ScopedDeltaPatch,
    compose_orthogonal_loras,
    factors_to_dense_deltas,
    load_lora_factors,
)
from .manifold_math import apply_tangent_prosody_shift
from .pronunciation import apply_pronunciation_rules, load_pronunciation_rules
from .trainer import load_qwen_tts, utc_now


def load_emotion_profiles(
    path: Optional[pathlib.Path],
) -> Dict[str, np.ndarray]:
    """Load optional calibration vectors (neutral plus expressive styles).

    Args:
        path: Optional path to an .npz archive mapping style names to speaker
            embeddings.

    Returns:
        Dictionary mapping style keys to 1D float32 NumPy arrays, or an empty
        dictionary when path is None or does not exist.
    """
    if path is None or not pathlib.Path(path).is_file():
        return {}
    out: Dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            out[k] = np.asarray(z[k], dtype=np.float32).reshape(-1)
    return out


class OpenVoiceSynthesizer:
    """Loaded voice bank synthesizer with zero base-weight mutation.

    Attributes:
        bank_dir: Directory holding voice_bank.json, LoRA weights, and anchor.
        manifest: Parsed voice_bank.json metadata dictionary.
        speaker_anchor: 1D float32 trimmed Karcher speaker embedding.
        deltas: Dense LoRA weight deltas applied transiently during inference.
        composition_diag: Diagnostics when a secondary LoRA is composed.
        emotion_profiles: Loaded optional SO(d) emotion reference vectors.
        pronunciation_rules: Active deterministic pronunciation override rules.
        tts: Loaded Qwen3TTSModel runtime object.
        torch: Imported PyTorch module matching tts.
    """

    def __init__(
        self,
        bank_dir: pathlib.Path,
        model_id_or_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        secondary_lora_bank: Optional[pathlib.Path] = None,
        secondary_scale: float = 0.75,
        emotion_profiles_path: Optional[pathlib.Path] = None,
        pronunciation_rules_path: Optional[pathlib.Path] = None,
        tts_runtime: Optional[Tuple[Any, Any]] = None,
    ) -> None:
        """Load a saved Voice Bank, optional secondary LoRA, and TTS runtime.

        Args:
            bank_dir: Directory containing voice_bank.json and bank artifacts.
            model_id_or_path: Optional base model override (defaults to the
                base_model recorded in voice_bank.json).
            cache_dir: Optional local Hugging Face cache directory.
            secondary_lora_bank: Optional second Voice Bank directory composed
                via QR-Stiefel orthogonal pullback.
            secondary_scale: Weight applied to the projected secondary LoRA.
            emotion_profiles_path: Optional path to emotion_profiles.npz.
            pronunciation_rules_path: Optional path to
                pronunciation_overrides.json.
            tts_runtime: Optional preloaded (tts, torch) tuple to reuse.
        """
        self.bank_dir = pathlib.Path(bank_dir)
        manifest_file = self.bank_dir / "voice_bank.json"
        self.manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        anchor_file = self.bank_dir / self.manifest["speaker_anchor_file"]
        self.speaker_anchor = (
            np.load(anchor_file).astype(np.float32).reshape(-1)
        )

        lora_path = self.bank_dir / self.manifest["lora_file"]
        factors, meta = load_lora_factors(lora_path)
        rank = int(meta.get("rank", self.manifest.get("rank", 8)))
        alpha = float(meta.get("alpha", self.manifest.get("alpha", 16.0)))
        self.deltas = factors_to_dense_deltas(
            factors, rank=rank, alpha=alpha
        )
        self.composition_diag: Optional[Dict[str, float]] = None

        if secondary_lora_bank is not None:
            sec_dir = pathlib.Path(secondary_lora_bank)
            sec_m = json.loads(
                (sec_dir / "voice_bank.json").read_text(encoding="utf-8")
            )
            sec_f, sec_meta = load_lora_factors(sec_dir / sec_m["lora_file"])
            sec_d = factors_to_dense_deltas(
                sec_f,
                rank=int(sec_meta.get("rank", sec_m.get("rank", 8))),
                alpha=float(sec_meta.get("alpha", sec_m.get("alpha", 16.0))),
            )
            self.deltas, self.composition_diag = compose_orthogonal_loras(
                self.deltas, sec_d, secondary_scale=secondary_scale
            )

        ep_path = emotion_profiles_path
        if ep_path is None and self.manifest.get("emotion_profiles_file"):
            cand = self.bank_dir / str(self.manifest["emotion_profiles_file"])
            if cand.is_file():
                ep_path = cand
        self.emotion_profiles = load_emotion_profiles(ep_path)

        pr_path = pronunciation_rules_path
        if pr_path is None and self.manifest.get("pronunciation_rules_file"):
            cand = self.bank_dir / str(
                self.manifest["pronunciation_rules_file"]
            )
            if cand.is_file():
                pr_path = cand
        self.pronunciation_rules = load_pronunciation_rules(pr_path)

        base_model = (
            model_id_or_path
            or self.manifest.get("base_model")
            or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        )
        self.tts, self.torch = (
            tts_runtime
            if tts_runtime is not None
            else load_qwen_tts(base_model, cache_dir=cache_dir)
        )

    def _make_prompt_item(self, spk_vec: np.ndarray) -> List[Any]:
        """Wrap a NumPy speaker embedding into a Qwen3-TTS prompt item list.

        Args:
            spk_vec: 1D float32 speaker embedding vector.

        Returns:
            Single-element list containing a VoiceClonePromptItem.
        """
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        t = self.torch.tensor(
            spk_vec.astype(np.float32),
            device=self.tts.model.talker.device,
            dtype=self.tts.model.talker.dtype,
        )
        return [
            VoiceClonePromptItem(
                ref_code=None,
                ref_spk_embedding=t,
                x_vector_only_mode=True,
                icl_mode=False,
                ref_text=None,
            )
        ]

    def synthesize(
        self,
        text: str,
        emotion: str = "neutral",
        emotion_strength: float = 0.65,
        lora_scale: float = 1.0,
        language: Optional[str] = None,
        cadence: str = "natural",
        seed: int = 20261218,
        temperature: float = 0.65,
        top_p: float = 0.88,
        extra_rules: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Generate an unclipped, full-sentence audio clip in the banked voice.

        Args:
            text: Sentence or phrase to synthesize.
            emotion: Target delivery style key (e.g. 'neutral', 'warm',
                'happy', 'laughing', 'sad', 'whisper', 'clear').
            emotion_strength: Geodesic shift multiplier for non-neutral styles.
            lora_scale: Multiplier applied to LoRA weight deltas.
            language: Optional language override (defaults to manifest value).
            cadence: Delivery cadence ('natural' or 'slow_clear').
            seed: Deterministic RNG seed for torch generation.
            temperature: Sampling temperature for Qwen3-TTS generation.
            top_p: Nucleus sampling probability threshold.
            extra_rules: Optional per-call pronunciation override dictionary.

        Returns:
            Tuple of (mastered_float32_waveform, metadata_dict).

        Raises:
            ValueError: If text is empty after normalization.
        """
        rules = (
            extra_rules
            if extra_rules is not None
            else self.pronunciation_rules
        )
        proc_text, applied_rules = apply_pronunciation_rules(
            text, rules=rules, cadence=cadence
        )
        if not proc_text:
            raise ValueError("Input text is empty after normalization.")

        spk = self.speaker_anchor.copy()
        geo_diag: Dict[str, Any] = {
            "emotion": emotion,
            "angle_deg": 0.0,
            "norm_err": 0.0,
        }
        emo_key = (emotion or "neutral").strip().lower()
        if (
            emo_key != "neutral"
            and emo_key in self.emotion_profiles
            and "neutral" in self.emotion_profiles
            and abs(float(emotion_strength)) > 1e-6
        ):
            spk, geo_diag = apply_tangent_prosody_shift(
                speaker_vec=spk,
                neutral_ref=self.emotion_profiles["neutral"],
                style_ref=self.emotion_profiles[emo_key],
                strength=float(emotion_strength),
            )
            geo_diag["emotion"] = emo_key

        eff_lang = language or self.manifest.get("language") or "Auto"
        prompt_items = self._make_prompt_item(spk)

        self.torch.manual_seed(int(seed))
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(int(seed))

        # Bound 12 Hz codec tokens to realistic duration (~2.2-5 words/s).
        n_words = max(1, len(proc_text.split()))
        min_tokens = max(12, min(96, int(n_words * 2)))
        max_tokens = max(96, min(540, int(n_words * 18 + 72)))

        with ScopedDeltaPatch(
            self.tts.model, self.deltas, scale=float(lora_scale)
        ):
            wavs, sr = self.tts.generate_voice_clone(
                text=proc_text,
                language=eff_lang,
                voice_clone_prompt=prompt_items,
                non_streaming_mode=True,
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=40,
                repetition_penalty=1.08,
                min_new_tokens=min_tokens,
                max_new_tokens=max_tokens,
            )

        raw_wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        mastered, qa = unclipped_master(raw_wav, int(sr))
        meta = {
            "raw_text": text,
            "spoken_text": proc_text,
            "applied_rules": applied_rules,
            "language": eff_lang,
            "lora_scale": float(lora_scale),
            "cadence": cadence,
            "emotion_diag": geo_diag,
            "audio_qa": qa,
            "sample_rate_hz": int(sr),
        }
        return mastered, meta

    def export_aac_phrase_bank(
        self,
        csv_path: pathlib.Path,
        out_dir: pathlib.Path,
        make_mp3: bool = True,
        lora_scale: float = 1.0,
        base_seed: int = 4200,
    ) -> Dict[str, Any]:
        """Batch-export a CSV/JSON communication board into WAV/MP3 clips.

        Expected columns/keys: id, category, text, and optional emotion,
        emotion_strength, and cadence.

        Args:
            csv_path: Path to an input CSV or JSON phrase list.
            out_dir: Output directory where wav/, mp3/, and
                board_manifest.json are written.
            make_mp3: When True and ffmpeg is available, also write MP3 clips.
            lora_scale: Scalar multiplier applied to LoRA weight deltas.
            base_seed: Base PRNG seed incremented once per exported phrase.

        Returns:
            Written board_manifest.json dictionary.
        """
        out_dir = pathlib.Path(out_dir)
        wav_dir = out_dir / "wav"
        mp3_dir = out_dir / "mp3"
        wav_dir.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, str]] = []
        csv_path = pathlib.Path(csv_path)
        if csv_path.suffix.lower() == ".json":
            rows = json.loads(csv_path.read_text(encoding="utf-8"))
        else:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        exported: List[Dict[str, Any]] = []
        for idx, r in enumerate(rows):
            raw_pid = str(r.get("id") or f"phrase_{idx + 1:03d}")
            pid = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_pid).strip("_")
            txt = str(r.get("text") or "").strip()
            if not txt:
                continue
            emo = str(r.get("emotion") or "neutral").strip() or "neutral"
            emo_s = float(r.get("emotion_strength") or 0.65)
            cad = str(r.get("cadence") or "natural").strip() or "natural"
            cat = str(r.get("category") or "general").strip()

            wav, meta = self.synthesize(
                text=txt,
                emotion=emo,
                emotion_strength=emo_s,
                lora_scale=lora_scale,
                cadence=cad,
                seed=base_seed + idx,
            )
            wp = wav_dir / f"{pid}.wav"
            write_pcm16_wav(wp, wav, SAMPLE_RATE_HZ)
            mp_rel = None
            if make_mp3:
                mp = mp3_dir / f"{pid}.mp3"
                if encode_mp3_if_available(wp, mp):
                    mp_rel = str(mp.relative_to(out_dir))
            exported.append(
                {
                    "id": pid,
                    "category": cat,
                    "text": txt,
                    "spoken_text": meta["spoken_text"],
                    "emotion": emo,
                    "wav": str(wp.relative_to(out_dir)),
                    "mp3": mp_rel,
                    "wav_sha256": sha256_file(wp),
                    "audio_qa": meta["audio_qa"],
                }
            )

        board_manifest = {
            "schema_version": "ovb_aac_board_export_v1",
            "created_utc": utc_now(),
            "voice_name": self.manifest.get("voice_name"),
            "n_phrases": len(exported),
            "all_hard_clip_free": all(
                x["audio_qa"]["hard_clip_free"] for x in exported
            ),
            "phrases": exported,
        }
        (out_dir / "board_manifest.json").write_text(
            json.dumps(board_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return board_manifest
