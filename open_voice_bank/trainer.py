"""Full dual-stream text + 16-codebook Qwen3-TTS LoRA voice-bank trainer.

Directly uses Qwen3TTSTalkerForConditionalGeneration's native non-streaming
dual-stream embedding layout and `forward_sub_talker_finetune` so training
matches inference bit-for-bit across ALL 16 RVQ acoustic codebooks:
  - Codebook 0 (talker): text-to-phoneme alignment, cadence, phrasing, clean EOS
  - Codebooks 1..15 (code_predictor): fine vocal fold timbre, warmth, formants

Supports two transparent modes:
  1. full_voice_bank: adapts talker + code_predictor (best for intact voice
     preservation, rescued archival/home-video recordings, or local dialects).
  2. timbre_lock_clean_speech: adapts ONLY the speaker barycenter + code_predictor
     timbre residual codebooks while freezing the fluent talker backbone, so
     users whose current recordings contain clipping or articulation impediments
     can preserve vocal timbre without baking fluency glitches into the model.
"""
from __future__ import annotations

import datetime as _dt
import json
import pathlib
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import AS_IS_NOTICE, __version__
from .audio_dsp import (
    SAMPLE_RATE_HZ,
    analyze_audio_quality,
    linear_resample,
    load_any_audio_24k,
    sha256_file,
    slice_long_recording_vad,
    unclipped_master,
    write_pcm16_wav,
)
from .lora_engine import collect_target_modules, save_lora_factors
from .manifold_math import robust_spherical_barycenter

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4", ".mov"}


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_qwen_tts(
    model_id_or_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    cache_dir: Optional[str] = None,
    device: str = "cuda:0",
    dtype_str: str = "auto",
) -> Tuple[Any, Any]:
    """Load Qwen3-TTS cleanly on SM70 (V100 FP32) or Ampere/Hopper/Blackwell (BF16)."""
    import importlib.machinery
    import importlib.util
    import sys
    import types
    import torch

    # Stub optional 25Hz-tokenizer-only deps (sox, torchaudio.compliance.kaldi) if absent
    for _m in ("sox", "torchaudio", "torchaudio.compliance", "torchaudio.compliance.kaldi"):
        try:
            has_mod = importlib.util.find_spec(_m) is not None
        except (ModuleNotFoundError, ValueError):
            has_mod = False
        if not has_mod:
            _mod = types.ModuleType(_m)
            _mod.__spec__ = importlib.machinery.ModuleSpec(_m, None, is_package=True)
            _mod.__path__ = []
            sys.modules[_m] = _mod
            if "." in _m:
                parent_name, child_name = _m.rsplit(".", 1)
                if parent_name in sys.modules:
                    setattr(sys.modules[parent_name], child_name, _mod)

    from qwen_tts import Qwen3TTSModel

    if device.startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            # SM70 (V100) has no native BF16 and cuDNN LSTM/Conv can destabilize in FP16
            torch.backends.cudnn.enabled = False
            dtype = torch.float32
        else:
            dtype = torch.bfloat16 if dtype_str in ("auto", "bf16") else torch.float32
    else:
        device = "cpu"
        dtype = torch.float32

    # Prefer local HF snapshot directly when cache_dir already holds the repo (100% offline-safe)
    resolved_src = model_id_or_path
    local_only = False
    if cache_dir and not pathlib.Path(model_id_or_path).is_dir():
        repo_dir = pathlib.Path(cache_dir) / ("models--" + model_id_or_path.replace("/", "--")) / "snapshots"
        if repo_dir.is_dir():
            snaps = sorted(p for p in repo_dir.iterdir() if p.is_dir())
            if snaps:
                resolved_src = str(snaps[-1])
                local_only = True

    kwargs: Dict[str, Any] = {"device_map": device, "dtype": dtype}
    if local_only:
        kwargs["local_files_only"] = True
    elif cache_dir:
        kwargs["cache_dir"] = cache_dir
    tts = Qwen3TTSModel.from_pretrained(resolved_src, **kwargs)
    return tts, torch


def prepare_clips_from_folder(
    input_dir: pathlib.Path,
    work_dir: pathlib.Path,
    asr_model_dir: Optional[str] = None,
    language_hint: Optional[str] = None,
    max_clips: int = 60,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> pathlib.Path:
    """Rescue raw recordings (short clips OR long home videos/voicemails) into a clean training manifest.

    Reads optional `<stem>.txt` transcripts or `transcripts.jsonl`; if missing and
    faster-whisper is available, transcribes clips 100% locally offline.
    """
    input_dir = pathlib.Path(input_dir)
    work_dir = pathlib.Path(work_dir)
    clips_dir = work_dir / "prepared_wavs"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Load optional pre-existing transcripts.jsonl
    preset_texts: Dict[str, str] = {}
    t_jsonl = input_dir / "transcripts.jsonl"
    if t_jsonl.is_file():
        for line in t_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            fn = str(obj.get("file") or obj.get("wav") or "")
            tx = str(obj.get("text") or "").strip()
            if fn and tx:
                preset_texts[pathlib.Path(fn).name] = tx
                preset_texts[pathlib.Path(fn).stem] = tx

    files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No audio/video files found in {input_dir}")

    whisper = None
    def _ensure_whisper():
        nonlocal whisper
        if whisper is None:
            from faster_whisper import WhisperModel

            model_ref = asr_model_dir if asr_model_dir else "small"
            whisper = WhisperModel(model_ref, device="cpu", compute_type="int8")
        return whisper

    entries: List[Dict[str, Any]] = []
    clip_idx = 0
    for src in files:
        if len(entries) >= max_clips:
            break
        wav = load_any_audio_24k(src, SAMPLE_RATE_HZ)
        dur = len(wav) / float(SAMPLE_RATE_HZ)
        raw_qa = analyze_audio_quality(wav, SAMPLE_RATE_HZ)

        sidecar_txt = src.with_suffix(".txt")
        known_text = preset_texts.get(src.name) or preset_texts.get(src.stem)
        if not known_text and sidecar_txt.is_file():
            known_text = sidecar_txt.read_text(encoding="utf-8").strip()

        if dur <= 12.5 and dur >= 1.5:
            segs = [(0, len(wav), wav, known_text)]
        else:
            sliced = slice_long_recording_vad(wav, SAMPLE_RATE_HZ, min_dur_s=2.0, max_dur_s=11.0)
            segs = [(s, e, seg, None) for s, e, seg in sliced]

        for s, e, seg_wav, seg_text in segs:
            if len(entries) >= max_clips:
                break
            cleaned, qa = unclipped_master(seg_wav, SAMPLE_RATE_HZ, tail_pad_ms=60.0, lead_pad_ms=20.0)
            if qa["duration_s"] < 1.5:
                continue
            out_wav = clips_dir / f"clip_{clip_idx:04d}.wav"
            write_pcm16_wav(out_wav, cleaned, SAMPLE_RATE_HZ)
            text = (seg_text or "").strip()
            asr_used = False
            if not text:
                w = _ensure_whisper()
                kwargs = {"beam_size": 3, "vad_filter": True}
                if language_hint and language_hint.lower() != "auto":
                    kwargs["language"] = language_hint.lower()[:2]
                # Pass 16 kHz float32 numpy directly to bypass PyAV container version mismatches
                audio_16k = linear_resample(cleaned, SAMPLE_RATE_HZ, 16000)
                segs_t, _ = w.transcribe(audio_16k, **kwargs)
                text = " ".join(x.text.strip() for x in segs_t).strip()
                asr_used = True
            if len(text) < 4:
                continue
            entries.append(
                {
                    "clip_id": f"clip_{clip_idx:04d}",
                    "source_file": src.name,
                    "wav_path": str(out_wav.resolve()),
                    "text": text,
                    "duration_s": qa["duration_s"],
                    "raw_clipped_fraction": raw_qa["clipped_fraction"],
                    "cleaned_qa": qa,
                    "auto_transcribed": asr_used,
                    "wav_sha256": sha256_file(out_wav),
                }
            )
            clip_idx += 1
            if progress_cb:
                progress_cb(f"Prepared {entries[-1]['clip_id']} ({qa['duration_s']}s): {text[:60]}")

    if not entries:
        raise RuntimeError("No valid 1.5-12s speech clips with transcripts could be prepared.")

    manifest = {
        "schema_version": "ovb_dataset_manifest_v1",
        "created_utc": utc_now(),
        "notice": AS_IS_NOTICE,
        "n_clips": len(entries),
        "total_duration_s": round(sum(e["duration_s"] for e in entries), 2),
        "clips": entries,
    }
    manifest_path = work_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def _build_dual_stream_teacher_forcing(
    tts: Any,
    torch: Any,
    text: str,
    ref_code: Any,
    ref_spk: Any,
    language: str = "Auto",
) -> Tuple[Any, Any, int]:
    """Build exact Qwen3-TTS non_streaming_mode=True teacher-forcing embeddings.

    Mirrors Qwen3TTSForConditionalGeneration.generate (modeling_qwen3_tts.py):
      [role_tokens] + [lang/speaker_slot] + [text_tokens + tts_eos + codec_pad]
      + [tts_pad + codec_bos] + [sum_16_codebooks(frame_t) + tts_pad for t=0..T-1]
    Returns: (seq_embeds [1, S, D], ref_code_2d [T, 16], bos_idx)
    """
    model = tts.model
    talker = model.talker
    cfg = model.config
    tcfg = cfg.talker_config
    device = talker.device
    dtype = talker.dtype

    codes = ref_code.to(device)
    if codes.ndim == 3:
        codes = codes[0]
    codes = codes.long()  # [T, 16]
    spk = ref_spk.to(device=device, dtype=dtype).view(1, 1, -1)

    input_id = tts._tokenize_texts([tts._build_assistant_text(text)])[0].to(device)
    id_dtype = input_id.dtype

    tts_bos_embed, tts_eos_embed, tts_pad_embed = talker.text_projection(
        talker.get_text_embeddings()(
            torch.tensor(
                [[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
                device=device,
                dtype=id_dtype,
            )
        )
    ).chunk(3, dim=1)

    lang_key = (language or "Auto").lower()
    if lang_key == "auto" or lang_key not in tcfg.codec_language_id:
        codec_prefill_list = [[tcfg.codec_nothink_id, tcfg.codec_think_bos_id, tcfg.codec_think_eos_id]]
    else:
        lang_id = tcfg.codec_language_id[lang_key]
        codec_prefill_list = [[tcfg.codec_think_id, tcfg.codec_think_bos_id, lang_id, tcfg.codec_think_eos_id]]

    c_emb_0 = talker.get_input_embeddings()(torch.tensor(codec_prefill_list, device=device, dtype=id_dtype))
    c_pad_emb = talker.get_input_embeddings()(torch.tensor([[tcfg.codec_pad_id]], device=device, dtype=id_dtype))
    c_bos_emb = talker.get_input_embeddings()(torch.tensor([[tcfg.codec_bos_id]], device=device, dtype=id_dtype))

    codec_input_emb = torch.cat([c_emb_0, spk, c_pad_emb, c_bos_emb], dim=1)

    # Role prefix: <|im_start|>assistant\n
    role_emb = talker.text_projection(talker.get_text_embeddings()(input_id[:, :3]))
    # Header: tts_pad * (len-2) + tts_bos added to codec_input_emb[:, :-1]
    hdr_emb = (
        torch.cat([tts_pad_embed.expand(-1, codec_input_emb.shape[1] - 2, -1), tts_bos_embed], dim=1)
        + codec_input_emb[:, :-1]
    )

    # Non-streaming full text block paired with codec_pad
    text_body_ids = input_id[:, 3:-5]
    text_body_emb = torch.cat(
        [talker.text_projection(talker.get_text_embeddings()(text_body_ids)), tts_eos_embed],
        dim=1,
    )
    text_block = text_body_emb + c_pad_emb.expand(-1, text_body_emb.shape[1], -1)

    # BOS slot where frame 0 is predicted
    bos_slot = tts_pad_embed + c_bos_emb

    # Acoustic frames t = 0 .. T-1: sum ALL 16 codebook embeddings + tts_pad
    n_groups = int(tcfg.num_code_groups)
    frame_parts = [talker.get_input_embeddings()(codes[:, 0])]
    cp_embs = talker.code_predictor.get_input_embeddings()
    for gi in range(1, n_groups):
        frame_parts.append(cp_embs[gi - 1](codes[:, gi]))
    acoustic_sum = torch.stack(frame_parts, dim=0).sum(dim=0).unsqueeze(0)  # [1, T, D]
    acoustic_block = acoustic_sum + tts_pad_embed

    prefix = torch.cat([role_emb, hdr_emb, text_block], dim=1)
    bos_idx = int(prefix.shape[1])
    seq_embeds = torch.cat([prefix, bos_slot, acoustic_block], dim=1).to(dtype=dtype)
    return seq_embeds, codes, bos_idx


def train_voice_bank(
    dataset_manifest: pathlib.Path,
    output_dir: pathlib.Path,
    voice_name: str = "my_voice",
    mode: str = "full_voice_bank",
    language: str = "Auto",
    model_id_or_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    cache_dir: Optional[str] = None,
    rank: int = 8,
    alpha: float = 8.0,
    steps: int = 45,
    lr: float = 1.2e-4,
    subtalker_weight: float = 0.5,
    talker_last_n_layers: int = 4,
    min_c0_early_stop: float = 0.55,
    seed: int = 20261218,
    tts_runtime: Optional[Tuple[Any, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Train a portable, non-destructive Open Voice Bank bundle (.safetensors + voice_bank.json)."""
    t0 = time.time()
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = json.loads(pathlib.Path(dataset_manifest).read_text(encoding="utf-8"))
    clips_meta = ds.get("clips") or []
    if not clips_meta:
        raise ValueError("Dataset manifest has zero clips.")

    tts, torch = tts_runtime if tts_runtime is not None else load_qwen_tts(model_id_or_path, cache_dir=cache_dir)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    # Freeze all base weights explicitly
    for p in tts.model.parameters():
        p.requires_grad_(False)

    # 1. Pre-encode all clips (16-codebook acoustic codes + 2048-dim speaker vectors)
    encoded: List[Dict[str, Any]] = []
    spk_vecs_np: List[np.ndarray] = []
    for c in clips_meta:
        wav = load_any_audio_24k(pathlib.Path(c["wav_path"]), SAMPLE_RATE_HZ)
        with torch.no_grad():
            items = tts.create_voice_clone_prompt(
                ref_audio=(wav, SAMPLE_RATE_HZ),
                ref_text=str(c["text"]),
                x_vector_only_mode=False,
            )
            it = items[0]
            ref_code = it.ref_code.detach().clone()
            ref_spk = it.ref_spk_embedding.detach().clone()
        spk_np = ref_spk.float().cpu().numpy().reshape(-1)
        spk_vecs_np.append(spk_np)
        encoded.append(
            {
                "clip_id": c["clip_id"],
                "text": str(c["text"]),
                "ref_code": ref_code,
                "ref_spk": ref_spk,
                "duration_s": float(c.get("duration_s", len(wav) / SAMPLE_RATE_HZ)),
            }
        )

    # 2. Compute outlier-trimmed robust Karcher spherical speaker anchor
    anchor_np, anchor_diag = robust_spherical_barycenter(spk_vecs_np, trim_fraction=0.15)
    anchor_t = torch.tensor(anchor_np, device=tts.model.talker.device, dtype=tts.model.talker.dtype)
    if progress_cb:
        progress_cb(
            f"Anchored {len(encoded)} clips (kept {anchor_diag['n_kept']}, spread={anchor_diag['mean_spread_deg']} deg)"
        )

    # 3. Attach lightweight rank-r LoRA hooks (non-destructive forward hooks)
    targets = collect_target_modules(tts.model, mode=mode, talker_last_n_layers=talker_last_n_layers)
    if not targets:
        raise RuntimeError(f"No LoRA target modules found for mode={mode}")

    # In timbre_lock_clean_speech mode, code_predictor outputs sum into the frozen talker's
    # next-step input embedding; cap effective LoRA scale so residual codes stay on-manifold.
    eff_alpha = min(float(alpha), float(rank) * 0.5) if mode == "timbre_lock_clean_speech" else float(alpha)
    scale = eff_alpha / max(float(rank), 1.0)
    loras: Dict[str, Tuple[Any, Any]] = {}
    hooks = []
    params = []
    for key, mod in targets:
        out_f, in_f = mod.weight.shape
        dev = mod.weight.device
        dt = mod.weight.dtype
        A = torch.nn.Parameter(torch.randn(rank, in_f, device=dev, dtype=torch.float32) * (1.0 / max(in_f ** 0.5, 1.0)))
        B = torch.nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        loras[key] = (A, B)
        params.extend([A, B])

        def _make_hook(a_p, b_p, sc, target_dt):
            def _hk(_m, inp, out):
                x = inp[0].float()
                delta = ((x @ a_p.t()) @ b_p.t()) * sc
                return out + delta.to(dtype=target_dt)
            return _hk

        hooks.append(mod.register_forward_hook(_make_hook(A, B, scale, dt)))

    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)
    talker = tts.model.talker
    eos_id = int(tts.model.config.talker_config.codec_eos_token_id)

    loss_total_hist: List[float] = []
    loss_c0_hist: List[float] = []
    loss_sub_hist: List[float] = []
    early_stopped_step: Optional[int] = None

    try:
        for step in range(int(steps)):
            ex = encoded[step % len(encoded)]
            # Use trimmed barycenter anchor on half the steps so inference with barycenter matches training!
            use_spk = anchor_t if (step % 2 == 0) else ex["ref_spk"]
            seq_embeds, codes, bos_idx = _build_dual_stream_teacher_forcing(
                tts=tts,
                torch=torch,
                text=ex["text"],
                ref_code=ex["ref_code"],
                ref_spk=use_spk,
                language=language,
            )
            T = int(codes.shape[0])
            if T < 6:
                continue

            if mode == "timbre_lock_clean_speech":
                # Keep fluent talker frozen; backprop strictly through code_predictor (timbre/formants)
                with torch.no_grad():
                    out_h = talker.model(inputs_embeds=seq_embeds).last_hidden_state
                    pred_h = out_h[0, bos_idx : bos_idx + T, :].detach()
                    c0_logits = talker.codec_head(out_h[0, bos_idx : bos_idx + T + 1, :])
                    tgt_c0 = torch.cat([codes[:, 0], torch.tensor([eos_id], device=codes.device, dtype=torch.long)])
                    loss_c0 = torch.nn.functional.cross_entropy(c0_logits.float(), tgt_c0)
                _, loss_sub = talker.forward_sub_talker_finetune(codes, pred_h)
                loss = loss_sub.float()
            else:
                out_h = talker.model(inputs_embeds=seq_embeds).last_hidden_state
                pred_h_all = out_h[0, bos_idx : bos_idx + T + 1, :]
                c0_logits = talker.codec_head(pred_h_all)
                tgt_c0 = torch.cat([codes[:, 0], torch.tensor([eos_id], device=codes.device, dtype=torch.long)])
                loss_c0 = torch.nn.functional.cross_entropy(c0_logits.float(), tgt_c0)
                _, loss_sub = talker.forward_sub_talker_finetune(codes, pred_h_all[:T])
                loss = loss_c0 + float(subtalker_weight) * loss_sub.float()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            sched.step()

            loss_total_hist.append(float(loss.detach().cpu().item()))
            loss_c0_hist.append(float(loss_c0.detach().cpu().item()))
            loss_sub_hist.append(float(loss_sub.detach().cpu().item()))
            if progress_cb and ((step + 1) % max(1, steps // 6) == 0 or step == 0 or step == steps - 1):
                progress_cb(
                    f"step {step+1}/{steps} total={loss_total_hist[-1]:.4f} "
                    f"c0={loss_c0_hist[-1]:.4f} sub15={loss_sub_hist[-1]:.4f}"
                )
            # Overfit guard: on small voice banks (8-20 clips), stop before c0 memorization degrades EOS calibration
            if mode == "full_voice_bank" and len(loss_c0_hist) >= len(encoded):
                recent_c0 = float(np.mean(loss_c0_hist[-len(encoded) :]))
                if recent_c0 < float(min_c0_early_stop):
                    early_stopped_step = step + 1
                    if progress_cb:
                        progress_cb(
                            f"Early-stop anti-overfit guard triggered at step {step+1} "
                            f"(mean_c0={recent_c0:.4f} < {min_c0_early_stop})"
                        )
                    break
    finally:
        for hk in hooks:
            hk.remove()

    # 4. Save portable .safetensors LoRA + speaker anchor + voice_bank.json manifest
    factors_np = {
        k: (A.detach().float().cpu().numpy(), B.detach().float().cpu().numpy())
        for k, (A, B) in loras.items()
    }
    lora_path = save_lora_factors(
        output_dir / "voice_lora.safetensors",
        factors_np,
        rank=rank,
        alpha=eff_alpha,
        metadata={
            "voice_name": voice_name,
            "mode": mode,
            "language": language,
            "base_model": model_id_or_path,
            "ovb_version": __version__,
        },
    )
    anchor_path = output_dir / "speaker_anchor.npy"
    np.save(anchor_path, anchor_np.astype(np.float32))

    # Pick cleanest mid-length clip as optional reference metadata (not required at inference!)
    best_clip = sorted(clips_meta, key=lambda c: abs(float(c["duration_s"]) - 5.5))[0]
    elapsed = round(time.time() - t0, 2)
    bank_manifest = {
        "schema_version": "open_voice_bank_v1",
        "ovb_version": __version__,
        "created_utc": utc_now(),
        "notice": AS_IS_NOTICE,
        "voice_name": voice_name,
        "mode": mode,
        "language": language,
        "base_model": model_id_or_path,
        "rank": int(rank),
        "alpha": float(eff_alpha),
        "steps": int(steps),
        "lr": float(lr),
        "n_clips": len(encoded),
        "n_lora_modules": len(factors_np),
        "lora_file": lora_path.name,
        "lora_sha256": sha256_file(lora_path),
        "lora_size_mb": round(lora_path.stat().st_size / (1024 * 1024), 3),
        "speaker_anchor_file": anchor_path.name,
        "speaker_anchor_sha256": sha256_file(anchor_path),
        "speaker_anchor_diag": anchor_diag,
        "reference_clip_id": best_clip["clip_id"],
        "reference_text": best_clip["text"],
        "training_metrics": {
            "loss_total_start": round(loss_total_hist[0], 4) if loss_total_hist else None,
            "loss_total_end": round(loss_total_hist[-1], 4) if loss_total_hist else None,
            "loss_c0_start": round(loss_c0_hist[0], 4) if loss_c0_hist else None,
            "loss_c0_end": round(loss_c0_hist[-1], 4) if loss_c0_hist else None,
            "loss_sub15_start": round(loss_sub_hist[0], 4) if loss_sub_hist else None,
            "loss_sub15_end": round(loss_sub_hist[-1], 4) if loss_sub_hist else None,
            "elapsed_s": elapsed,
        },
        "emotion_profiles_file": None,
        "pronunciation_rules_file": None,
    }
    manifest_path = output_dir / "voice_bank.json"
    manifest_path.write_text(json.dumps(bank_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bank_manifest
