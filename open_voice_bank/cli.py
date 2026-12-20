"""Command-line interface for Open Voice Bank (`ovb`).

Apache-2.0 open-source software provided AS IS without warranty of any kind.
Not a medical device and makes no clinical, diagnostic, or therapeutic
promises.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional

from . import AS_IS_NOTICE, __version__
from .audio_dsp import (
    SAMPLE_RATE_HZ,
    analyze_audio_quality,
    load_any_audio_24k,
    write_pcm16_wav,
)


def main(argv: Optional[list[str]] = None) -> int:
    """Parse CLI arguments and dispatch Open Voice Bank subcommands.

    Subcommands:
      - prepare: Slice and master raw audio/video clips into a dataset.
      - train: Train a portable local .safetensors Voice Bank LoRA.
      - speak: Synthesize one unclipped WAV clip from a saved Voice Bank.
      - export-board: Batch-render a CSV/JSON AAC phrase board to WAV/MP3.
      - export-obz: Package an exported board into Open Board Format (.obz).
      - narrate: Render a tagged chapter script into one mastered WAV/MP3.
      - serve: Start the localhost 3-tab Web Studio and /v1/audio/speech API.
      - verify-audio: Inspect clipping, peak dBFS, RMS, and SNR of an audio
        file.

    Args:
        argv: Optional list of CLI argument strings (defaults to sys.argv).

    Returns:
        Process exit status code (0 on success, non-zero on error).
    """
    ap = argparse.ArgumentParser(
        prog="ovb",
        description=f"Open Voice Bank v{__version__}. {AS_IS_NOTICE}",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser(
        "prepare",
        help=(
            "Slice & master raw clips or home videos into a clean "
            "training dataset"
        ),
    )
    p_prep.add_argument(
        "--input-dir",
        required=True,
        help="Folder of WAV/MP3/M4A/MP4 recordings",
    )
    p_prep.add_argument(
        "--work-dir",
        required=True,
        help="Output folder for cleaned clips + dataset_manifest.json",
    )
    p_prep.add_argument(
        "--asr-model",
        default=None,
        help="Local faster-whisper model dir or size (e.g. small)",
    )
    p_prep.add_argument(
        "--language",
        default="Auto",
        help="Language hint for local ASR (e.g. en, nl, Auto)",
    )
    p_prep.add_argument("--max-clips", type=int, default=60)

    p_train = sub.add_parser(
        "train",
        help="Train a portable local .safetensors Voice Bank LoRA",
    )
    p_train.add_argument(
        "--manifest",
        required=True,
        help="Path to dataset_manifest.json from `ovb prepare`",
    )
    p_train.add_argument(
        "--out-dir", required=True, help="Output Voice Bank directory"
    )
    p_train.add_argument("--voice-name", default="my_voice")
    p_train.add_argument(
        "--mode",
        choices=("full_voice_bank", "timbre_lock_clean_speech"),
        default="full_voice_bank",
        help=(
            "full_voice_bank adapts talker + timbre; "
            "timbre_lock_clean_speech freezes fluent talker"
        ),
    )
    p_train.add_argument("--language", default="Auto")
    p_train.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    p_train.add_argument("--hf-cache", default=None)
    p_train.add_argument("--rank", type=int, default=8)
    p_train.add_argument("--alpha", type=float, default=8.0)
    p_train.add_argument("--steps", type=int, default=45)
    p_train.add_argument("--lr", type=float, default=1.2e-4)

    p_speak = sub.add_parser(
        "speak",
        help="Generate one unclipped WAV clip from a saved Voice Bank",
    )
    p_speak.add_argument("--bank", required=True, help="Voice Bank directory")
    p_speak.add_argument("--text", required=True, help="Sentence to speak")
    p_speak.add_argument("--out", required=True, help="Output .wav path")
    p_speak.add_argument("--emotion", default="neutral")
    p_speak.add_argument("--emotion-strength", type=float, default=0.65)
    p_speak.add_argument(
        "--cadence", choices=("natural", "slow_clear"), default="natural"
    )
    p_speak.add_argument(
        "--rules", default=None, help="Optional pronunciation_overrides.json"
    )
    p_speak.add_argument(
        "--emotion-profiles",
        default=None,
        help="Optional emotion_profiles.npz",
    )
    p_speak.add_argument(
        "--secondary-bank",
        default=None,
        help="Optional second LoRA bank for orthogonal QR-Stiefel composition",
    )
    p_speak.add_argument("--lora-scale", type=float, default=1.0)
    p_speak.add_argument("--language", default=None)
    p_speak.add_argument("--hf-cache", default=None)

    p_board = sub.add_parser(
        "export-board",
        help=(
            "Batch-render an AAC phrase CSV/JSON into unclipped "
            "WAV/MP3 files"
        ),
    )
    p_board.add_argument("--bank", required=True)
    p_board.add_argument(
        "--csv", required=True, help="CSV or JSON list of phrases"
    )
    p_board.add_argument("--out-dir", required=True)
    p_board.add_argument("--emotion-profiles", default=None)
    p_board.add_argument("--rules", default=None)
    p_board.add_argument("--hf-cache", default=None)

    p_obz = sub.add_parser(
        "export-obz",
        help=(
            "Package an exported board into Open Board Format (.obz) "
            "with embedded audio"
        ),
    )
    p_obz.add_argument(
        "--board-manifest",
        required=True,
        help="Path to board_manifest.json from export-board",
    )
    p_obz.add_argument("--out", required=True, help="Output .obz file path")
    p_obz.add_argument("--name", default="Open Voice Bank Board")
    p_obz.add_argument("--columns", type=int, default=4)

    p_book = sub.add_parser(
        "narrate",
        help=(
            "Render an audiobook/narration text script with [emotion] tags "
            "into one mastered chapter"
        ),
    )
    p_book.add_argument("--bank", required=True)
    p_book.add_argument(
        "--script", required=True, help="Path to plain-text chapter script"
    )
    p_book.add_argument(
        "--out",
        required=True,
        help="Output chapter .wav path (also writes .mp3 if ffmpeg present)",
    )
    p_book.add_argument("--emotion-profiles", default=None)
    p_book.add_argument("--rules", default=None)
    p_book.add_argument("--hf-cache", default=None)

    p_serve = sub.add_parser(
        "serve",
        help=(
            "Start local offline Web Studio + OpenAI-compatible "
            "/v1/audio/speech"
        ),
    )
    p_serve.add_argument("--bank", required=True)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8788)
    p_serve.add_argument("--emotion-profiles", default=None)
    p_serve.add_argument("--rules", default=None)
    p_serve.add_argument("--hf-cache", default=None)

    p_qa = sub.add_parser(
        "verify-audio",
        help="Check any WAV/MP3 file for clipping, peak dBFS, RMS, and SNR",
    )
    p_qa.add_argument("--input", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "verify-audio":
        wav = load_any_audio_24k(pathlib.Path(args.input), SAMPLE_RATE_HZ)
        print(json.dumps(analyze_audio_quality(wav, SAMPLE_RATE_HZ), indent=2))
        return 0

    if args.cmd == "prepare":
        from .trainer import prepare_clips_from_folder

        mp = prepare_clips_from_folder(
            input_dir=pathlib.Path(args.input_dir),
            work_dir=pathlib.Path(args.work_dir),
            asr_model_dir=args.asr_model,
            language_hint=args.language,
            max_clips=args.max_clips,
            progress_cb=lambda m: print(f"[prepare] {m}", flush=True),
        )
        print(f"Prepared manifest: {mp}")
        return 0

    if args.cmd == "train":
        from .trainer import train_voice_bank

        m = train_voice_bank(
            dataset_manifest=pathlib.Path(args.manifest),
            output_dir=pathlib.Path(args.out_dir),
            voice_name=args.voice_name,
            mode=args.mode,
            language=args.language,
            model_id_or_path=args.model,
            cache_dir=args.hf_cache,
            rank=args.rank,
            alpha=args.alpha,
            steps=args.steps,
            lr=args.lr,
            progress_cb=lambda msg: print(f"[train] {msg}", flush=True),
        )
        print(json.dumps(m, indent=2))
        return 0

    if args.cmd == "speak":
        from .synthesizer import OpenVoiceSynthesizer

        sec_bank = (
            pathlib.Path(args.secondary_bank) if args.secondary_bank else None
        )
        emo_prof = (
            pathlib.Path(args.emotion_profiles)
            if args.emotion_profiles
            else None
        )
        rules_p = pathlib.Path(args.rules) if args.rules else None
        syn = OpenVoiceSynthesizer(
            bank_dir=pathlib.Path(args.bank),
            cache_dir=args.hf_cache,
            secondary_lora_bank=sec_bank,
            emotion_profiles_path=emo_prof,
            pronunciation_rules_path=rules_p,
        )
        wav, meta = syn.synthesize(
            text=args.text,
            emotion=args.emotion,
            emotion_strength=args.emotion_strength,
            lora_scale=args.lora_scale,
            language=args.language,
            cadence=args.cadence,
        )
        out_p = pathlib.Path(args.out)
        write_pcm16_wav(out_p, wav, SAMPLE_RATE_HZ)
        print(json.dumps({"out": str(out_p), "meta": meta}, indent=2))
        return 0

    if args.cmd == "export-board":
        from .synthesizer import OpenVoiceSynthesizer

        emo_prof = (
            pathlib.Path(args.emotion_profiles)
            if args.emotion_profiles
            else None
        )
        rules_p = pathlib.Path(args.rules) if args.rules else None
        syn = OpenVoiceSynthesizer(
            bank_dir=pathlib.Path(args.bank),
            cache_dir=args.hf_cache,
            emotion_profiles_path=emo_prof,
            pronunciation_rules_path=rules_p,
        )
        bm = syn.export_aac_phrase_bank(
            csv_path=pathlib.Path(args.csv),
            out_dir=pathlib.Path(args.out_dir),
        )
        print(json.dumps(bm, indent=2))
        return 0

    if args.cmd == "export-obz":
        from .interop import export_obz_package

        res = export_obz_package(
            board_manifest_path=pathlib.Path(args.board_manifest),
            out_obz_path=pathlib.Path(args.out),
            board_name=args.name,
            columns=args.columns,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "narrate":
        from .audiobook import render_audiobook_chapter
        from .synthesizer import OpenVoiceSynthesizer

        emo_prof = (
            pathlib.Path(args.emotion_profiles)
            if args.emotion_profiles
            else None
        )
        rules_p = pathlib.Path(args.rules) if args.rules else None
        syn = OpenVoiceSynthesizer(
            bank_dir=pathlib.Path(args.bank),
            cache_dir=args.hf_cache,
            emotion_profiles_path=emo_prof,
            pronunciation_rules_path=rules_p,
        )
        script_text = pathlib.Path(args.script).read_text(encoding="utf-8")
        _, info = render_audiobook_chapter(
            script_text=script_text,
            synth_fn=lambda t, e, s, c, seed: syn.synthesize(
                text=t,
                emotion=e,
                emotion_strength=s,
                cadence=c,
                seed=seed,
            ),
            out_wav_path=pathlib.Path(args.out),
            make_mp3=True,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "serve":
        from .server import create_server
        from .synthesizer import OpenVoiceSynthesizer

        emo_prof = (
            pathlib.Path(args.emotion_profiles)
            if args.emotion_profiles
            else None
        )
        rules_p = pathlib.Path(args.rules) if args.rules else None
        syn = OpenVoiceSynthesizer(
            bank_dir=pathlib.Path(args.bank),
            cache_dir=args.hf_cache,
            emotion_profiles_path=emo_prof,
            pronunciation_rules_path=rules_p,
        )
        srv_rules = (
            rules_p
            if rules_p is not None
            else pathlib.Path(args.bank) / "pronunciation_overrides.json"
        )
        srv = create_server(
            synth_fn=lambda t, e, s, c, r: syn.synthesize(
                text=t,
                emotion=e,
                emotion_strength=s,
                cadence=c,
                extra_rules=r,
            ),
            host=args.host,
            port=args.port,
            rules_path=srv_rules,
        )
        print(
            f"Open Voice Bank Studio running locally at "
            f"http://{args.host}:{args.port}",
            flush=True,
        )
        print(AS_IS_NOTICE, flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
