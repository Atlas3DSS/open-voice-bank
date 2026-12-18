"""Deterministic CPU unit tests for Open Voice Bank (zero GPU required)."""
from __future__ import annotations

import json
import math
import pathlib
import tempfile
import threading
import unittest
import urllib.request

import numpy as np

from open_voice_bank.audio_dsp import (
    SAMPLE_RATE_HZ,
    analyze_audio_quality,
    read_pcm16_wav,
    slice_long_recording_vad,
    unclipped_master,
    write_pcm16_wav,
)
from open_voice_bank.lora_engine import (
    compose_orthogonal_loras,
    factors_to_dense_deltas,
    load_lora_factors,
    save_lora_factors,
)
from open_voice_bank.manifold_math import (
    apply_so_d_geodesic,
    apply_tangent_prosody_shift,
    geodesic_angle_deg,
    orthogonal_lora_subspace_pullback,
    robust_spherical_barycenter,
)
from open_voice_bank.audiobook import parse_narration_script, render_audiobook_chapter
from open_voice_bank.interop import export_obz_package, parse_ssml
from open_voice_bank.pronunciation import apply_pronunciation_rules, load_pronunciation_rules
from open_voice_bank.server import create_server


class TestOpenVoiceBank(unittest.TestCase):
    def test_unclipped_master_eliminates_hard_clipping_and_adds_decay_tail(self) -> None:
        t = np.linspace(0.0, 2.0, 2 * SAMPLE_RATE_HZ, dtype=np.float32)
        # Deliberately overdriven clipped waveform with DC offset
        raw = np.clip(2.4 * np.sin(2.0 * math.pi * 220.0 * t) + 0.12, -1.0, 1.0)
        raw_qa = analyze_audio_quality(raw, SAMPLE_RATE_HZ)
        self.assertGreater(raw_qa["clipped_samples"], 1000)

        mastered, qa = unclipped_master(raw, SAMPLE_RATE_HZ, peak_ceiling_dbtp=-3.5, tail_pad_ms=90.0)
        self.assertTrue(qa["hard_clip_free"])
        self.assertEqual(qa["clipped_samples"], 0)
        self.assertLessEqual(qa["peak_dbfs"], -3.45)
        self.assertLess(abs(qa["dc_offset"]), 1e-3)
        # Final 80 ms must be quiet tail (never snaps at full amplitude)
        tail_peak = float(np.max(np.abs(mastered[-int(0.08 * SAMPLE_RATE_HZ) :])))
        self.assertLess(tail_peak, 1e-4)

        # Also verify high-crest-factor transient spike triggers soft-knee path cleanly
        spiky = 0.03 * np.sin(2.0 * math.pi * 220.0 * t).astype(np.float32)
        spiky[5000:5025] = 0.99
        spiky[12000:12020] = -0.99
        m_spiky, qa_spiky = unclipped_master(spiky, SAMPLE_RATE_HZ, peak_ceiling_dbtp=-3.5, tail_pad_ms=90.0)
        self.assertTrue(qa_spiky["hard_clip_free"])
        self.assertEqual(qa_spiky["clipped_samples"], 0)
        self.assertLessEqual(qa_spiky["peak_dbfs"], -3.45)

    def test_vad_slices_long_recording_into_clean_segments(self) -> None:
        sr = SAMPLE_RATE_HZ
        t_speech = np.linspace(0.0, 3.0, 3 * sr, dtype=np.float32)
        tone = 0.25 * np.sin(2.0 * math.pi * 300.0 * t_speech)
        sil = np.zeros(int(0.8 * sr), dtype=np.float32)
        long_wav = np.concatenate([sil, tone, sil, tone, sil])
        clips = slice_long_recording_vad(long_wav, sr, min_dur_s=2.0, max_dur_s=10.0)
        self.assertEqual(len(clips), 2)
        for _, _, seg in clips:
            dur = len(seg) / float(sr)
            self.assertGreaterEqual(dur, 2.5)
            self.assertLessEqual(dur, 4.0)

    def test_so_d_geodesic_and_tangent_prosody_invariants(self) -> None:
        rng = np.random.default_rng(42)
        v0 = rng.normal(size=2048).astype(np.float32) * 3.2
        v1 = rng.normal(size=2048).astype(np.float32) * 1.7
        v_half, d1 = apply_so_d_geodesic(v0, v1, alpha=0.5)
        self.assertLess(d1["orthogonality_err"], 1e-12)
        self.assertLess(d1["norm_err"], 1e-5)

        # Exact inverse returns to v0
        v_back, _ = apply_so_d_geodesic(v_half, v0, alpha=1.0)
        self.assertLess(geodesic_angle_deg(v_back, v0), 1e-3)

        # Tangent prosody shift preserves exact speaker norm and stays tangent-orthogonal
        neu = rng.normal(size=2048).astype(np.float32)
        sty = rng.normal(size=2048).astype(np.float32)
        v_emo, d2 = apply_tangent_prosody_shift(v0, neu, sty, strength=0.7)
        self.assertLess(d2["norm_err"], 1e-5)
        self.assertLess(d2["tangent_dot_spk"], 1e-12)
        self.assertLessEqual(abs(d2["angle_deg"]), 42.01)

    def test_trimmed_spherical_barycenter_rejects_outlier(self) -> None:
        rng = np.random.default_rng(7)
        true_center = rng.normal(size=256)
        true_center /= np.linalg.norm(true_center)
        clean_clips = [
            (true_center + (0.04 / math.sqrt(256)) * rng.normal(size=256)).astype(np.float32) for _ in range(7)
        ]
        outlier = (-true_center).astype(np.float32)
        anchor, diag = robust_spherical_barycenter(clean_clips + [outlier], trim_fraction=0.15)
        self.assertIn(7, diag["trimmed_indices"])
        self.assertLess(geodesic_angle_deg(anchor, true_center), 2.5)

    def test_qr_stiefel_lora_composition_and_persistence_roundtrip(self) -> None:
        rng = np.random.default_rng(99)
        f1 = {"talker.layers.20.self_attn.o_proj": (rng.normal(size=(8, 64)).astype(np.float32), rng.normal(size=(32, 8)).astype(np.float32))}
        f2 = {"talker.layers.20.self_attn.o_proj": (rng.normal(size=(8, 64)).astype(np.float32), rng.normal(size=(32, 8)).astype(np.float32))}

        with tempfile.TemporaryDirectory() as td:
            p1 = save_lora_factors(pathlib.Path(td) / "bank1.safetensors", f1, rank=8, alpha=16.0, metadata={"voice_name": "test"})
            loaded_f1, meta = load_lora_factors(p1)
            self.assertEqual(meta["voice_name"], "test")
            np.testing.assert_allclose(loaded_f1["talker.layers.20.self_attn.o_proj"][0], f1["talker.layers.20.self_attn.o_proj"][0], atol=1e-6)

        d1 = factors_to_dense_deltas(f1, rank=8, alpha=16.0)
        d2 = factors_to_dense_deltas(f2, rank=8, alpha=16.0)
        _, orth_diag = orthogonal_lora_subspace_pullback(d1["talker.layers.20.self_attn.o_proj"], d2["talker.layers.20.self_attn.o_proj"])
        self.assertLess(orth_diag["subspace_leak_fro"], 1e-10)
        comp, comp_diag = compose_orthogonal_loras(d1, d2, secondary_scale=0.8)
        self.assertLess(comp_diag["max_subspace_leak_fro"], 1e-10)
        self.assertIn("talker.layers.20.self_attn.o_proj", comp)

    def test_pronunciation_rules_and_terminal_cadence(self) -> None:
        rules = {
            "word_overrides": {"Nguyen": "Win", "AAC": "A. A. C."},
            "phoneme_substitutions": [],
            "pause_style": "slow_clear",
            "enforce_terminal_punctuation": True,
        }
        spoken, applied = apply_pronunciation_rules("Hello Dr Nguyen please test AAC today", rules=rules, cadence="slow_clear")
        self.assertIn("Win", spoken)
        self.assertIn("A. A. C.", spoken)
        self.assertTrue(spoken.endswith("."))
        self.assertFalse(spoken.endswith(".."))
        self.assertGreaterEqual(len(applied), 3)

    def test_local_http_server_health_speak_and_openai_speech(self) -> None:
        def fake_synth(text, emo, strength, cad, rules):
            spoken, applied = apply_pronunciation_rules(text, rules=rules, cadence=cad)
            t = np.linspace(0.0, 0.25, int(0.25 * SAMPLE_RATE_HZ), dtype=np.float32)
            wav, qa = unclipped_master(0.3 * np.sin(2.0 * math.pi * 240.0 * t), SAMPLE_RATE_HZ)
            return wav, {"spoken_text": spoken, "emotion": emo, "applied_rules": applied, "audio_qa": qa, "sample_rate_hz": SAMPLE_RATE_HZ}

        srv = create_server(fake_synth, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
                self.assertEqual(h["status"], "ok")
                self.assertIn("not a medical device", h["notice"].lower())

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/speech",
                data=json.dumps({"input": "<speak><prosody rate='slow'>Good morning</prosody></speak>", "ssml": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                wav_bytes = r.read()
                self.assertTrue(wav_bytes.startswith(b"RIFF"))
                self.assertEqual(r.headers.get("Content-Type"), "audio/wav")

            # Verify 3-tab Studio endpoints (/api/tiles, /api/audiobook)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tiles", timeout=5) as r:
                tiles = json.loads(r.read().decode("utf-8"))
                self.assertGreaterEqual(len(tiles), 5)

            req_b = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/audiobook",
                data=json.dumps({"script": "[warm] Chapter One.\n\n[whisper] Hello quietly.\n---\n[sad] The end."}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_b, timeout=5) as r:
                bdata = json.loads(r.read().decode("utf-8"))
                self.assertEqual(bdata["chapter_meta"]["n_segments"], 3)
                self.assertTrue(bdata["chapter_meta"]["audio_qa"]["hard_clip_free"])
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    def test_audiobook_parser_ssml_and_obz_export(self) -> None:
        segs = parse_narration_script("[warm] First line.\n\n[whisper] Second line.\n---\n[clear] Third line.")
        self.assertEqual([s["emotion"] for s in segs], ["warm", "whisper", "clear"])
        self.assertEqual(segs[1]["pause_after_ms"], 950)
        self.assertEqual(segs[2]["cadence"], "slow_clear")

        ssml = parse_ssml("<speak><prosody rate='slow'>Hello <break time='300ms'/> world</prosody></speak>")
        self.assertEqual(ssml["cadence"], "slow_clear")
        self.assertIn("Hello", ssml["text"])
        self.assertIn("world", ssml["text"])

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            w = np.zeros(int(0.2 * SAMPLE_RATE_HZ), dtype=np.float32)
            write_pcm16_wav(tdir / "wav" / "p1.wav", w, SAMPLE_RATE_HZ)
            bm = {"phrases": [{"id": "p1", "category": "greetings", "text": "Hello", "spoken_text": "Hello.", "wav": "wav/p1.wav", "mp3": None}]}
            (tdir / "board_manifest.json").write_text(json.dumps(bm), encoding="utf-8")
            obz_p = tdir / "board.obz"
            res = export_obz_package(tdir / "board_manifest.json", obz_p)
            self.assertEqual(res["n_buttons"], 1)
            self.assertEqual(res["n_embedded_sounds"], 1)
            import zipfile
            with zipfile.ZipFile(obz_p, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("manifest.json", names)
                self.assertIn("boards/main.obf", names)
                self.assertIn("sounds/p1.wav", names)


if __name__ == "__main__":
    unittest.main()
