# Open Voice Bank

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## Plain-English Overview

Free, local, open-source voice preservation, unclipped prosody synthesis, and code-level pronunciation control built on top of open Apache-2.0 `Qwen3-TTS-12Hz-1.7B-Base`.

> **Important Notice (Apache-2.0 AS-IS Software)**
> Open Voice Bank is free open-source software provided strictly **AS IS**, without warranty of any kind. It is **not a medical device**, does not provide medical, clinical, or speech-therapy advice, and makes **no clinical, diagnostic, or therapeutic promises**. Anyone is free to use, audit, modify, or build on it at zero cost under the Apache-2.0 license.

### Why This Exists

Many commercial voice-cloning and communication-board voices either charge high fees or sound choppy, monotone, and clipped at the ends of words and sentences. If a person wants to preserve their own voice offline (from short recordings or older family videos) and adjust pronunciation or phrasing in plain code without recurring subscriptions, they should be able to do that on their own hardware for free.

Open Voice Bank gives anyone four concrete, verifiable tools in one local package:

1. **Save Your Own Voice Offline (~5 to 15 MB Portable File):** Drop 10 to 40 short clips (or rescue long recordings automatically via local VAD slicing + local `faster-whisper` transcription) and train a lightweight rank-8 `.safetensors` LoRA + outlier-trimmed spherical speaker anchor. Base weights never change, and no audio ever leaves your machine.
2. **Two Transparent Training Modes:**
   * `full_voice_bank`: Adapts both the `talker` (text-to-cadence/prosody, codebook 0) and `code_predictor` (fine vocal timbre and formants, codebooks 1 to 15) across Qwen3-TTS's exact dual-stream teacher-forcing path. Best for intact voice preservation, historical recordings, or regional dialects.
   * `timbre_lock_clean_speech`: Freezes the fluent `talker` articulation backbone and trains only the speaker anchor plus the residual timbre `code_predictor` (codebooks 1 to 15). Designed to capture vocal timbre while keeping sentence timing and articulation fluent in code.
3. **Unclipped Full-Sentence Synthesis & Expressive Prosody:**
   * Runs `non_streaming_mode=True` so the model reads the entire sentence before generating the first syllable, eliminating choppy word-by-word concatenation.
   * Applies exact norm-preserving `SO(2048)` tangent geodesics (`R^T R = I`) for continuous delivery styles (`neutral`, `warm`, `happy`, `laughing`, `sad`, `whisper`, `clear`) without distorting speaker identity.
   * Masters every output clip through a pure-NumPy DC-removal, active-RMS normalization, `-3.5 dBTP` tanh soft-knee true-peak limiter, raised-cosine edge fades, and a 90 ms natural decay tail so zero samples clip and sentence endings never snap shut.
4. **Fix Words in Code & Export to Any Board:**
   * Edit hard names, local dialect words, or clarity pauses in plain JSON (`pronunciation_overrides.json`) without retraining.
   * Batch-export a CSV/JSON communication board into unclipped WAV/MP3 files (`ovb export-board`), or run the offline-first zero-CDN local Web Studio and OpenAI-compatible `POST /v1/audio/speech` server (`ovb serve`).

## Engineering Specification & Reproducibility

### Target System & Hardware

| Task | Requirements |
|---|---|
| Offline tests and sample checks | Python 3.10+, NumPy, and a CPU. The commands below use Bash and GNU `sha256sum`. The HTTP test opens a temporary loopback port. Measured on AMD Ryzen 9 5900XT (Linux, Python 3.12.3): `8/8` tests in `0.69 s` wall time, peak host RSS `49,808 KiB` (`48.6 MiB`). |
| Audio import and export | PCM16 WAV works directly. Install `ffmpeg` on `PATH` for other input formats and MP3 export. Prepared audio is mono at 24 kHz. |
| Training and synthesis | Install the `gpu` extra and a PyTorch build compatible with your system. The verifier describes a 32 GB NVIDIA V100 using FP32. The loader defaults to BF16 on CUDA devices with compute capability 8 or higher and FP32 on CPU. Saved 2026-12-18 V100 run (`docs/verification_report.json`): `full_voice_bank` LoRA training `6.46 s` (`2.598 MB`, 18 modules), `timbre_lock_clean_speech` LoRA training `2.16 s` (`1.096 MB`, 10 modules), total script wall time `295.44 s`. Peak GPU VRAM, peak host RAM, and per-clip synthesis wall time / real-time factor (RTF) were not logged (`[00]`) in that saved 2026-12-18 report; `scripts/verify_open_voice_bank_gpu.py` now records `peak_gpu_vram_mb`, `peak_host_rss_mb`, `synth_elapsed_s`, and `real_time_factor` on new runs. |

### Data Provenance & Known Limitations

The [verification script](scripts/verify_open_voice_bank_gpu.py) selects the first six default and four enunciated recordings of Expresso speaker `ex01` (`ylacombe/expresso`, licensed **`CC-BY-NC-4.0`**, non-commercial) in manifest order. It creates a second set by adding clipping and dropouts. All redistributed Expresso-derived demo clips under `docs/wav/`, `docs/mp3/`, and `docs/board_export/` are **non-commercial (`CC-BY-NC-4.0`)** and are separate from the repository's Apache-2.0 source code. The [saved report](docs/verification_report.json) records nine prepared clips per bank. Both runs used rank 8 and the Qwen3-TTS base model.

| Bank | Training input | Steps | Learning rate | Alpha |
|---|---|---:|---:|---:|
| `full_voice_bank` | Clean clips | 45 | 0.00012 | 8 |
| `timbre_lock_clean_speech` | Synthetically degraded copies | 20 | 0.00006 | 4 |

The [audio player](docs/index.html) compares a deliberately clipped, stitched baseline with full-sentence synthesis. The single-speaker examples cannot establish voice similarity or intelligibility for other speakers. A zero clipping count measures sample amplitude only. The stress-test label says 2.8x gain, while the current script multiplies peak-normalized input by 3.2 before clipping.

Observed non-monotonic / imperfect metrics in the saved report (`docs/verification_report.json`):
* **`timbre_lock_clean_speech` training loss (`docs/verification_report.json:83-88`):** total/sub-talker (`1..15`) loss increased slightly (`11.2258 -> 11.2919`) over 20 steps on synthetically degraded audio while codebook-0 loss moved `1.896 -> 1.5103`.
* **Emotion-slider ASR WER (`docs/verification_report.json:161-299`):** `5/7` emotion clips (`neutral`, `happy`, `laughing`, `whisper`, `clear`) recorded `wer: 0.1429` (`2/7` clips `warm` and `sad` recorded `wer: 0.0`), driven by `faster-whisper` transcribing `"I am"` as `"I'm"` (2 word edits over 14 reference words).
* **Epistemic boundary:** `certifies_zero_unknowns: false` — single-speaker `ex01` verification checks clip-free DSP bounds, LoRA roundtrip, and recorded ASR/speaker-cosine metrics on the archived clips only; generalization to unseen voices, acoustic environments, or clinical/AAC populations is unverified (`[00]`).

The reference manifest, original recordings, trained adapters, and model weights are external inputs. The checksums verify the files in this checkout. New training runs can differ with input order, model revision, hardware, and library versions.

### Step-by-Step How to Install & Reproduce

**1. Install the CPU package** from the repository root. The requirements file pins NumPy for the offline checks.

```bash
git clone https://github.com/Atlas3DSS/open-voice-bank.git
cd open-voice-bank
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
```

**2. Verify the checkout and compare two WAVs.** Once installed, these checks run offline without model weights.

```bash
sha256sum -c SHA256SUMS.txt
python3 -B -m unittest discover -s tests -v
ovb verify-audio --input docs/wav/01_simulated_clipped_word_stitch.wav
ovb verify-audio --input docs/wav/02_ovb_unclipped_full_sentence.wav
```

Expect all checksums to pass and eight tests to report `OK`. In the two JSON outputs, `clipped_samples` should be `158` and `0`, respectively. The counter includes samples with absolute amplitude at least `0.995`.

**3. Optionally repeat the GPU experiment.** Install the model dependencies with `python -m pip install -e ".[gpu]"`. Supply a Qwen3-TTS model cache, a local faster-whisper model directory, and a JSON manifest. Its `refs.paralinguistic` array must contain records with `group`, `wav24_path`, and `transcript`. Include the `expresso_default`, `expresso_enunciated`, `expresso_happy`, `expresso_laughing`, `expresso_sad`, and `expresso_whisper` groups for style calibration. Cache the weights before working offline.

Set the three input paths via CLI flags (`--refs-manifest`, `--hf-cache`, `--asr-dir`) or environment variables (`OVB_REFS_MANIFEST`, `OVB_HF_CACHE`, `OVB_ASR_DIR`). Use an empty output directory outside the checkout to keep the published evidence intact.

```bash
python3 -B scripts/verify_open_voice_bank_gpu.py \
  --refs-manifest "$REFS_MANIFEST" --hf-cache "$HF_CACHE" \
  --asr-dir "$ASR_DIR" --steps 45 --out-dir ../ovb-run
```

Compare `../ovb-run/docs/verification_report.json` with the saved report. Check the clip counts, the per-clip `audio_qa` values, and `all_ovb_outputs_clip_free`. The saved value is `true` for the generated outputs. The script excludes the intentionally clipped baseline and degraded input from this flag.

### Quick Start

To train on your own recordings, use audio you have permission to use. Put clips in `my_raw_recordings/` and supply matching `.txt` transcripts for short clips, or let faster-whisper transcribe them. For narration, create a plain-text `chapter1.txt`. Style shifts require a calibrated `emotion_profiles.npz` supplied with `--emotion-profiles` or referenced in the bank manifest.

```bash
pip install -e ".[gpu]"

# 1. Rescue and clean raw clips or long recordings into 2-11s utterances (100% local)
ovb prepare --input-dir ./my_raw_recordings --work-dir ./my_dataset --language en

# 2. Train a portable local Voice Bank (.safetensors + speaker_anchor.npy)
#    Use --mode full_voice_bank (intact/archival voice) OR --mode timbre_lock_clean_speech
ovb train --manifest ./my_dataset/dataset_manifest.json --out-dir ./my_voice_bank \
  --voice-name my_voice --mode full_voice_bank --steps 120

# 3. Speak an unclipped sentence with emotion and pronunciation overrides
ovb speak --bank ./my_voice_bank --rules examples/pronunciation_overrides.json \
  --emotion warm --emotion-strength 0.65 \
  --text "Good morning! Could I please have a warm cup of coffee?" \
  --out greeting.wav

# 4. Batch-export an entire CSV phrase board into unclipped WAV/MP3 files + Open Board Format (.obz)
ovb export-board --bank ./my_voice_bank --csv examples/sample_aac_board.csv --out-dir ./my_board_audio
ovb export-obz --board-manifest ./my_board_audio/board_manifest.json --out ./my_board.obz

# 5. Narrate a full audiobook chapter with inline [warm]/[whisper]/[laughing]/[sad] tags
ovb narrate --bank ./my_voice_bank --script chapter1.txt --out chapter1_mastered.wav

# 6. Launch the zero-terminal 3-Tab Web Studio (Tap-to-Speak Board, Save My Voice Mic Recorder, Audiobook Studio) + /v1/audio/speech
ovb serve --bank ./my_voice_bank --port 8788
```

### Zero-Terminal Launchers & Maximum Open Interop

* **Desktop 1-Click Launchers:** `launchers/start_windows.bat` (Windows) and `launchers/start_mac_linux.sh` (macOS / Linux) start the 3-tab browser studio (Tap-to-Speak Tiles + Guided Mic Recorder + Audiobook Chapter Studio).
* **Free GPU Cloud Notebook (No Local GPU Needed):** `notebooks/Open_Voice_Bank_1Click_Colab.ipynb` trains a portable ~2.6 MB `.safetensors` voice bank and exports a `.obz` board on a free T4 GPU.
* **Zero-Compromise Open AAC Interop (`bridges/INTEROP.md`):**
  * **Open Board Format (`.obz`):** Verified offline export (`ovb export-obz`) with embedded unclipped audio for Cboard, CoughDrop, AsTeRICS Grid, and OBF-compatible AAC apps.
  * **Android / NovaChat (`Synthesizer -> Android`):** Starter Apache-2.0 Kotlin `TextToSpeechService` template (`bridges/android_tts_service/OpenVoiceBankTtsService.kt`).
  * **iOS / TouchChat / LAMP / Proloquo2Go (`Settings > Speech > Voice`):** Starter Apache-2.0 Swift `AVSpeechSynthesisProviderAudioUnit` template (`bridges/ios_avspeech_provider/OpenVoiceBankAudioUnit.swift`, iOS 16+ system-wide speech hook).
  * **Local HTTP + SSML API:** `POST /v1/audio/speech` accepts both plain text and SSML (`<prosody rate="slow">`, `<break/>`, `<emphasis>`).

### Live Verified Audio Proof

Listen to the live side-by-side GPU verification clips (including simulated hard-clipped/word-stitched baseline vs unclipped full-sentence synthesis, `full_voice_bank` vs `timbre_lock_clean_speech` mode on simulated clipped input, expressive `SO(2048)` delivery styles, and in-code pronunciation overrides) on the GitHub Pages player in `docs/`.

### Opt-In Integration Hooks

Every voice bank, override file, `.obz` archive, and Python module works standalone on local hardware with zero cloud lock-in:

* **Standalone local verification:** Run `python3 -B -m unittest discover -s tests -v` (`8/8` CPU tests) and `sha256sum -c SHA256SUMS.txt` (`72` tracked files).
* **Optional local inference (`atlas-ingine`):** Users pairing speech synthesis with native local text/multimodal serving can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0 C++/CUDA server); optional and not required here.
* **Optional omni-modal decision and verification tools (`omni`):** Users building local multimodal audit or custody pipelines can inspect [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966) (omni-modal local decision cartridge and audio/text verifiers) and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet) (stateful hash-based authorization verification suite); standalone and opt-in with zero forced workflow.

---

## Technical Reference

| Component | Module | Key Invariant |
|---|---|---|
| Anti-clipping DSP & VAD rescue | `open_voice_bank/audio_dsp.py` | Soft-knee limiter strictly below `-3.5 dBTP` (`hard_clip_free == True`), 90 ms decay tail, raised-cosine fades |
| Spherical geometry & pullback | `open_voice_bank/manifold_math.py` | Exact `SO(d)` geodesics (`||R^T R - I||_F < 1e-14`), trimmed Karcher barycenter, QR-Stiefel LoRA pullback (`subspace_leak_fro < 1e-12` in float64 Frobenius norm) |
| In-code pronunciation rules | `open_voice_bank/pronunciation.py` | Deterministic word/pattern rules + terminal cadence punctuation without weight retraining |
| Portable LoRA engine | `open_voice_bank/lora_engine.py` | Rank-8 `.safetensors` (`lora_A`/`lora_B`), non-destructive `ScopedDeltaPatch`, zero base-weight mutation |
| Dual-stream 16-codebook trainer | `open_voice_bank/trainer.py` | Exact `Qwen3TTSTalkerForConditionalGeneration` non-streaming layout + `forward_sub_talker_finetune` |
| Synthesizer & AAC board export | `open_voice_bank/synthesizer.py` | `non_streaming_mode=True` full-sentence synthesis + CSV/JSON batch exporter |
| Audiobook chapter narrator | `open_voice_bank/audiobook.py` | Inline `[warm]/[whisper]/[laughing]/[sad]` emotion-tagged chapter narration (`ovb narrate`) with mastered WAV assembly |
| Open AAC & SSML interop | `open_voice_bank/interop.py` | Offline `.obz` Open Board Format export (`ovb export-obz`) and SSML parser (`<prosody>`, `<break/>`, `<emphasis>`) |
| Local Web Studio & API | `open_voice_bank/server.py` | Zero-CDN localhost 3-Tab Web Studio + `POST /v1/audio/speech` + `POST /api/speak` + `GET /health` |
| CLI entrypoint | `open_voice_bank/cli.py` | Subcommands `prepare`, `train`, `speak`, `export-board`, `export-obz`, `narrate`, and `serve` |

### Offline CPU Verification

```bash
python3 -B -m unittest discover -s tests -v
sha256sum -c SHA256SUMS.txt
```

### Engineering Note: Preventing Small-Dataset EOS Drift

During live GPU verification on small personal voice banks (9 to 19 clips), adapting 8 talker layers across all 5 linear projections (`q/v/o/gate/down`) at `lr=4e-4` and `alpha/rank=2.0` drove codebook-0 training loss down to `0.04` within 100 steps. That memorized the training clips and disrupted autoregressive `codec_eos` stop calibration on unseen sentences (causing premature cutoffs or runaway token generation).

Open Voice Bank prevents this failure mode with three explicit safeguards:
1. **Compact Talker Scope:** `full_voice_bank` adapts only `o_proj` and `down_proj` on the last 4 talker layers plus `code_predictor` layers, while `timbre_lock_clean_speech` keeps the entire `talker` frozen (`0` talker LoRA parameters).
2. **Cosine Decay + Anti-Overfit Early Stop:** `lr=1.2e-4`, `weight_decay=0.05`, `alpha/rank=1.0`, and automatic early stopping whenever rolling codebook-0 loss drops below `0.55`.
3. **Adaptive 12 Hz Token Bounds:** Inference bounds `min_new_tokens` and `max_new_tokens` dynamically from input word count rather than allowing unbounded 2048-token loops.
4. **Code-Predictor Feedback Coupling:** In `Qwen3-TTS`, the residual `code_predictor` tokens (`1..15`) are embedded and summed directly into the `talker`'s next-step input embedding. Aggressive `code_predictor` updates (`lr=4e-4` over 45 steps on degraded audio) pushed a frozen `talker` off-manifold (observed runaway duration `28.8s`, `WER=5.0`). `timbre_lock_clean_speech` caps effective LoRA scale (`alpha/rank <= 0.5`) and uses gentle `code_predictor` updates (`lr=6e-5`, `20` steps) so residual timbre stays strictly on-manifold.

### Upstream Credits & License

* Base speech architecture: [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Alibaba Qwen Team, Apache-2.0).
* Single-speaker verification reference audio: [Expresso](https://huggingface.co/datasets/ylacombe/expresso) (`ylacombe/expresso`, speaker `ex01`, **`CC-BY-NC-4.0`**, non-commercial). Redistributed Expresso-derived demo audio clips under `docs/wav/`, `docs/mp3/`, and `docs/board_export/` carry the non-commercial `CC-BY-NC-4.0` restriction.
* Optional local offline transcription: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT).
* Low-rank adapter structure inspired by [ai-toolkit](https://github.com/ostris/ai-toolkit) (MIT).
* This repository is released under **Apache-2.0** with the Axiom-0 / MITNC-1.0 Section 2 exclusion and Appendix A ([`LICENSE`](LICENSE)).
