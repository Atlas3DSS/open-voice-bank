# Maximum Interop Without Compromising Open Source

Open Voice Bank is Apache-2.0 and never locks voices behind proprietary SDKs, accounts, or subscriptions. Instead, it connects to existing AAC apps, tablets, and creator tools through four official open standards and OS-level speech hooks.

> **Notice:** Provided AS IS under Apache-2.0 without warranty. Not a medical device and makes no clinical promises.

| Interop Path | Target Apps / Devices | Current Status |
|---|---|---|
| **1. Open Board Format (`.obz` / `.obf`)** | Cboard, CoughDrop, AsTeRICS Grid, any OBF importer | **Verified & Tested (`ovb export-obz`)** |
| **2. OpenAI-Compatible Local HTTP + SSML API** | Any desktop/web AAC app, browser, NVDA bridge, audiobook tools | **Verified & Tested (`POST /v1/audio/speech`, `POST /api/audiobook`)** |
| **3. Android System `TextToSpeechService`** | **NovaChat (`Synthesizer -> Android`)** and all Android AAC apps | **Starter Kotlin Source Template** (`bridges/android_tts_service/OpenVoiceBankTtsService.kt`, needs Android Studio APK build) |
| **4. iOS `AVSpeechSynthesisProviderAudioUnit` (iOS 16+)** | **TouchChat**, LAMP Words for Life, Proloquo2Go, iOS VoiceOver | **Starter Swift Source Template** (`bridges/ios_avspeech_provider/OpenVoiceBankAudioUnit.swift`, needs Xcode build on macOS) |

## How Android / NovaChat Connects With Zero Proprietary SDK

1. Build and install the Apache-2.0 Android `TextToSpeechService` wrapper pointing to your local Open Voice Bank server on home Wi-Fi (or future on-device quantized Qwen3-TTS-0.6B).
2. On Android: **Settings > System / Accessibility > Text-to-speech output > Preferred Engine > Open Voice Bank**.
3. Inside NovaChat: **Menu > Application Settings > Speech Output > Voice > Synthesizer > Android**.

## How iOS / TouchChat Connects With Zero Proprietary SDK

1. Apple's official `AVSpeechSynthesisProviderAudioUnit` framework (iOS 16+) exposes third-party speech synthesizers system-wide via `AVSpeechSynthesizer`.
2. Build the Swift Audio Unit extension template (`bridges/ios_avspeech_provider/OpenVoiceBankAudioUnit.swift`) in Xcode inside a minimal iOS companion app.
3. Inside TouchChat (or any iOS AAC app reading system voices): **Menu > Settings > Speech > Voice** and select **Open Voice Bank (Local)**.

## 100% Offline Board Export (Zero Server Needed)

Export any CSV communication board directly into an `.obz` Open Board Format bundle with unclipped MP3/WAV clips embedded inside:

```bash
ovb export-board --bank ./my_voice_bank --csv examples/sample_aac_board.csv --out-dir ./my_board
ovb export-obz --board-manifest ./my_board/board_manifest.json --out ./my_board.obz
```
