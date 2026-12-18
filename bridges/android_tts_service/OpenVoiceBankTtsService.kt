// Open Voice Bank — Starter Android TextToSpeechService Bridge (Apache-2.0)
//
// STATUS: Starter source template (requires building in Android Studio / Gradle).
// Provided AS IS without warranty; not a medical device.
//
// WHY THIS WORKS WITH NOVACHAT (CHAT SOFTWARE) AND ALL ANDROID AAC APPS:
//   NovaChat supports selecting Android's system TTS engine:
//     1. Android Settings > Accessibility / System > Text-to-speech output > Open Voice Bank
//     2. NovaChat > Menu > Application Settings > Speech Output > Voice > Synthesizer > Android
//   Zero proprietary SDK required; 100% open Android TextToSpeechService API.

package org.atlas3dss.openvoicebank.tts

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

class OpenVoiceBankTtsService : TextToSpeechService() {

    // Configure to point at your local Open Voice Bank server on LAN/Wi-Fi.
    // Future on-device milestone: swap HTTP call for quantized on-device Qwen3-TTS-0.6B.
    private val serverEndpoint: String
        get() = getSharedPreferences("ovb_prefs", MODE_PRIVATE)
            .getString("server_url", "http://127.0.0.1:8788/v1/audio/speech")
            ?: "http://127.0.0.1:8788/v1/audio/speech"

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        return TextToSpeech.LANG_COUNTRY_AVAILABLE
    }

    override fun onGetLanguage(): Array<String> = arrayOf("eng", "USA", "")

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        return TextToSpeech.LANG_COUNTRY_AVAILABLE
    }

    override fun onStop() {
        // Handled per synthesis callback lifecycle
    }

    override fun onSynthesizeText(request: SynthesisRequest, callback: SynthesisCallback) {
        val text = request.charSequenceText?.toString()?.trim().orEmpty()
        if (text.isEmpty()) {
            callback.done()
            return
        }
        try {
            val payload = JSONObject().apply {
                put("input", text)
                put("emotion", "warm")
                put("response_format", "wav")
            }.toString()

            val conn = (URL(serverEndpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 5000
                readTimeout = 30000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            conn.outputStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode != 200) {
                callback.error()
                return
            }
            val wavBytes = conn.inputStream.use { input ->
                val out = ByteArrayOutputStream()
                input.copyTo(out)
                out.toByteArray()
            }
            if (wavBytes.size <= 44) {
                callback.error()
                return
            }
            // Stream 24 kHz mono PCM16 directly to Android TTS / NovaChat
            callback.start(24000, AudioFormat.ENCODING_PCM_16BIT, 1)
            val maxChunk = callback.maxBufferSize.coerceAtLeast(4096)
            var offset = 44
            while (offset < wavBytes.size) {
                val len = minOf(maxChunk, wavBytes.size - offset)
                callback.audioAvailable(wavBytes, offset, len)
                offset += len
            }
            callback.done()
        } catch (_: Exception) {
            callback.error()
        }
    }
}
