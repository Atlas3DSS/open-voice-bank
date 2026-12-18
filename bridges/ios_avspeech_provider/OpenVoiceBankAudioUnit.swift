// Open Voice Bank — Starter iOS AVSpeechSynthesisProviderAudioUnit Bridge (Apache-2.0)
//
// STATUS: Starter source template (requires building in Xcode on macOS for iOS 16+).
// Provided AS IS without warranty; not a medical device.
//
// WHY THIS WORKS WITH TOUCHCHAT, LAMP WORDS FOR LIFE, PROLOQUO2GO, AND ALL iOS AAC APPS:
//   Apple's official AVSpeechSynthesisProviderAudioUnit (iOS 16+) registers custom
//   voices system-wide with AVSpeechSynthesizer. Once bundled inside an iOS companion
//   app, TouchChat (Settings > Speech > Voice) and other iOS AAC apps automatically see
//   the registered voice without needing any proprietary vendor SDK.

import AVFoundation
import Foundation

@available(iOS 16.0, macOS 13.0, *)
public final class OpenVoiceBankAudioUnit: AVSpeechSynthesisProviderAudioUnit {
    private var outputBus: AUAudioUnitBus!
    private var _outputBusses: AUAudioUnitBusArray!
    private var pcmBuffer: [Float] = []
    private var readCursor: Int = 0
    private let bufferLock = NSLock()

    // Point this to your local Open Voice Bank server on LAN/localhost (zero cloud fees).
    // Future on-device milestone: replace HTTP call with CoreML / MLX Qwen3-TTS-0.6B inference.
    public var serverBaseURL: URL = URL(string: "http://127.0.0.1:8788")!

    public override init(
        componentDescription: AudioComponentDescription,
        options: AudioComponentInstantiationOptions = []
    ) throws {
        try super.init(componentDescription: componentDescription, options: options)
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 24000.0,
            channels: 1,
            interleaved: false
        )!
        outputBus = try AUAudioUnitBus(format: format)
        _outputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outputBus])
    }

    public override var outputBusses: AUAudioUnitBusArray { _outputBusses }

    public override var speechVoices: [AVSpeechSynthesisProviderVoice] {
        get {
            [
                AVSpeechSynthesisProviderVoice(
                    name: "Open Voice Bank (Local)",
                    identifier: "org.atlas3dss.openvoicebank.local",
                    primaryLanguages: ["en-US", "en-AU", "en-GB"],
                    supportedLanguages: ["en-US", "en-AU", "en-GB"]
                )
            ]
        }
        set { /* managed locally */ }
    }

    public override func synthesizeSpeechRequest(_ speechRequest: AVSpeechSynthesisProviderRequest) {
        let ssml = speechRequest.ssmlRepresentation
        let endpoint = serverBaseURL.appendingPathComponent("v1/audio/speech")
        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = ["input": ssml, "ssml": true, "emotion": "warm", "response_format": "wav"]
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)

        URLSession.shared.dataTask(with: req) { [weak self] data, _, _ in
            guard let self = self, let wav = data, wav.count > 44 else { return }
            // Decode 24 kHz mono PCM16 WAV payload (after 44-byte RIFF header) to Float32
            let sampleCount = (wav.count - 44) / 2
            var floats = [Float](repeating: 0.0, count: sampleCount)
            wav.withUnsafeBytes { raw in
                let ptr = raw.baseAddress!.advanced(by: 44).assumingMemoryBound(to: Int16.self)
                for i in 0..<sampleCount {
                    floats[i] = Float(Int16(littleEndian: ptr[i])) / 32768.0
                }
            }
            self.bufferLock.lock()
            self.pcmBuffer = floats
            self.readCursor = 0
            self.bufferLock.unlock()
        }.resume()
    }

    public override func cancelSpeechRequest() {
        bufferLock.lock()
        pcmBuffer.removeAll()
        readCursor = 0
        bufferLock.unlock()
    }

    public override var internalRenderBlock: AUInternalRenderBlock {
        return { [weak self] actionFlags, _, frameCount, _, outputData, _, _ in
            guard let self = self else { return noErr }
            let abl = UnsafeMutableAudioBufferListPointer(outputData)
            guard let outPtr = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }

            self.bufferLock.lock()
            let remaining = self.pcmBuffer.count - self.readCursor
            let toCopy = min(Int(frameCount), max(0, remaining))
            if toCopy > 0 {
                for i in 0..<toCopy {
                    outPtr[i] = self.pcmBuffer[self.readCursor + i]
                }
                self.readCursor += toCopy
            }
            if toCopy < Int(frameCount) {
                for i in toCopy..<Int(frameCount) { outPtr[i] = 0.0 }
                if self.readCursor >= self.pcmBuffer.count && !self.pcmBuffer.isEmpty {
                    actionFlags.pointee = .offlineUnitRenderAction_Complete
                }
            }
            self.bufferLock.unlock()
            return noErr
        }
    }
}
