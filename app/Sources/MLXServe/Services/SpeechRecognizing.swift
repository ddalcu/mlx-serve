import Foundation
import AVFoundation
@preconcurrency import AVFAudio

/// Speech-to-text for voice mode and dictation, on our own server: an energy VAD cuts the mic into utterances
/// (silence ends one), and each utterance is transcribed by Qwen3-ASR (`VoiceASR`). Publishes a 0…1 mic `level` for
/// the orb. The controller depends only on this protocol so it can be faked in tests.
@MainActor
protocol SpeechRecognizing: AnyObject {
    var level: Float { get }
    var silenceTimeout: TimeInterval { get set }

    var onSpeechStarted: (() -> Void)? { get set }
    var onFinalTranscript: ((String) -> Void)? { get set }
    /// The mic heard sound but the speech model found no words in it (a cough, a door).
    var onUnrecognizedSpeech: (() -> Void)? { get set }
    var onError: ((String) -> Void)? { get set }

    /// Request microphone permission. Safe to call repeatedly.
    func requestAuthorization() async -> Bool
    /// What voice needs, read before opening the mic (prompting for the mic if undecided). A protocol requirement so
    /// the concrete recognizer's override is dynamically dispatched; fakes fall back to the extension default.
    func preflight() async -> VoicePreflight.Snapshot
    /// Open the mic and begin listening. A mic that cannot open is reported through `onError`, maybe after this returns.
    func start()
    /// Stop the mic; a transcription still in flight is dropped.
    func stop()
    /// The audio of the utterance `onFinalTranscript` just finalized, 16 kHz mono (native voice sends it).
    var utterancePCM: [Float] { get }
    /// false: the utterance is the turn as it is (a model that hears it), finalized with no transcript.
    var wantsWords: (() -> Bool)? { get set }
}

extension SpeechRecognizing {
    var utterancePCM: [Float] { [] }
    func preflight() async -> VoicePreflight.Snapshot {
        VoicePreflight.Snapshot(micAuthorized: await requestAuthorization(), asrReady: true)
    }
}

@MainActor
func makeSpeechRecognizer() -> any SpeechRecognizing {
    ServerSpeechRecognizer()
}

/// `SpeechRecognizing` over the mic's input tap: RMS metering, the adaptive VAD, and one `VoiceASR` request per
/// utterance.
@MainActor
final class ServerSpeechRecognizer: SpeechRecognizing {
    /// Opening and closing the mic block for tenths of a second: `engine` and `tapped` are used on `audio` only, in order.
    private let audio = DispatchQueue(label: "mlx-serve.microphone", qos: .userInitiated)
    private let engine = AVAudioEngine()
    nonisolated(unsafe) private var tapped = false

    private(set) var level: Float = 0
    private(set) var utterancePCM: [Float] = []

    var onSpeechStarted: (() -> Void)?
    var onFinalTranscript: ((String) -> Void)?
    var onUnrecognizedSpeech: (() -> Void)?
    var onError: ((String) -> Void)?
    var wantsWords: (() -> Bool)?

    /// Quiet-room speech bar (absolute RMS). The EFFECTIVE threshold is `VoiceActivity.speechThreshold` — this floored
    /// value scaled above the tracked ambient level, so fan/AC noise reads as silence.
    var voiceThreshold: Float = VoiceActivity.minSpeechThreshold
    /// Silence this long after speech ends an utterance.
    var silenceTimeout = ServerOptions.defaultVoiceSilenceTimeout
    /// The longest utterance: past it the turn ends even mid-speech.
    var maxUtterance: TimeInterval = 30
    /// With no words asked for, an utterance needs this much speech-level audio to be a turn: a cough or a door is
    /// shorter, and there is no transcript to tell it from words.
    static let minVoicedSeconds: TimeInterval = 0.3
    private var voicedSeconds: TimeInterval = 0

    private let transcribe: @MainActor ([Float]) async -> String?
    var sessionModel: String?
    private let ready: @MainActor () -> Bool
    private var speaking = false
    private var speechStartedAt = Date()
    private var lastVoiceAt = Date()
    private var silenceTimer: Timer?
    private var ambient = AmbientFloor()
    private var utterance = UtteranceAudio()
    /// An utterance is with the speech model; the mic's VAD waits for its words.
    private var transcribing = false
    /// Bumped by `stop()`: a transcript, sound or mic error arriving after it belongs to a session that is gone.
    private(set) var generation = 0

    init(transcribe: (@MainActor ([Float]) async -> String?)? = nil, ready: (@MainActor () -> Bool)? = nil) {
        self.transcribe = transcribe ?? { await VoiceASR.transcribe($0) }
        self.ready = ready ?? { VoiceASR.ready }
    }

    func requestAuthorization() async -> Bool { await AudioRecorder.requestPermission() }

    func preflight() async -> VoicePreflight.Snapshot {
        VoicePreflight.Snapshot(micAuthorized: await AudioRecorder.requestPermission(),
                                asrReady: VoicePreflight.asrReady(wantsWords: wantsWords?() ?? true,
                                    onDisk: sessionModel.map { FileManager.default.fileExists(atPath: $0) } ?? ready()))
    }

    /// Returns before the mic is open; a mic that cannot open is reported through `onError`.
    func start() {
        // Idempotent: `AVAudioEngine` raises (and aborts the app) if a second tap is installed on a bus that already
        // has one, so a stray double-`start()` must never reach `installTap` with the old tap in place.
        stop()

        lastVoiceAt = Date()
        ambient = AmbientFloor()
        utterance = UtteranceAudio()

        let gen = generation
        audio.async {
            do { try self.openMic(gen) } catch {
                let message = error.localizedDescription
                DispatchQueue.main.async { self.micFailed(message, generation: gen) }
            }
        }

        silenceTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.checkSilence(at: Date()) }
        }
    }

    func stop() {
        generation += 1
        transcribing = false
        silenceTimer?.invalidate(); silenceTimer = nil
        speaking = false
        level = 0
        audio.async { self.closeMic() }
    }

    nonisolated private func openMic(_ gen: Int) throws {
        let input = engine.inputNode
        let format = input.inputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw NSError(domain: "SpeechRecognizer", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "No usable audio input device."])
        }
        input.installTap(onBus: 0, bufferSize: 4096, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            let rms = Self.rms(of: buffer)
            let heard = Self.mono16k(buffer)
            let seconds = Double(buffer.frameLength) / buffer.format.sampleRate
            DispatchQueue.main.async {
                guard gen == self.generation else { return }
                self.noteAudio(heard, rms: rms, seconds: seconds, at: Date())
            }
        }
        tapped = true
        engine.prepare()
        try engine.start()
    }

    /// Asking an unused engine for its input node builds the audio unit, so a mic that never opened is left alone.
    nonisolated private func closeMic() {
        guard tapped else { return }
        tapped = false
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }

    func micFailed(_ message: String, generation gen: Int) {
        guard gen == generation else { return }
        stop()
        onError?(message)
    }

    // MARK: VAD + endpointing (main actor)

    func noteAudio(_ pcm: [Float], rms: Float, seconds: TimeInterval, at now: Date) {
        utterance.append(pcm)
        level = min(1, rms * 6)
        let floor = ambient.ingest(rms)
        guard !transcribing, rms > VoiceActivity.speechThreshold(floor: floor, minThreshold: voiceThreshold) else { return }
        lastVoiceAt = now
        if !speaking {
            speaking = true
            speechStartedAt = lastVoiceAt
            voicedSeconds = 0
            utterance.markSpeechStart()
            onSpeechStarted?()
        }
        voicedSeconds += seconds
    }

    func checkSilence(at now: Date) {
        guard speaking else { return }
        guard VoiceActivity.shouldFinalize(silenceElapsed: now.timeIntervalSince(lastVoiceAt), silenceTimeout: silenceTimeout,
                                           speechElapsed: now.timeIntervalSince(speechStartedAt), maxUtterance: maxUtterance)
        else { return }
        speaking = false
        let pcm = utterance.take()
        if wantsWords?() == false {
            guard voicedSeconds >= Self.minVoicedSeconds else { onUnrecognizedSpeech?(); return }
            utterancePCM = pcm
            onFinalTranscript?("")
            return
        }
        transcribing = true
        let gen = generation
        Task { [weak self, transcribe, sessionModel] in
            let text: String?
            if let sessionModel { text = await VoiceASR.transcribe(pcm, using: sessionModel) }
            else { text = await transcribe(pcm) }
            guard let self, gen == self.generation else { return }
            self.transcribing = false
            if let text {
                self.utterancePCM = pcm
                self.onFinalTranscript?(text)
            } else {
                self.onUnrecognizedSpeech?()
            }
        }
    }

    nonisolated static func mono16k(_ buffer: AVAudioPCMBuffer) -> [Float] {
        guard let ch = buffer.floatChannelData, buffer.frameLength > 0 else { return [] }
        let n = Int(buffer.frameLength)
        let channels = (0..<Int(buffer.format.channelCount)).map { Array(UnsafeBufferPointer(start: ch[$0], count: n)) }
        return UtteranceAudio.downmix16k(channels: channels, sampleRate: buffer.format.sampleRate)
    }

    nonisolated static func rms(of buffer: AVAudioPCMBuffer) -> Float {
        guard let ch = buffer.floatChannelData, buffer.frameLength > 0 else { return 0 }
        let n = Int(buffer.frameLength)
        var sum: Float = 0
        for i in 0..<n { let s = ch[0][i]; sum += s * s }
        return (sum / Float(n)).squareRoot()
    }
}
