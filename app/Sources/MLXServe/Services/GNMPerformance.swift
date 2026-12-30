import Foundation
import simd

/// Amplitude and position at the speaker, independent of when the sentence was queued.
struct SpeechCue {
    let text: String
    let progress: Float
    let level: Float
}

struct GNMVoiceMotion {
    struct Frame {
        var opening: Float = 0
        var round: Float = 0
        var wide: Float = 0
        var tongue: Float = 0
        var glance: Float = 0
        var mood = GNMAngle.front
        var intensity: Float = 0
        var blink: Float = 0
        var tilt: Float = 0
        var turn: Float = 0

        func animate(_ head: GNMHead, row: inout [Float]) {
            head.relaxMouth(&row)
            // A surprised brow should not hold the jaw open between words.
            let lips = Array(row[211..<393])
            head.apply(mood, weight: intensity * (1-blink), to: &row)
            let articulation = min(1,opening + round + wide)
            for i in lips.indices {
                row[211+i] = lips[i] + (row[211+i] - lips[i]) * articulation * 0.38
            }
            head.apply(.open, weight: opening, to: &row)
            head.apply(.round, weight: round, to: &row)
            head.apply(.wide, weight: wide, to: &row)
            head.apply(.blink, weight: blink, to: &row)
            head.articulateTongue(tongue, row: &row)
            row[7] += glance
            row[3] += tilt
            row[4] += turn
        }
    }

    private var frame = Frame()
    private var last: Double?
    private var sentence = ""
    private var letters: [Character] = []
    private var mood = GNMAngle.front

    mutating func step(time: Double, cue: SpeechCue?) -> Frame {
        let dt = Float(min(0.1, max(0, time - (last ?? time - 0.033))))
        last = time
        let level = min(1, max(0, cue?.level ?? 0))
        if let cue, sentence != cue.text {
            sentence = cue.text
            let text = sentence.lowercased()
            letters = Array(text)
            let words = Set(text.split { !$0.isLetter }.map(String.init))
            if !words.isDisjoint(with: ["sorry","sad","lost","unfortunately"]) { mood = .sad }
            else if !words.isDisjoint(with: ["wow","amazing","surprise","incredible"]) || text.hasSuffix("?") { mood = .surprise }
            else if !words.isDisjoint(with: ["angry","furious","unacceptable"]) { mood = .angry }
            else if !words.isDisjoint(with: ["haha","hilarious","laugh"]) { mood = .laugh }
            else if text.hasSuffix("!") || !words.isDisjoint(with: ["happy","love","glad","thank","thanks","great"]) { mood = .smile }
            else { mood = .front }
        }
        let offset = max(0, Int((cue?.progress ?? 0) * Float(letters.count)))
        let ch = letters.isEmpty ? Character(" ") : letters[min(letters.count-1, offset)]
        let rounded = "ouw".contains(ch), stretched = "eiy".contains(ch)
        let closed = "mbp".contains(ch)
        let alpha = 1 - exp(-dt * 29)
        let contact = "tdlnsz".contains(ch)
        let open = level * (closed ? 0 : contact ? 0.14 : rounded ? 0.27 : stretched ? 0.19 : 0.37)
        frame.tongue += ((contact ? level : 0) - frame.tongue) * alpha
        frame.opening += (open - frame.opening) * alpha
        frame.round += ((rounded ? level * 0.76 : 0) - frame.round) * alpha
        frame.wide += ((stretched ? level * 0.50 : 0) - frame.wide) * alpha
        if mood != frame.mood && frame.intensity < 0.04 { frame.mood = mood }
        let target: Float = cue == nil || mood != frame.mood ? 0 : (mood == .laugh ? 0.21 : 0.32) * (0.26+0.74*level)
        frame.intensity += (target - frame.intensity) * (1 - exp(-dt * 9))
        let t = Float(time.truncatingRemainder(dividingBy: 60))
        let phase = abs((t + 0.2 * sin(t * 1.7)).truncatingRemainder(dividingBy: 3.75) - 2.1)
        frame.blink = 1 - simd_smoothstep(0.018, 0.115, phase)
        let shift = simd_smoothstep(Float(0.65),0.74,phase) - simd_smoothstep(Float(1.17),1.26,phase)
        frame.glance = 0.039 * shift + 0.011 * sin(2.8*t)
        frame.tilt = 0.012 * sin(2.1*t) + 0.033 * frame.opening
        frame.turn = 0.036 * sin(1.36*t) + 0.019 * sin(2.7*t)
        return frame
    }
}
