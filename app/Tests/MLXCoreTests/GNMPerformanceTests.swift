import AppKit
import AVFoundation
import Metal
import simd
import XCTest
@testable import MLXCore

final class GNMPerformanceTests: XCTestCase {
    func testSpeechFollowsPlaybackAndReleases() {
        let silence = SpeechCue(text: "Hello!", progress: 0.5, level: 0)
        let speech = SpeechCue(text: "Wow!", progress: 0.5, level: 0.8)
        var motion = GNMVoiceMotion()
        XCTAssertEqual(motion.step(time: 0, cue: silence).opening, 0)
        for i in 1...5 { _ = motion.step(time: Double(i)/30, cue: speech) }
        let active = motion.step(time: 0.2, cue: speech)
        XCTAssertGreaterThan(active.opening, 0.2)
        XCTAssertGreaterThan(active.round, 0.1)
        XCTAssertEqual(active.mood, .surprise)
        for i in 7...25 { _ = motion.step(time: Double(i)/30, cue: nil) }
        XCTAssertLessThan(motion.step(time: 0.9, cue: nil).opening, 0.01)
    }

    func testHairIsAttachedAndSettles() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Requires Metal")
        }
        let library = try device.makeLibrary(source: "#include <metal_stdlib>\nusing namespace metal;\n" + GNMHair.shader, options: nil)
        let hair = try GNMHair(device: device, library: library, scalp: [])
        func sample(_ skull: simd_float4x4, _ frame: Int) throws -> [SIMD3<Float>] {
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            try hair.advance(command, skull: skull, neck: matrix_identity_float4x4, time: Double(frame)/30)
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            let points = hair.positions.contents().assumingMemoryBound(to: SIMD3<Float>.self)
            return Array(UnsafeBufferPointer(start: points, count: hair.positions.length / 16))
        }
        let still = try sample(matrix_identity_float4x4, 0)
        let turn = simd_float4x4(simd_quatf(angle: 0.28, axis: SIMD3(0,1,0)))
        let moving = try sample(turn, 1)
        let rigid = turn * SIMD4(still[0],1)
        XCTAssertLessThan(simd_distance(SIMD4(moving[0],1), rigid), 0.0001)
        var late = moving
        for i in 2...100 { late = try sample(turn, i) }
        let end = try sample(turn, 101)
        XCTAssertGreaterThan(simd_distance(moving.last!, end.last!), 0.002)
        XCTAssertLessThan(simd_distance(late.last!, end.last!), 0.001)
        XCTAssertTrue(end.allSatisfy { simd_length($0) < 0.6 })
        let reset = try sample(matrix_identity_float4x4, 0)
        XCTAssertEqual(reset, still)
        for frame in 1...10 {
            let settled = try sample(matrix_identity_float4x4, frame)
            let drift = zip(still, settled).map { simd_distance($0, $1) }.max()!
            XCTAssertLessThan(drift, 0.05, "Stationary locks cannot spring out on the first few frames")
        }
    }

    func testDoubleSidedHair() throws {
        guard let dir = ProcessInfo.processInfo.environment["GNM_SET_OUTPUT"] else { throw XCTSkip("Needs a long-hair GLB") }
        let url = URL(fileURLWithPath: dir).appendingPathComponent("avatar.glb")
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("Missing local GLB") }
        let scene = try XCTUnwrap(GLBMeshLoader.loadScene(url: url))
        let material = try XCTUnwrap(scene.rootNode.childNodes.last?.geometry?.firstMaterial)
        XCTAssertTrue(material.isDoubleSided)
        XCTAssertNotNil(material.diffuse.contents as? NSImage)
    }

    func testUltra() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["GNM_ULTRA"], let output = env["GNM_SET_OUTPUT"] else { throw XCTSkip("Needs 16 local references") }
        let folder = URL(fileURLWithPath: path)
        let dir = URL(fileURLWithPath: output)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fit = try await GNMReconstruction.load(GNMViewCount.ultra.files(in: folder), hair: .long) { _ in }
        let renderer = fit.renderer
        if let tint = env["GNM_TINT"] { renderer.style.color = try XCTUnwrap(GNMHairColor(rawValue: tint)) }
        XCTAssertEqual(renderer.viewCount, 16)
        let neutral = fit.row
        let url = dir.appendingPathComponent("avatar.glb")
        try renderer.glb(row: neutral).write(to: url)
        let scene = try XCTUnwrap(GLBMeshLoader.loadScene(url: url))
        XCTAssertEqual(scene.rootNode.childNodes.filter { $0.geometry != nil }.count, 2)
        XCTAssertEqual(scene.rootNode.childNodes.last?.geometry?.firstMaterial?.isDoubleSided, true)
        var gaps = [GNMAngle:Float]()
        for a in [GNMAngle.front, .open, .smile, .wide, .round, .laugh, .angry, .sad, .surprise, .blink] {
            var row = neutral
            fit.head.apply(a, weight: 1, to: &row)
            let points = fit.head.pose(row)
            let gap = points[12282].y - points[12280].y
            gaps[a] = gap
            print("lip gap", a.rawValue, gap * 1000)
            let image = try renderer.snapshot(row: row)
            let png = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
            try png.write(to: dir.appendingPathComponent(a.rawValue + ".png"))
        }
        XCTAssertGreaterThan(gaps[.open]!, gaps[.front]! + 0.005)
        XCTAssertGreaterThan(gaps[.smile]!, gaps[.front]! + 0.001)
        if let audio = env["GNM_SPEECH_WAV"], let text = env["GNM_SPEECH_TEXT"] {
            try performance(fit, renderer, URL(fileURLWithPath: audio), text, dir)
        }
        let smile = try await GNMReconstruction.load([folder.appendingPathComponent("smile.png")], hair: .original) { _ in }
        XCTAssertTrue(smile.head.hasOpenMouth)
        var relaxed = smile.row
        smile.head.relaxMouth(&relaxed)
        let resting = smile.head.pose(relaxed)
        XCTAssertLessThan(resting[12282].y - resting[12280].y, 0.001)
        let single = smile.renderer
        for (name, row) in [("original", smile.row), ("relaxed",relaxed)] {
            let rendered = try single.snapshot(row: row)
            let png = try XCTUnwrap(NSBitmapImageRep(cgImage: rendered).representation(using: .png, properties: [:]))
            try png.write(to: dir.appendingPathComponent(name + ".png"))
        }
    }

    // A spoken WAV exercises the same face driver at fixed render timestamps.
    private func performance(_ fit: GNMReconstruction, _ renderer: GNMStellaRenderer,
                             _ url: URL, _ text: String, _ dir: URL) throws {
        let audio = try AVAudioFile(forReading: url)
        let format = audio.processingFormat
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.length)))
        try audio.read(into: buffer)
        let values = try XCTUnwrap(buffer.floatChannelData?[0])
        let n = Int(buffer.frameLength)
        let samples = Int(format.sampleRate / 30)
        var motion = GNMVoiceMotion()
        var peak: Float = 0
        for i in 0..<(n/samples+32) {
            let t = Double(i)/30
            let start = (i-12) * samples
            var cue: SpeechCue?
            if start >= 0 && start < n {
                var power: Float = 0
                for k in start..<min(n,start+samples) { power += values[k]*values[k] }
                let db = 10 * log10(max(1e-9,power / Float(samples)))
                cue = SpeechCue(text: text, progress: Float(start)/Float(n), level: max(0,min(1,(db+47)/34)))
            }
            let face = motion.step(time: t, cue: cue)
            peak = max(peak,face.opening)
            var row = fit.row
            face.animate(fit.head, row: &row)
            func turn(_ a: Float, _ b: Float) -> Float { simd_smoothstep(a, b, Float(t)) }
            let yaw = 0.65 * turn(1.4, 3.0) - 1.3 * turn(3.4, 4.9) + 0.65 * turn(5.2, 6.7)
            row[1] += 0.15 * yaw
            row[4] += 0.85 * yaw
            row[3] += 0.036 * sin(Float(t) * 3.7)
            try autoreleasepool {
                let image = try renderer.snapshot(row: row, time: t)
                let bytes = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.98]))
                try bytes.write(to: dir.appendingPathComponent(String(format: "speech-%04d.jpg",i)))
            }
        }
        XCTAssertGreaterThan(peak, 0.1)
    }
}
