import AppKit
import Metal
import simd
import XCTest
@testable import MLXCore

final class GNMAnatomyTests: XCTestCase {
    func testFacePartsAndTongue() throws {
        guard FileManager.default.fileExists(atPath: GNMHead.folder.appendingPathComponent("gnm.bin").path) else {
            throw XCTSkip("Needs the local GNM rig")
        }
        let head = try GNMHead.load()
        let anchors = GNMSurfaceDetail.anchors(head)
        XCTAssertTrue(anchors.allSatisfy { max($0.x,$0.y,$0.z) < 12466 })
        for kind: UInt16 in 0...3 {
            XCTAssertGreaterThan(anchors.filter { $0.w == kind }.count, 100)
        }
        var counts = [GNMPart: Int]()
        for i in 0..<GNMHead.count { counts[GNMPart(i),default: 0] += 1 }
        XCTAssertEqual(counts[.leftEye],385)
        XCTAssertEqual(counts[.rightEye],385)
        XCTAssertEqual(counts[.leftCornea],386)
        XCTAssertEqual(counts[.rightCornea],386)
        XCTAssertEqual(counts[.upperTeeth],1440)
        XCTAssertEqual(counts[.lowerTeeth],1440)
        XCTAssertEqual(counts[.tongue],933)
        XCTAssertTrue(GNMHead.isEar(2357) && GNMHead.isEar(8485))
        for i in stride(from: 0, to: head.triangles.count, by: 3) {
            let ids = head.triangles[i...i+2]
            XCTAssertTrue(ids.allSatisfy { GNMPart(Int($0)) == GNMPart(Int(ids.first!)) })
        }
        var row = [Float](repeating: 0,count: GNMHead.poseSize)
        let a = head.pose(row)
        head.articulateTongue(1, row: &row)
        let b = head.pose(row)
        let travel = zip(a,b).enumerated().filter { GNMPart($0.offset) == .tongue }
            .map { simd_distance($0.element.0,$0.element.1) }
        XCTAssertGreaterThan(travel.max() ?? 0, 0.001)
        XCTAssertLessThan(simd_distance(a[1034],b[1034]),0.00001)
        XCTAssertLessThan(simd_distance(a[16297],b[16297]),0.00001)
    }

    func testSpeechClosesBilabials() {
        var driver = GNMVoiceMotion()
        var face = GNMVoiceMotion.Frame()
        for i in 0...6 {
            face = driver.step(time: Double(i)/30, cue: SpeechCue(text: "mom!", progress: 0, level: 0.8))
        }
        XCTAssertLessThan(face.opening, 0.01)
    }

    func testRimRegistration() async throws {
        guard let path = ProcessInfo.processInfo.environment["GNM_FACE_SET"] else { throw XCTSkip("Needs a portrait") }
        let file = URL(fileURLWithPath: path).appendingPathComponent("front.png")
        let fit = try await GNMReconstruction.load([file], hair: .original) { _ in }
        let portrait = fit.renderer.portrait
        let row = [Float](repeating:0,count:11) + portrait.expression
        let points = fit.head.pose(row,camera:portrait.rotations)
        let w = Float(portrait.source.width), h = Float(portrait.source.height)
        func pixel(_ i: Int) -> SIMD2<Float> {
            let p = points[i] + portrait.translation
            return SIMD2(p.x,p.y) * (hypot(w,h)*0.8660254 / p.z) + SIMD2(w,h)*0.5
        }
        // Measured y positions of the central eyelid apertures in the portrait fixture.
        XCTAssertEqual((pixel(1034).y+pixel(1022).y)*0.5, 425, accuracy:4)
        XCTAssertEqual((pixel(7162).y+pixel(7150).y)*0.5, 431, accuracy:4)
    }

    func testPortraitSurfaces() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["GNM_FACE_SET"], let output = env["GNM_ANATOMY"] else {
            throw XCTSkip("Needs a clean Ultra view set")
        }
        let dir = URL(fileURLWithPath: output)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let files = try GNMViewCount.ultra.files(in: URL(fileURLWithPath: path))
        let fit = try await GNMReconstruction.load(files, hair: .long) { _ in }
        let renderer = fit.renderer
        let head = fit.head
        let front = fit.row
        var time = 0.0
        func save(_ name: String, _ row: [Float], _ turn: Float = 0) throws {
            time += 1
            let image = try renderer.snapshot(row: row, turn: turn, time: time)
            let png = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
            try png.write(to: dir.appendingPathComponent(name+".png"))
        }
        for pose in [GNMAngle.front,.open,.smile,.blink,.round,.wide,.laugh] {
            var row = front
            head.apply(pose, weight: 1, to: &row)
            try save(pose.rawValue,row)
            if pose == .round || pose == .wide {
                let activation = head.activation(zip(row,front).map(-))
                XCTAssertEqual(activation.x, Float(GNMViewCount.ultra.angles.firstIndex(of: pose)! - 1))
                XCTAssertEqual(activation.y,1,accuracy:0.001)
            }
        }
        var speech = front
        head.apply(.open, weight: 0.34, to: &speech)
        head.apply(.surprise, weight: 0.37, to: &speech)
        try save("speech",speech)
        try save("speech45",speech,0.76)
        var glance = front
        glance[7] += 0.29
        try save("glance",glance)
        var shut = speech
        head.apply(.blink, weight: 1, to: &shut)
        try save("both",shut)
        var wink = speech
        wink[9] += 1
        try save("wink",wink)
        try save("profile",front,1.55)
        // Speaking while blinking must not switch the mouth texture to closed lips.
        let before = head.activation(zip(speech,front).map(-))
        let after = head.activation(zip(shut,front).map(-))
        XCTAssertGreaterThan(before.y,0.05)
        XCTAssertEqual(before.x,after.x)
        XCTAssertEqual(before.y,after.y,accuracy:0.01)
    }
}
