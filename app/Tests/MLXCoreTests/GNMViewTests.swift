import AppKit
import Metal
import SceneKit
import XCTest
@testable import MLXCore

final class GNMViewTests: XCTestCase {
    func testLongHairCleanBase() throws {
        for angle in GNMViewCount.ultra.angles {
            let request = try angle.request(model: .qwenImage21Turbo_8bit, lanModel: nil, master: "/portrait.png", hair: .long)
            XCTAssertTrue(request.prompt.lowercased().contains("bald"), angle.rawValue)
            XCTAssertEqual(request.initImagePath, "/portrait.png")
        }
        let short = try GNMAngle.front.request(model: .qwenImage21Turbo_8bit, lanModel: nil, master: "/portrait.png", hair: .short)
        XCTAssertTrue(short.prompt.lowercased().contains("bald"))
    }

    func testOneMasterForAllViews() throws {
        XCTAssertEqual(GNMViewCount.one.angles, [.front])
        XCTAssertEqual(GNMViewCount.three.angles, [.front, .l45, .r45])
        XCTAssertEqual(Set(GNMViewCount.seven.angles).count, 7)
        let all = try XCTUnwrap(GNMViewCount(rawValue: 16))
        XCTAssertEqual(Array(all.angles.prefix(7)), GNMViewCount.seven.angles)
        XCTAssertEqual(Set(all.angles.suffix(9).map(\.rawValue)),
                       ["smile","open","round","wide","blink","laugh","angry","surprise","sad"])
        for angle in all.angles.dropFirst() {
            let req = try angle.request(model: .qwenImage21Turbo_8bit, lanModel: nil, master: "/anchor.png")
            XCTAssertEqual(req.initImagePath, "/anchor.png")
            XCTAssertTrue(req.editMode)
            XCTAssertFalse(req.prompt.isEmpty)
        }
        XCTAssertThrowsError(try GNMAngle.back.request(model: .mossImageSFT_8bit, lanModel: nil, master: "/anchor.png"))
    }

    @MainActor
    func testGenerateSet() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let port = env["GNM_IMAGE_PORT"].flatMap(UInt16.init), let directory = env["GNM_IMAGE_MODEL"],
              let input = env["GNM_MASTER"], let output = env["GNM_SET"] else { throw XCTSkip("Needs a local reference editor") }
        let server = ServerManager(resolveModelDir: { _ in directory })
        server.port = port
        server.status = .running
        let images = ImageGenService(imagesRoot: output)
        let count: GNMViewCount = env["GNM_COUNTS"] == "16" ? .ultra : .seven
        let urls = try await count.generate(master: URL(fileURLWithPath: input),
            model: .qwenImage21Turbo_8bit, lanModel: nil, images: images, server: server,
            hair: env["GNM_HAIR"] == "long" ? .long : (env["GNM_HAIR"] == "1" ? .short : .original), folder: URL(fileURLWithPath: output)) { _, _ in }
        XCTAssertEqual(urls.count, count.rawValue)
        XCTAssertTrue(urls.allSatisfy { FileManager.default.fileExists(atPath: $0.path) })
        XCTAssertEqual(try count.files(in: URL(fileURLWithPath: output)), urls)
    }

    func testViewSetToTexturedGLB() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["GNM_SET"], let dir = env["GNM_SET_OUTPUT"], MTLCreateSystemDefaultDevice() != nil
        else { throw XCTSkip("Needs a registered view set and Metal") }
        let hair = env["GNM_HAIR"] == "1"
        let counts = env["GNM_COUNTS"] ?? "137"
        for count in GNMViewCount.allCases where counts == "16" ? count == .ultra : counts.contains(String(count.rawValue)) {
            let urls = try count.files(in: URL(fileURLWithPath: folder))
            let fit = try await GNMReconstruction.load(urls, hair: hair ? .short : .original) { _ in }
            let renderer = fit.renderer
            XCTAssertEqual(renderer.viewCount, count.rawValue)
            let out = URL(fileURLWithPath: dir).appendingPathComponent(String(count.rawValue))
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            let row = fit.row
            let url = out.appendingPathComponent("avatar.glb")
            try renderer.glb(row: row).write(to: url)
            let scene = try XCTUnwrap(GLBMeshLoader.loadScene(url: url))
            let mesh = try XCTUnwrap(GLBMeshLoader.firstGeometryNode(in: scene)?.geometry)
            let skin = try XCTUnwrap(mesh.firstMaterial?.diffuse.contents as? NSImage)
            XCTAssertEqual(skin.representations.first?.pixelsWide, 4096)
            XCTAssertEqual(skin.representations.first?.pixelsHigh, 4096)
            let normal = try XCTUnwrap(mesh.firstMaterial?.normal.contents as? NSImage)
            XCTAssertEqual(normal.representations.first?.pixelsWide, 4096)
            let roughness = try XCTUnwrap(mesh.firstMaterial?.roughness.contents as? NSImage)
            XCTAssertEqual(roughness.representations.first?.pixelsHigh, 4096)
            for (name, turn) in [("front", Float(0)), ("side", .pi/2), ("back", .pi)] {
                let image = try renderer.snapshot(row: row, turn: turn)
                let png = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
                try png.write(to: out.appendingPathComponent(name + ".png"))
            }
        }
    }
}
