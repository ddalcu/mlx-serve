import AppKit
import Metal
import SceneKit
import XCTest
@testable import MLXCore

final class GNMPortraitTests: XCTestCase {
    func testAvatarPromptUsesOneSourceAndModelDefaults() throws {
        for model in [ImageModelPreset.krea2Turbo, .mageFlowTurbo8bit, .qwenImage21Turbo_8bit,
                      .mingImage_8bit, .mossImageSFT_8bit] {
            let request = try XCTUnwrap(GNMEditor.avatarRequest("  bald biker  ", model: model, lanModel: nil))
            XCTAssertTrue(request.prompt.contains("bald biker"))
            XCTAssertTrue(request.prompt.contains("both ears"))
            XCTAssertEqual(request.steps, model.settings(model.defaultQuality).steps)
            XCTAssertEqual(request.width, 896)
            XCTAssertEqual(request.height, 1120)
            XCTAssertNil(request.initImagePath)
            XCTAssertTrue(request.refImagePaths.isEmpty)
        }
        XCTAssertNil(GNMEditor.avatarRequest("  ", model: .mingImage_8bit, lanModel: nil))
        XCTAssertNil(GNMEditor.avatarRequest("man", model: .mageFlowEditTurbo8bit, lanModel: nil))
    }

    @MainActor
    func testOptionalPhotoAndPrompt() throws {
        let editor = GNMEditor()
        XCTAssertFalse(editor.canGenerate(modelReady: true))
        editor.prompt = "Silver hair"
        XCTAssertTrue(editor.canGenerate(modelReady: true))
        let photo = URL(fileURLWithPath: "/reference.png")
        editor.reference = photo
        let request = try XCTUnwrap(GNMEditor.avatarRequest(editor.prompt, model: editor.imageModel,
                                                           lanModel: nil, reference: photo))
        XCTAssertEqual(request.initImagePath, photo.path)
        XCTAssertTrue(request.editMode)
        XCTAssertTrue(request.prompt.contains(editor.prompt))
        editor.imageModel = .mossImageSFT_8bit
        XCTAssertFalse(editor.canGenerate(modelReady: true))
        editor.prompt = "  "
        editor.viewCount = .one
        editor.hairStyle = .original
        XCTAssertTrue(editor.canGenerate(modelReady: false))
        editor.reference = nil
        XCTAssertFalse(editor.canGenerate(modelReady: true))
    }

    @MainActor
    func testSingleReferenceToEditor() async throws {
        guard let file = ProcessInfo.processInfo.environment["GNM_PORTRAIT_SOURCE"] else { throw XCTSkip("Needs a local photo") }
        let editor = GNMEditor()
        editor.viewCount = .one
        editor.hairStyle = .original
        editor.reference = URL(fileURLWithPath: file)
        XCTAssertNil(editor.source)
        let server = ServerManager(resolveModelDir: { _ in nil })
        editor.generate(ImageGenService(imagesRoot: FileManager.default.temporaryDirectory.path), server: server)
        for await progress in editor.$progress.values where progress == nil { break }
        XCTAssertNil(editor.error)
        XCTAssertEqual(editor.source, editor.reference)
        let avatar = try XCTUnwrap(editor.avatar)
        XCTAssertEqual(avatar.row.count, 394)
        XCTAssertEqual(Array(avatar.row.prefix(11)), [Float](repeating: 0, count: 11))
        let base = avatar.row
        editor.edit.turn = 0.25
        XCTAssertEqual(avatar.pose(editor.edit)[4], 0.25)
        XCTAssertEqual(avatar.row, base)
    }

    @MainActor
    func testLocalPromptToEditor() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let port = env["GNM_IMAGE_PORT"].flatMap(UInt16.init), let directory = env["GNM_IMAGE_MODEL"]
        else { throw XCTSkip("Needs an isolated local server and a Qwen Image 2.1 Turbo pack") }
        let server = ServerManager(resolveModelDir: { _ in directory })
        server.status = .running
        server.port = port
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let editor = GNMEditor()
        editor.viewCount = .one
        editor.prompt = "A bald clean-shaven biker with blue eyes and a leather jacket."
        editor.generate(ImageGenService(imagesRoot: root.path), server: server)
        for await progress in editor.$progress.values where progress == nil { break }
        XCTAssertNil(editor.error)
        XCTAssertTrue(editor.source?.path.hasPrefix(root.path) == true)
        XCTAssertNotNil(editor.avatar)
        XCTAssertEqual(editor.renderer?.hairStyle, .bald)
        XCTAssertEqual(editor.surface, .skin)

        let front = try XCTUnwrap(editor.source)
        editor.reference = front
        editor.prompt = ""
        editor.viewCount = .three
        editor.hairStyle = .original
        editor.generate(ImageGenService(imagesRoot: root.path), server: server)
        for await progress in editor.$progress.values where progress == nil { break }
        XCTAssertNil(editor.error)
        XCTAssertEqual(editor.renderer?.viewCount, 3)
        let anchor = try XCTUnwrap(editor.source)
        XCTAssertEqual(try Data(contentsOf: front), try Data(contentsOf: anchor))
    }

    func testAtlasSeparatesOverlappingParts() {
        let center = SIMD2<Float>(0.5, 0.5)
        let ids: [UInt16] = [0, 12466, 12851, 13236, 14676, 15609, 17049, 17435]
        let coords = ids.map { GNMStellaRenderer.atlasUV(center, vertex: $0) }
        XCTAssertEqual(Set(coords).count, ids.count)
        XCTAssertTrue(coords.allSatisfy { (0..<1).contains($0.x) && (0..<1).contains($0.y) })
        XCTAssertTrue(coords.dropFirst().allSatisfy { $0.y > 0.875 })
    }

    func testPortraitRejectsTrailingReplay() throws {
        var data = Data("GNP1".utf8)
        var values = [Float](repeating: 0, count: 651)
        values[255] = 1
        values[256] = 0.25
        values.withUnsafeBytes { data.append(contentsOf: $0) }
        XCTAssertEqual(try GNMPortrait.fit(data), values)
        data.append(Data(count: 395 * 4))
        XCTAssertThrowsError(try GNMPortrait.fit(data))
    }

    func testRejectIncompleteIdentity() {
        XCTAssertThrowsError(try GNMPortrait.fit(Data("GNP1".utf8)))
        XCTAssertThrowsError(try GNMPortrait.fit(Data(count: 4 + 651 * 4)))
    }

    func testSourceToMetal() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let file = env["GNM_PORTRAIT_SOURCE"], let device = MTLCreateSystemDefaultDevice()
        else { throw XCTSkip("Requires the v4 portrait pack and a local photo") }
        let portrait = try await GNMPortrait.read(URL(fileURLWithPath: file))
        let head = try GNMHead.load(identity: portrait.identity)
        let base = try GNMHead.load(identity: Array(repeating: 0, count: 253))
        let row = portrait.row
        let points = head.pose(row)
        XCTAssertNotEqual(points, base.pose(row))
        let renderer = try GNMStellaRenderer(device: device, head: head, portrait: portrait, first: row)
        let first = try renderer.snapshot(row: row)
        let turned = try renderer.snapshot(row: row, turn: 0.4)
        XCTAssertEqual(first.width, portrait.source.width)
        XCTAssertEqual(first.height, portrait.source.height)
        XCTAssertNotEqual(first.dataProvider?.data as Data?, turned.dataProvider?.data as Data?)
        let glb = try renderer.glb(row: row)
        let fileURL = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".glb")
        defer { try? FileManager.default.removeItem(at: fileURL) }
        try glb.write(to: fileURL)
        let scene = try XCTUnwrap(GLBMeshLoader.loadScene(url: fileURL))
        let mesh = try XCTUnwrap(GLBMeshLoader.firstGeometryNode(in: scene)?.geometry)
        XCTAssertEqual(mesh.elements.first?.primitiveCount, 35324)
        XCTAssertEqual(mesh.sources(for: .texcoord).first?.vectorCount, mesh.sources(for: .vertex).first?.vectorCount)
        XCTAssertNotNil(mesh.firstMaterial?.diffuse.contents as? NSImage)
        // The export uses the rig's Y-up space. The fitted forehead is above the lips.
        let vertices = try XCTUnwrap(mesh.sources(for: .vertex).first)
        let texcoords = try XCTUnwrap(mesh.sources(for: .texcoord).first)
        func height(near uv: SIMD2<Float>) throws -> Float {
            let i = texcoords.data.withUnsafeBytes { bytes in
                (0..<texcoords.vectorCount).first { index in
                    let offset = texcoords.dataOffset + index * texcoords.dataStride
                    let point = bytes.loadUnaligned(fromByteOffset: offset, as: SIMD2<Float>.self)
                    return simd_distance(point, uv) < 0.001
                }
            }
            let index = try XCTUnwrap(i)
            return vertices.data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: vertices.dataOffset + index * vertices.dataStride + 4, as: Float.self)
            }
        }
        XCTAssertGreaterThan(try height(near: SIMD2(0.5, 0.27455 * 0.875)), try height(near: SIMD2(0.5, 0.53471 * 0.875)))
        if let dir = env["GNM_PORTRAIT_OUTPUT"] {
            let folder = URL(fileURLWithPath: dir)
            try glb.write(to: folder.appendingPathComponent("avatar.glb"))
            for (name, image) in [("source", portrait.source), ("render", first), ("turn", turned)] {
                let png = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
                try png.write(to: folder.appendingPathComponent(name + ".png"))
            }
        }
    }
}
