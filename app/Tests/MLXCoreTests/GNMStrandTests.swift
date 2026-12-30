import AppKit
import Metal
import SwiftUI
import simd
import XCTest
@testable import MLXCore

final class GNMStrandTests: XCTestCase {
    @MainActor func testInspectorLeavesRoomForControls() {
        let panel = NSHostingView(rootView: GNMInspector {
            Color.blue.frame(height: 24)
        })
        for width in [344, 376, 420] {
            panel.frame = CGRect(x: 0, y: 0, width: width, height: 160)
            panel.layoutSubtreeIfNeeded()
            let image = panel.bitmapImageRepForCachingDisplay(in: panel.bounds)!
            panel.cacheDisplay(in: panel.bounds, to: image)
            let scale = CGFloat(image.pixelsWide) / CGFloat(width)
            let row = Int(28 * scale)
            let blue = (0..<image.pixelsWide).filter { i in
                let c = image.colorAt(x: i, y: row)!.usingColorSpace(.sRGB)!
                return c.blueComponent - c.redComponent > 0.5
            }
            XCTAssertEqual(blue.first ?? 0, Int(20 * scale), accuracy: 1)
            XCTAssertEqual(blue.last ?? 0, image.pixelsWide - Int(20 * scale) - 1, accuracy: 1)
        }
    }

    @MainActor func testHairChoices() {
        XCTAssertEqual(GNMHairStyle.allCases.map(\.rawValue), ["Auto", "Original", "Bald", "Buzz cut", "Short", "Long"])
        XCTAssertEqual(GNMEditor().hairStyle.rawValue, "Auto")
    }

    func testPromptHair() throws {
        for (prompt, style, tint) in [
            ("bald man, long blonde beard", GNMHairStyle.bald, GNMHairColor.automatic),
            ("shaved head with a short red beard", .bald, .automatic),
            ("no hair on his head, long moustache", .bald, .automatic),
            ("silver buzz cut and black glasses", .buzz, .silver),
            ("short platinum blonde hair, brown eyes", .short, .platinum),
            ("long wavy auburn hair", .long, .auburn),
            ("black-haired woman with shoulder-length waves", .long, .black),
            ("a blonde with a long beard", .automatic, .blonde),
            ("blonde woman with waist-length hair", .long, .blonde),
            ("a shaved scalp, grey mustache", .bald, .automatic),
            ("short, dark brown hair and green eyes", .short, .brown),
            ("straight hair, long and blonde", .long, .blonde),
            ("man with long red hair, no facial hair", .long, .auburn),
            ("a blonde bob cut", .short, .blonde),
            ("brunette with blue eyes", .automatic, .brown),
            ("not bald, short hair, no beard", .short, .automatic),
            ("black leather jacket, long grey beard, no facial hair", .automatic, .automatic),
            ("short man in a red shirt", .automatic, .automatic)
        ] {
            let choice = GNMHairChoice(prompt: prompt)
            XCTAssertEqual(choice.style, style, prompt)
            XCTAssertEqual(choice.color, tint, prompt)
        }
        XCTAssertEqual(GNMHairChoice(.bald, prompt: "long brown hair").style, .bald)
        XCTAssertEqual(GNMHairChoice(.long, prompt: "bald man").style, .long)
        XCTAssertEqual(GNMHairChoice(.original, prompt: "shaved head").style, .original)
        let chosen = GNMHairChoice(.buzz, prompt: "a blond man")
        XCTAssertEqual(try JSONDecoder().decode(GNMHairChoice.self, from: JSONEncoder().encode(chosen)), chosen)
        for angle in GNMViewCount.ultra.angles {
            for style in [GNMHairStyle.bald, .buzz, .short] {
                let req = try angle.request(model: .qwenImage21Turbo_8bit, lanModel: nil, master: "/head.png", hair: style)
                XCTAssertTrue(req.prompt.contains("bald"))
            }
        }
        let request = try XCTUnwrap(GNMEditor.avatarRequest("a man", model: .qwenImage21Turbo_8bit, lanModel: nil, hair: .bald))
        XCTAssertTrue(request.prompt.contains("bald"))
    }

    // Exercise the same saved view set with prompt, photo and manual selection.
    func testHairSet() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let input = env["GNM_HAIR_SET"], let output = env["GNM_HAIR_OUTPUT"],
              let expected = env["GNM_EXPECT"] else { throw XCTSkip("Needs a labeled portrait set") }
        let folder = URL(fileURLWithPath: input)
        let dir = URL(fileURLWithPath: output)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let selected = try XCTUnwrap(GNMHairStyle(rawValue: env["GNM_STYLE"] ?? "Auto"))
        let choice = GNMHairChoice(selected, prompt: env["GNM_PROMPT"] ?? "")
        let count: GNMViewCount = env["GNM_QUICK"] == "1" ? .one : .ultra
        let fit = try await GNMReconstruction.load(count.files(in: folder), hair: choice.style, color: choice.color) { _ in }
        let renderer = fit.renderer
        XCTAssertEqual(renderer.hairStyle.rawValue, expected)
        XCTAssertEqual(renderer.hasLongHair, expected == "Long")
        if let color = env["GNM_EXPECT_TINT"] { XCTAssertEqual(renderer.style.color.rawValue, color) }
        print("GNM groom", renderer.hairStyle.rawValue, renderer.groom.tint, renderer.style.color.rawValue)
        let row = fit.row
        func save(_ name: String, _ turn: Float = 0, _ tilt: Float = 0) throws -> Data {
            let image = try renderer.snapshot(row: row, turn: turn, tilt: tilt, time: 0)
            let data = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
            try data.write(to: dir.appendingPathComponent(name + ".png"))
            return data
        }
        let face = try save("0")
        for (i,yaw) in [45,90,135,180,-135,-90,-45].enumerated() {
            _ = try save(String(i+1), Float(yaw) * .pi/180)
        }
        _ = try save("8",0,.pi/2)
        renderer.style.facial = .beard
        let beard = try save("beard")
        XCTAssertNotEqual(beard,face)
        renderer.style.color = .platinum
        let change = try save("tinted")
        if renderer.hairStyle.hasFibers {
            XCTAssertNotEqual(change,beard)
        } else {
            XCTAssertEqual(change,beard)
        }
        if env["GNM_SAVE_GLB"] != nil {
            renderer.style.facial = .none
            renderer.style.color = choice.color
            let data = try renderer.glb(row: row)
            try data.write(to: dir.appendingPathComponent("avatar.glb"))
        }
    }

    @MainActor func testSavedHairOverrides() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let input = env["GNM_HAIR_SET"] else { throw XCTSkip("Needs a local portrait") }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for name in ["front.png", "reference.png"] {
            try FileManager.default.copyItem(at: URL(fileURLWithPath: input).appendingPathComponent(name),
                                             to: folder.appendingPathComponent(name))
        }
        let prompt = GNMHairChoice(prompt: "a man with short blonde hair")
        try JSONEncoder().encode(prompt).write(to: folder.appendingPathComponent("hair.json"))
        let editor = GNMEditor()
        editor.viewCount = .one
        editor.style.facial = .beard
        editor.style.facialColor = .auburn
        editor.loadSet(folder)
        for await progress in editor.$progress.values where progress == nil { break }
        XCTAssertNil(editor.error)
        XCTAssertEqual(editor.renderer?.hairStyle, .short)
        XCTAssertEqual(editor.renderer?.style.color, .blonde)
        editor.style.color = .silver
        editor.changeHair(to: .buzz)
        for await progress in editor.$progress.values where progress == nil { break }
        XCTAssertNil(editor.error)
        XCTAssertEqual(editor.renderer?.hairStyle, .buzz)
        XCTAssertEqual(editor.renderer?.style.color, .silver)
        editor.changeHair(to: .bald)
        for await progress in editor.$progress.values where progress == nil { break }
        XCTAssertNil(editor.error)
        XCTAssertEqual(editor.renderer?.hairStyle, .bald)
        XCTAssertEqual(editor.renderer?.style.facial, .beard)
        XCTAssertEqual(editor.renderer?.style.facialColor, .auburn)
    }

    func testCrownContrast() throws {
        func style(_ shade: CGFloat) throws -> GNMHairStyle {
            let ctx = try XCTUnwrap(CGContext(data: nil, width: 192, height: 240, bitsPerComponent: 8, bytesPerRow: 768,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            ctx.setFillColor(gray: 0.17, alpha: 1)
            ctx.fill(CGRect(x: 0,y: 0,width: 192,height: 240))
            ctx.setFillColor(red: 0.8, green: 0.6, blue: 0.5, alpha: 1)
            ctx.fillEllipse(in: CGRect(x: 42, y: 80, width: 108, height: 145))
            ctx.setFillColor(red: 0.8*shade, green: 0.6*shade, blue: 0.5*shade, alpha: 1)
            ctx.fill(CGRect(x: 60,y: 199,width: 72,height: 24))
            return GNMGroom(images: [.front: try XCTUnwrap(ctx.makeImage())]).detected
        }
        XCTAssertEqual(try style(1), .bald)
        XCTAssertEqual(try style(0.74), .buzz)
        XCTAssertEqual(try style(0.20), .short)
    }

    func testReferenceHair() throws {
        let ctx = try XCTUnwrap(CGContext(data: nil, width: 192, height: 240, bitsPerComponent: 8, bytesPerRow: 768,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        ctx.setFillColor(gray: 0.24, alpha: 1)
        ctx.fill(CGRect(x: 0,y: 0,width: 192,height: 240))
        ctx.setFillColor(red: 0.86, green: 0.71, blue: 0.46, alpha: 1)
        ctx.fillEllipse(in: CGRect(x: 31, y: 76, width: 130, height: 150))
        let sample = GNMGroom(images: [.front: try XCTUnwrap(ctx.makeImage())])
        XCTAssertGreaterThan(sample.tint.x, 0.7)
        XCTAssertGreaterThan(sample.tint.y - sample.tint.z, 0.12)
        XCTAssertEqual(GNMHairColor.automatic.rgb(sample), sample.tint)
        XCTAssertGreaterThan(GNMHairColor.blonde.rgb(GNMGroom()).x, 0.7)
        XCTAssertNotEqual(GNMHairColor.black.rgb(sample), sample.tint)
        XCTAssertEqual(GNMViewCount.ultra.imageCount(hair: .long), 22)
        XCTAssertEqual(GNMViewCount.three.imageCount(hair: .long), 5)
        XCTAssertEqual(GNMViewCount.seven.imageCount(hair: .original), 7)
    }

    func testRenderTiming() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let src = env["GNM_HAIR_SET"], env["GNM_BENCH"] != nil else { throw XCTSkip("Needs a local benchmarking set") }
        let files = try GNMViewCount.ultra.files(in: URL(fileURLWithPath: src))
        let fit = try await GNMReconstruction.load(files, hair: .long) { _ in }
        let r = fit.renderer
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 1024, height: 1280, mipmapped: false)
        d.usage = .renderTarget
        d.storageMode = .private
        let color = try XCTUnwrap(r.device.makeTexture(descriptor: d))
        d.pixelFormat = .depth32Float
        let depth = try XCTUnwrap(r.device.makeTexture(descriptor: d))
        let base = fit.row
        for pass in 0...3 {
            var wall = [Double](), gpu = [Double]()
            for i in 0..<60 {
                var row = base
                row[4] += 0.65 * sin(Float(i) * .pi/30)
                fit.head.apply(.open, weight: 0.24 * abs(sin(Float(i)*0.25)), to: &row)
                let start = CACurrentMediaTime()
                try r.draw(to: color, depthTexture: depth, row: row, turn: 0, time: Double(pass*60+i)/30)
                wall.append(1000*(CACurrentMediaTime()-start))
                gpu.append(1000*r.gpuSeconds)
            }
            guard pass > 0 else { continue }
            XCTAssertGreaterThan(gpu.min()!, 0)
            print("GNM bench", r.device.name, pass, "wall ms", wall.sorted()[30], "p95", wall.sorted()[56],
                  "gpu ms", gpu.sorted()[30], "fps", 60000/wall.reduce(0,+))
        }
    }

    func testTurntable() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let source = env["GNM_HAIR_SET"], let path = env["GNM_HAIR_OUTPUT"] else { throw XCTSkip("Needs a local view set") }
        let dir = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let folder = URL(fileURLWithPath: source)
        let count: GNMViewCount = env["GNM_QUICK"] == "1" ? .one : env["GNM_FULL"] == "1" ? .ultra : .seven
        let long = env["GNM_BALD"] == nil
        let fit = try await GNMReconstruction.load(count.files(in: folder), hair: long ? .long : .bald) { _ in }
        let renderer = fit.renderer
        XCTAssertEqual(renderer.hasLongHair, long)
        if let tint = env["GNM_TINT"] { renderer.style.color = try XCTUnwrap(GNMHairColor(rawValue: tint)) }
        if let facial = env["GNM_FACIAL"] { renderer.style.facial = try XCTUnwrap(GNMFacialHair(rawValue: facial)) }
        if env["GNM_NO_SPLATS"] != nil { renderer.style.splats = false }
        print("GNM groom", renderer.groom.views, "hair views", renderer.groom.tint, renderer.style)
        if long && FileManager.default.fileExists(atPath: folder.appendingPathComponent("reference.png").path) {
            XCTAssertNotNil(renderer.referenceImage)
        }
        if !long && FileManager.default.fileExists(atPath: folder.appendingPathComponent("top.png").path) {
            // The clean portrait fixture has a warm scalp against a gray background.
            let url = folder.appendingPathComponent("top.png")
            let image = try XCTUnwrap(NSBitmapImageRep(data: Data(contentsOf: url)))
            let top = GNMReference(angle: .top, image: try XCTUnwrap(image.cgImage), fit: nil)
            let uv = try top.coordinates(head: fit.head, hair: false)
            var background = 0
            for (p,q) in zip(fit.head.rest.prefix(12466), uv) where p.y > 0.37 && p.z > 0.06 {
                let x = Int(q.x * Float(image.pixelsWide)), y = Int(q.y * Float(image.pixelsHigh))
                let c = try XCTUnwrap(image.colorAt(x: x, y: y)?.usingColorSpace(.sRGB))
                if c.redComponent - c.blueComponent < 0.07 { background += 1 }
            }
            XCTAssertEqual(background, 0, "Crown projection picked up the backdrop")
        }
        if long && env["GNM_VARIANTS"] != nil {
            let row = fit.row
            func save(_ name: String) throws -> Data {
                let image = try renderer.snapshot(row: row, time: 0)
                let raw = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
                try raw.write(to: dir.appendingPathComponent(name + ".png"))
                return raw
            }
            let original = renderer.style
            let initial = try save("natural")
            renderer.style.splats = false
            XCTAssertNotEqual(try save("smooth"), initial)
            renderer.style = original
            renderer.style.facial = .beard
            let beard = try save("beard")
            XCTAssertNotEqual(initial,beard)
            renderer.style.facial = .stubble
            XCTAssertNotEqual(try save("stubble"),beard)
            renderer.style = original
            renderer.style.color = .black
            let black = try save("black")
            renderer.style.color = .blonde
            let blonde = try save("blonde")
            XCTAssertNotEqual(blonde,black)
            if renderer.groom.views > 0 {
                func light(_ png: Data) throws -> CGFloat {
                    let img = try XCTUnwrap(NSBitmapImageRep(data:png))
                    return try (25...75).reduce(CGFloat(0)) { total,x in
                        let c = try XCTUnwrap(img.colorAt(x:x*img.pixelsWide/100, y:img.pixelsHigh/10)?.usingColorSpace(.sRGB))
                        return total + c.greenComponent/51
                    }
                }
                XCTAssertGreaterThan(try light(blonde),try light(black)+0.10)
            }
            renderer.style = original
        }
        var row = fit.row
        for (i,deg) in [0,45,90,135,180,-135,-90,-45,0,0].enumerated() {
            if i == 9 { row[4] += 37 * .pi / 180 }
            let image = try renderer.snapshot(row: row, turn: Float(deg) * .pi/180,
                                              tilt: i == 8 ? .pi/2 : 0, time: Double(i))
            let data = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
            try data.write(to: dir.appendingPathComponent("\(i).png"))
        }
    }
}
