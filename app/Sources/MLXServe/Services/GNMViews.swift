import AppKit
import MetalKit
import simd

enum GNMAngle: String, CaseIterable {
    case front, l45, r45, l90, r90, back, top
    case smile, open, round, wide, blink, laugh, angry, surprise, sad

    private var instruction: String {
        switch self {
        case .smile: return "Smile warmly with your lips parted, showing upper front teeth and natural smile lines."
        case .open: return "Open the mouth wide to pronounce AH. Show the upper and lower teeth, gums and tongue. Keep eyes open and the brow relaxed."
        case .round: return "Round and purse the lips to pronounce OO, with a small circular opening, relaxed eyes."
        case .wide: return "Stretch the lips horizontally to pronounce EE, front teeth visible, neutral eyebrows."
        case .blink: return "Close both eyes completely and gently as if asleep. Keep the face and mouth relaxed."
        case .laugh: return "Laugh joyfully with the mouth open, teeth showing, cheeks raised and eyes crinkled."
        case .angry: return "Frown angrily with brows drawn down and together, tense lips closed."
        case .surprise: return "Look astonished, eyebrows raised high, eyes wide, jaw slightly dropped."
        case .sad: return "Look very sad with inner eyebrows raised and mouth corners turned down, no tears."
        case .front: return "Rephotograph this exact person as a sharp frontal studio portrait for a 3D head scan. Face directly forward at eye level with lips gently closed. No smile, no visible teeth."
        case .l45: return "Move the camera 45 degrees around this person. Three-quarter portrait looking towards the LEFT edge of the image, nose pointing diagonally left, far eye still visible. Turn head and shoulders together."
        case .r45: return "Move the camera 45 degrees around this person. Three-quarter portrait looking towards the RIGHT edge of the image, nose pointing diagonally right, far eye still visible. Turn head and shoulders together."
        case .l90: return "Side view. Turn the subject exactly 90 degrees so their nose points to the LEFT edge of the image. A strict profile portrait looking left, only ONE eye visible, one ear centered and the entire back of the skull visible."
        case .r90: return "Side view. Turn the subject exactly 90 degrees so their nose points to the RIGHT edge of the image. A strict profile portrait looking right, only ONE eye visible, one ear centered and the entire back of the skull visible."
        case .back: return "Rear view. Rotate the subject 180 degrees. Photograph the BACK of their head straight from behind. Both ears are visible symmetrically, show the nape of the neck. Facing completely away, absolutely no face visible."
        case .top: return "Straight-down overhead photograph of the top of this exact person's skull, as if a camera were mounted on the ceiling looking straight down. The crown fills the frame. The person bows 90 degrees with their chin touching the chest. Ears at 3 and 9 o'clock. Only the top of the head, the tip of the nose at 6 o'clock and the shoulders are visible. No eyes or face visible. Photorealistic scalp detail, same hair, centered on gray, single picture."
        }
    }

    func request(model: ImageModelPreset, lanModel: String?, master: String, hair: GNMHairStyle = .original) throws -> ImageGenRequest {
        guard model.supportsReferenceEdit else {
            throw GNMError.message("Choose a reference editor such as Qwen Image 2.1 or Ming for additional views or hair.")
        }
        let keep = " Show ONE person, a single color photograph. Preserve the exact same identity, age, hair, skin pores, head shape, ears, neck, clothing and expression. Soft even studio light, uniform dark gray background, head centered, fill the frame with the entire head and upper neck, leave a little room above the skull. No text, no collage."
        let prompt: String
        if self == .front && hair.needsScalp {
            prompt = "Photo edit of the very same adult person. Remove all scalp hair, including on the neck and shoulders. Completely clean smooth bald scalp with realistic skin. Preserve exact facial features, eye color, eyebrows, eyelashes, facial hair, age, skin texture, natural jaw and expression. Neutral frontal portrait, lips closed. Expose both ears. Plain dark charcoal crew-neck shirt, soft studio light, same gray background and framing. Include the entire head, neck and shoulders."
        } else if GNMViewCount.seven.angles.contains(self) {
            prompt = instruction + (self == .top ? "" : keep)
        } else {
            prompt = "Change only facial expression. " + instruction + " Same identity, hair, age, skin and clothing. Keep looking straight into the camera, exactly the same lighting, background, scale and framing as the original frontal portrait. One photorealistic photograph."
        }
        let clean = hair.needsScalp && self != .front ? " Keep the scalp completely bald, including the nape. Preserve facial hair." : ""
        return ImageGenRequest(model: model, prompt: prompt + clean, width: 1024, height: 1280,
                               steps: model.settings(model.defaultQuality).steps, lanModelId: lanModel,
                               initImagePath: master, editMode: true)
    }
}

enum GNMViewCount: Int, CaseIterable {
    case one = 1, three = 3, seven = 7, ultra = 16
    var angles: [GNMAngle] { Array(GNMAngle.allCases.prefix(rawValue)) }

    func imageCount(hair: GNMHairStyle) -> Int {
        rawValue + (hair == .long ? min(rawValue, 7) - 1 : 0)
    }

    func files(in folder: URL) throws -> [URL] {
        try angles.map { angle in
            let url = folder.appendingPathComponent(angle.rawValue + ".png")
            guard FileManager.default.isReadableFile(atPath: url.path) else {
                throw GNMError.message("Missing \(url.lastPathComponent) in the selected view folder.")
            }
            return url
        }
    }

    static func copyPNG(_ master: URL, to url: URL) throws {
        if master.pathExtension.lowercased() == "png" {
            try FileManager.default.copyItem(at: master, to: url)
        } else {
            guard let image = CIImage(contentsOf: master, options: [.applyOrientationProperty: true]),
                  let png = CIContext().pngRepresentation(of: image, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
            else { throw GNMError.image }
            try png.write(to: url, options: .withoutOverwriting)
        }
    }

    @MainActor
    func generate(master: URL, model: ImageModelPreset, lanModel: String?, images: ImageGenService,
                  server: ServerManager, hair: GNMHairStyle, folder: URL, useOriginal: Bool = false,
                  color: GNMHairColor = .automatic, onProgress: @escaping (Int, MediaGenProgress) -> Void) async throws -> [URL] {
        let fm = FileManager.default
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        // A photographed smile is better evidence of the teeth than an edited one.
        var savedSmile = false
        if self == .ultra && useOriginal {
            let fit = try await GNMPortrait.read(master)
            var head = try GNMHead.load(identity: fit.identity)
            head.calibrate(fit, [])
            savedSmile = head.hasOpenMouth
        }
        if hair.needsScalp {
            // Retain the reference separately. Never bake hair into the neck or skin.
            let url = folder.appendingPathComponent("reference.png")
            try Self.copyPNG(master, to: url)
        }
        if hair == .long {
            let refs = folder.appendingPathComponent("hair")
            try fm.createDirectory(at: refs, withIntermediateDirectories: true)
            for (i, angle) in angles.prefix(7).dropFirst().enumerated() {
                try Task.checkCancellation()
                let req = try angle.request(model: model, lanModel: lanModel, master: master.path)
                let target = refs.appendingPathComponent(angle.rawValue + ".png")
                _ = try await images.generateForAgent(req, server: server, outputURL: target) { onProgress(i + 1, $0) }
            }
        }
        var anchor = master
        for (i, angle) in angles.enumerated() {
            try Task.checkCancellation()
            let url = folder.appendingPathComponent(angle.rawValue + ".png")
            guard !fm.fileExists(atPath: url.path) else { throw GNMError.message("A view already exists at \(url.path).") }
            if (i == 0 && useOriginal && hair == .original && !savedSmile) || (angle == .smile && savedSmile) {
                try Self.copyPNG(master, to: url)
            } else {
                let req = try angle.request(model: model, lanModel: lanModel, master: anchor.path, hair: hair)
                _ = try await images.generateForAgent(req, server: server, outputURL: url) { onProgress(imageCount(hair: hair) - rawValue + i + 1, $0) }
            }
            // Each turn uses the same photograph. Chaining adjacent edits accumulates identity drift.
            if i == 0 { anchor = url }
        }
        var appearance = GNMHairChoice(hair)
        appearance.color = color
        try JSONEncoder().encode(appearance).write(to: folder.appendingPathComponent("hair.json"), options: .atomic)
        return try files(in: folder)
    }
}

struct GNMReconstruction {
    let head: GNMHead
    let renderer: GNMStellaRenderer
    var row: [Float] { renderer.portrait.row }

    func pose(_ edit: GNMEdit) -> [Float] {
        var result = row
        if edit.expression != 1 {
            for i in 11..<result.count { result[i] *= edit.expression }
        }
        for i in edit.presetDelta.indices { result[11+i] += edit.presetDelta[i] }
        result[4] = edit.turn
        result[9] = edit.closure
        result[10] = edit.closure
        if edit.smile != 0 {
            for (i, value) in head.smile.enumerated() { result[11+i] += value * edit.smile }
        }
        if edit.opening != 0 { GNMHead.openJaw(&result, weight: edit.opening) }
        return result
    }

    static func load(_ files: [URL], hair: GNMHairStyle, color: GNMHairColor = .automatic, progress: @escaping @Sendable (Int) -> Void) async throws -> Self {
        guard let count = GNMViewCount(rawValue: files.count) else { throw GNMError.image }
        let portrait = try await GNMPortrait.read(files[0])
        var sources = [GNMReference]()
        for (angle, url) in zip(count.angles, files).dropFirst() {
            try Task.checkCancellation()
            if angle == .back || angle == .top {
                guard let raw = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]),
                      raw.extent.width * raw.extent.height <= 4096 * 4096,
                      let image = CIContext().createCGImage(raw, from: raw.extent)
                else { throw GNMError.image }
                sources.append(GNMReference(angle: angle, image: image, fit: nil))
            } else {
                let camera = try await GNMPortrait.read(url)
                let reference = GNMReference(angle: angle, image: camera.source, fit: camera)
                guard sources.count >= 6 || reference.facesRequestedSide else {
                    throw GNMError.message("Unexpected camera angle in \(url.lastPathComponent). Check the view set.")
                }
                sources.append(reference)
            }
            progress(sources.count)
        }
        // Trust frontal measurements most. Limit the influence of profile
        // fits, where the landmark detector can see only half the face.
        var identity = portrait.identity
        if !sources.isEmpty {
            var total: Float = 1
            for source in sources.prefix(4) {
                guard let fit = source.fit else { continue }
                let w: Float = source.isProfile ? 0.048 : 0.16
                for i in identity.indices { identity[i] += w * fit.identity[i] }
                total += w
            }
            identity = identity.map { $0 / total }
        }
        var head = try GNMHead.load(identity: identity)
        guard let device = MTLCreateSystemDefaultDevice() else { throw GNMError.message("Metal is unavailable.") }
        head.calibrate(portrait, Array(sources.dropFirst(6)))
        let directory = files[0].deletingLastPathComponent()
        let isSet = files[0].lastPathComponent == "front.png"
        let reference = directory.appendingPathComponent("reference.png")
        let photo = isSet && hair != .original ? NSImage(contentsOf: reference)?.cgImage(forProposedRect: nil, context: nil, hints: nil) : nil
        var choice = GNMHairChoice(hair)
        if isSet, let data = try? Data(contentsOf: directory.appendingPathComponent("hair.json")),
           let saved = try? JSONDecoder().decode(GNMHairChoice.self, from: data) {
            if hair == .automatic { choice = saved }
            else if hair.hasFibers { choice.color = saved.color }
        }
        if color != .automatic { choice.color = color }
        let sample = GNMGroom(images: [.front: photo ?? portrait.source])
        // Legacy sets may contain a clean front and a bald reference even when
        // their creator requested long hair. Never interpret bare skin as pigment.
        if choice.style == .automatic {
            let detected = photo == nil && sample.detected != .bald ? GNMHairStyle.original : sample.detected
            choice = choice.resolved(detected)
        }
        let clean = photo != nil || sample.detected == .bald || (isSet && FileManager.default.fileExists(atPath: reference.path))
        let bakedCrop = hair == .short && !clean
        if isSet && !clean && !bakedCrop && choice.style.needsScalp {
            throw GNMError.message("This set has hair in its skin texture. Choose front.png as the reference photo and regenerate with a hair style.")
        }
        if choice.style == .short { head.addCrop() }
        if bakedCrop { choice.style = .original }
        var hairViews = [GNMAngle:CGImage]()
        if choice.style.hasFibers && sample.detected != .bald { hairViews[.front] = photo ?? portrait.source }
        if choice.style == .long && photo != nil && sample.detected != .bald {
            let folder = directory.appendingPathComponent("hair")
            for angle in count.angles.prefix(7).dropFirst() {
                let url = folder.appendingPathComponent(angle.rawValue + ".png")
                if let source = CGImageSourceCreateWithURL(url as CFURL, nil) {
                    hairViews[angle] = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                        kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 480,
                        kCGImageSourceCreateThumbnailWithTransform: true] as CFDictionary)
                }
            }
        }
        let renderer = try GNMStellaRenderer(device: device, head: head, portrait: portrait,
                                             first: portrait.row, references: sources, hairStyle: choice.style,
                                             canRestyle: clean, referenceImage: photo, groom: GNMGroom(images: hairViews))
        renderer.style.color = choice.color
        return Self(head: head, renderer: renderer)
    }
}

struct GNMReference {
    typealias V = SIMD3<Float>
    let angle: GNMAngle
    let image: CGImage
    let fit: GNMPortrait?
    var isProfile: Bool { angle == .l90 || angle == .r90 }

    var facesRequestedSide: Bool {
        guard let fit else { return true }
        func rotation(_ v: V) -> simd_quatf {
            let a = simd_length(v)
            return simd_quatf(angle: a, axis: a > 0 ? v / a : V(1,0,0))
        }
        let axis = (rotation(fit.rotations[0]) * rotation(fit.rotations[1])).act(V(0,0,1))
        let side: Float = angle == .l45 || angle == .l90 ? -1 : 1
        return axis.x * side > (isProfile ? 0.65 : 0.15)
    }

    func coordinates(head: GNMHead, hair: Bool) throws -> [SIMD4<Float>] {
        if let fit {
            var row = [Float](repeating: 0, count: GNMHead.poseSize)
            row.replaceSubrange(11..., with: fit.expression)
            let points = head.pose(row, camera: fit.rotations)
            let normals = GNMStellaRenderer.normals(points, head.triangles)
            let w = Float(image.width), h = Float(image.height), f = hypot(w, h) * 0.8660254
            return points.indices.map { i in
                let v = points[i] + fit.translation
                let uv = SIMD2(v.x / w, v.y / h) * (f / max(0.001, v.z)) + 0.5
                return SIMD4(uv.x, uv.y, -simd_dot(normals[i], simd_normalize(v)), 0)
            }
        }
        // Without facial landmarks, anchor a rear or overhead orthographic
        // camera to the observed outline of the skull on the studio backdrop.
        let bounds = try outline(hair: hair)
        let points = head.rest
        let scalp = points.prefix(12466).filter { $0.y > 0.315 }
        let radius = scalp.reduce(Float.zero) { max($0, abs($1.x)) }
        guard radius > 0.01 else { throw GNMError.invalidRig }
        let peak = scalp.map(\.y).max() ?? 0.407
        let scale = bounds.z / radius
        let aspect = Float(image.width) / Float(image.height)
        return points.enumerated().map { i, p in
            if angle == .top {
                // The overhead outline spans the ears. Keep samples on the scalp,
                // clear of the nose and shoulders at the front of the projection.
                let inset: Float = hair ? 0.82 : 0.71
                let offset: Float = hair ? 0.13 : 0.101
                return SIMD4(bounds.x + p.x * scale * inset, bounds.y + (p.z + offset) * scale * aspect * inset, 1, 0)
            }
            if GNMHead.isEar(i) {
                let wing = (abs(p.x) - 0.078) * 0.4 + radius
                let u = bounds.x - copysign(wing * scale, p.x)
                let v = bounds.y + (peak - p.y) * scale * aspect
                return SIMD4(u, v, 1, 0)
            }
            // Keep the rear camera's ear silhouettes off the scalp.
            let margin = 1 - 0.14 * simd_smoothstep(Float(0.215), 0.244, p.y) * (1 - simd_smoothstep(Float(0.302), 0.335, p.y))
            return SIMD4(bounds.x - p.x * scale * margin, bounds.y + (peak - p.y) * scale * aspect, 0, 0)
        }
    }

    private func outline(hair: Bool) throws -> V {
        let w = 240, h = image.height * w / image.width
        guard (64...960).contains(h) else { throw GNMError.image }
        var bytes = [UInt8](repeating: 0, count: 4*w*h)
        try bytes.withUnsafeMutableBytes { b in
            guard let ctx = CGContext(data: b.baseAddress, width: w, height: h, bitsPerComponent: 8,
                bytesPerRow: 4*w, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { throw GNMError.image }
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        func pixel(_ x: Int, _ y: Int) -> V {
            let i = 4 * (w*y + x)
            return V(Float(bytes[i]), Float(bytes[i+1]), Float(bytes[i+2]))
        }
        let bg = (pixel(8, 6) + pixel(w-9, 6)) / 2
        func inside(_ x: Int, _ y: Int) -> Bool {
            let p = pixel(x,y)
            return p.x - p.z > 20 || (hair && p.y < bg.y - 13)
        }
        guard let top = (0..<h/2).first(where: { y in
            (w/2-6...w/2+6).allSatisfy { inside($0, y) }
        }) else { throw GNMError.message("Could not locate the crown in \(angle.rawValue).png.") }
        var spans = [(Int, Int)]()
        for y in (top+w/6)..<min(top+w/3, h) {
            var lo = w/2, hi = lo
            while lo > 1 && (inside(lo-1,y) || inside(lo-2,y)) { lo -= 1 }
            while hi < w-2 && (inside(hi+1,y) || inside(hi+2,y)) { hi += 1 }
            if hi - lo > w/4 && hi - lo < w-4 { spans.append((lo, hi)) }
        }
        let width = Float(w)
        guard !spans.isEmpty else { return V(0.5, Float(top)/Float(h), 0.27) }
        let (lo, hi) = spans.sorted { $0.1 - $0.0 < $1.1 - $1.0 }[spans.count/2]
        let radius = min(Float(hi-lo)/(2*width), angle == .top ? 0.32 : 0.43)
        return V(Float(lo+hi)/(2*width), Float(top)/Float(h), radius)
    }
}
