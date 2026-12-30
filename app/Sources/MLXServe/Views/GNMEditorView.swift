import SwiftUI
import SceneKit
import MetalKit
import UniformTypeIdentifiers

@MainActor
final class GNMEditor: ObservableObject {
    @Published private(set) var avatar: GNMReconstruction?
    @Published var reference: URL?
    @Published private(set) var source: URL?
    @Published private(set) var progress: Int?
    @Published var edit = GNMEdit()
    enum Surface { case skin, compare, clay }
    @Published var surface: Surface = .skin
    var renderer: GNMStellaRenderer? { avatar?.renderer }
    @Published var wireframe = false
    @Published var landmarks = false
    @Published var error: String?
    @Published var prompt = ""
    @Published var viewCount: GNMViewCount = .seven
    @Published var style = GNMStyle() { didSet { renderer?.style = style } }
    @Published var hairStyle: GNMHairStyle = .automatic
    @Published private(set) var appliedHair: GNMHairStyle = .automatic
    @Published private(set) var viewNumber = 0
    @Published private(set) var viewTotal = 0
    @Published var imageModel: ImageModelPreset = .qwenImage21Turbo_8bit
    @Published var lanModel: String?
    @Published private(set) var generation: MediaGenProgress?
    private var job: Task<Void, Never>?

    func cancel() { job?.cancel() }

    var status: String {
        if let generation { return "View \(viewNumber)/\(viewTotal) · \(generation.detailText)" }
        let n = progress ?? 0
        if viewTotal > 1 { return "Fitting view \(min(n + 1, viewTotal))/\(viewTotal)…" }
        return "Fitting portrait…"
    }

    private var hasPrompt: Bool { !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    var directFit: Bool { reference != nil && !hasPrompt && viewCount == .one && !hairStyle.needsScalp }
    var needsEditor: Bool { viewCount != .one || hairStyle.needsScalp || (hasPrompt && reference != nil) }

    func canGenerate(modelReady: Bool) -> Bool {
        guard progress == nil, hasPrompt || reference != nil else { return false }
        return directFit || (modelReady && (!needsEditor || imageModel.supportsReferenceEdit))
    }

    nonisolated static func avatarRequest(_ subject: String, model: ImageModelPreset, lanModel: String?, hair: GNMHairStyle = .automatic, reference: URL? = nil) -> ImageGenRequest? {
        let who = subject.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !who.isEmpty, model.variant != .mageFlowEditTurbo, reference == nil || model.supportsReferenceEdit else { return nil }
        let subject = reference == nil ? "Ultra-realistic studio casting photograph of one adult. " :
            "Edit the supplied portrait. Preserve this person's identity and facial features. "
        let prompt = subject + who + (hair == .automatic ? GNMHairChoice(prompt: who).style : hair).instruction
            + " Close head-and-shoulders portrait, facing directly into the camera, neutral relaxed expression, closed mouth, eyes open."
            + " Entire head visible with space above the skull, both ears and chin in frame. Unobstructed face, no glasses or headwear."
            + " Natural detailed skin texture, soft even frontal lighting, plain charcoal gray background. No text, no border."
        return ImageGenRequest(model: model, prompt: prompt, width: 896, height: 1120,
                               steps: model.settings(model.defaultQuality).steps, lanModelId: lanModel,
                               initImagePath: reference?.path, editMode: reference != nil)
    }

    func generate(_ images: ImageGenService, server: ServerManager) {
        guard canGenerate(modelReady: true) else { return }
        let model = imageModel, lan = lanModel, count = viewCount, photo = reference, description = prompt
        let choice = GNMHairChoice(hairStyle, prompt: description)
        let singlePhoto = directFit
        start(hair: choice.style == .original ? .original : .automatic) {
            guard GNMPortrait.installed else { throw GNMError.message("Install the GNM portrait pack to create an avatar.") }
            if let photo, !FileManager.default.isReadableFile(atPath: photo.path) {
                throw GNMError.message("Choose a readable reference photo.")
            }
            if let photo, singlePhoto { return [photo] }
            // Normalize phone formats and orientation before handing a reference to the image model.
            var reference = photo
            var temporary: URL?
            defer { if let temporary { try? FileManager.default.removeItem(at: temporary) } }
            if let photo, photo.pathExtension.lowercased() != "png" {
                let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
                try await Task.detached { try GNMViewCount.copyPNG(photo, to: url) }.value
                temporary = url
                reference = url
            }
            let anchor: URL
            self.viewTotal = count.imageCount(hair: choice.style)
            if let request = Self.avatarRequest(description, model: model, lanModel: lan, hair: choice.style, reference: reference) {
                self.viewNumber = 1
                let path = try await images.generateForAgent(request, server: server) { self.generation = $0 }
                anchor = URL(fileURLWithPath: path)
            } else if let reference { anchor = reference }
            else { throw GNMError.image }
            if count == .one && !model.supportsReferenceEdit { return [anchor] }
            var resolved = choice
            if choice.style == .automatic {
                let detected = await Task.detached {
                    guard let source = CGImageSourceCreateWithURL(anchor as CFURL, nil),
                          let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 480,
                            kCGImageSourceCreateThumbnailWithTransform: true] as CFDictionary) else { return GNMHairStyle.original }
                    return GNMGroom(images: [.front: image]).detected
                }.value
                resolved = choice.resolved(detected)
            }
            let hair = resolved.style
            self.viewTotal = count.imageCount(hair: hair)
            if count == .one && hair == .original { return [anchor] }
            let folder = URL(fileURLWithPath: images.imagesRoot).appendingPathComponent("Avatars")
                .appendingPathComponent(UUID().uuidString)
            return try await count.generate(master: anchor, model: model, lanModel: lan, images: images,
                server: server, hair: hair, folder: folder, useOriginal: true, color: resolved.color) { number, progress in
                self.viewNumber = number
                self.generation = progress
            }
        }
    }

    func loadSet(_ folder: URL) {
        let count = viewCount
        start(hair: hairStyle) { try count.files(in: folder) }
    }

    func changeHair(to selection: GNMHairStyle) {
        guard let source, source.lastPathComponent == "front.png", let renderer,
              let count = GNMViewCount(rawValue: renderer.viewCount) else { return }
        start(hair: selection, refit: true) { try count.files(in: source.deletingLastPathComponent()) }
    }

    private func start(hair: GNMHairStyle = .original, refit: Bool = false, _ resolve: @escaping @MainActor () async throws -> [URL]) {
        guard job == nil else { return }
        progress = 0
        error = nil
        job = Task { [self] in
            defer { progress = nil; generation = nil; job = nil; viewNumber = 0; viewTotal = 0 }
            do {
                try Task.checkCancellation()
                let urls = try await resolve()
                generation = nil
                viewTotal = urls.count
                try Task.checkCancellation()
                let tint = refit && hair != .automatic ? style.color : GNMHairColor.automatic
                let result = try await GNMReconstruction.load(urls, hair: hair, color: tint) { [self] count in
                    Task { @MainActor in
                        if self.progress != nil { self.progress = count }
                    }
                }
                try Task.checkCancellation()
                avatar = result
                style.color = result.renderer.style.color
                appliedHair = hair
                if !refit {
                    surface = .skin
                    edit = GNMEdit()
                }
                source = urls.first
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
    }

    func exportGLB() {
        guard let avatar else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Avatar.glb"
        panel.allowedContentTypes = [.init(filenameExtension: "glb") ?? .data]
        guard AppActivation.runModal(panel) == .OK, let url = panel.url else { return }
        do {
            let data = try avatar.renderer.glb(row: avatar.pose(edit))
            try data.write(to: url, options: .atomic)
            error = nil
        } catch { self.error = error.localizedDescription }
    }
}

struct GNMInspector<Content: View>: View {
    @ViewBuilder var content: () -> Content

    var body: some View {
        // A wide native picker can otherwise expand the scroll document past both insets.
        GeometryReader { panel in
            ScrollView {
                VStack(alignment: .leading, spacing: 16, content: content)
                    .frame(width: max(1, panel.size.width - 40), alignment: .leading)
                    .padding(20)
            }
        }
        .frame(minWidth: 344, idealWidth: 376, maxWidth: 420)
    }
}

struct GNMEditorView: View {
    @ObservedObject var editor: GNMEditor
    @State private var performance: GNMVoiceMotion.Frame?
    @EnvironmentObject private var server: ServerManager
    @EnvironmentObject private var downloads: DownloadManager
    @EnvironmentObject private var appState: AppState

    var body: some View {
        HSplitView {
            GNMInspector {
                if editor.progress != nil {
                    HStack {
                        ProgressView().controlSize(.small)
                        Text(editor.status).font(.app(.callout)).monospacedDigit()
                        Spacer()
                        Button { editor.cancel() } label: { Text("Cancel").font(.app(.body)) }
                    }
                } else {
                    promptControls
                }
                if let message = editor.error {
                    Text(message).foregroundStyle(.red).textSelection(.enabled)
                }
                if let avatar = editor.avatar, editor.progress == nil {
                    Divider()
                    DisclosureGroup("Appearance") { appearance.padding(.top, 8) }
                    DisclosureGroup("Expressions") { expressions(avatar).padding(.top, 8) }
                    DisclosureGroup("Voice") {
                        GNMVoicePanel(voice: appState.chatVoice, performance: $performance)
                            .padding(.top, 8)
                    }
                    Button { editor.exportGLB() } label: {
                        Label("Export GLB…", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                    }.controlSize(.large)
                }
            }
            if let avatar = editor.avatar {
                preview(avatar)
            } else if let photo = editor.reference {
                MediaImageView(url: photo, maxPixel: 1200, contentMode: .fit)
                    .padding(20).frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ContentUnavailableView("Avatar", systemImage: "person.crop.square",
                    description: Text("Describe a person or choose a reference photo to create a 3D head."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .font(.app(.body))
    }

    private func expressions(_ avatar: GNMReconstruction) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            if avatar.renderer.viewCount == 16 || avatar.head.hasOpenMouth {
                Picker("Preset", selection: Binding(get: { editor.edit.preset }, set: { angle in
                    editor.edit.preset = angle
                    editor.edit.presetDelta = avatar.head.preset(angle)
                })) {
                    Text("Original").tag(nil as GNMAngle?)
                    Text("Relax mouth").tag(GNMAngle.front as GNMAngle?)
                    if avatar.renderer.viewCount == 16 {
                        ForEach(Array(GNMAngle.allCases.dropFirst(7)), id: \.self) { angle in
                            Text(angle.rawValue.capitalized).tag(angle as GNMAngle?)
                        }
                    }
                }.disabled(performance != nil)
            }
            control("Head turn", $editor.edit.turn, -0.65...0.65, angle: true)
            control("Smile", $editor.edit.smile, 0...1)
            control("Jaw opening", $editor.edit.opening, 0...1)
            control("Eye closure", $editor.edit.closure, 0...1)
            control("Expression strength", $editor.edit.expression)
            Button { editor.edit = GNMEdit() } label: { Text("Reset expressions").font(.app(.body)) }
                .disabled(editor.edit == GNMEdit())
        }
    }

    private func preview(_ avatar: GNMReconstruction) -> some View {
        let renderer = avatar.renderer
        let row = previewPose(avatar)
        return VStack(spacing: 12) {
            Picker("Surface", selection: $editor.surface) {
                Text("Skin").tag(GNMEditor.Surface.skin)
                Text("Compare").tag(GNMEditor.Surface.compare)
                Text("Clay").tag(GNMEditor.Surface.clay)
            }
            .pickerStyle(.segmented).labelsHidden().frame(maxWidth: 320)
            if editor.surface != .clay {
                HStack(spacing: 10) {
                    if editor.surface == .compare {
                        VStack {
                            Text("Reference").font(.app(.caption))
                            Image(decorative: renderer.referenceImage ?? renderer.portrait.source, scale: 1)
                                .resizable().scaledToFit()
                                .clipShape(RoundedRectangle(cornerRadius: 10))
                        }.frame(maxWidth: .infinity)
                    }
                    VStack {
                        Text("3D · drag to orbit · double-click to reset").font(.app(.caption))
                        GNMSkinView(renderer: renderer, row: row, style: editor.style)
                            .aspectRatio(CGFloat(renderer.portrait.source.width) / CGFloat(renderer.portrait.source.height), contentMode: .fit)
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                            .id(ObjectIdentifier(renderer))
                    }.frame(maxWidth: .infinity)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                HStack {
                    Text("Drag to orbit").font(.app(.caption)).foregroundStyle(.secondary)
                    Spacer()
                    Toggle("Wireframe", isOn: $editor.wireframe).toggleStyle(.button)
                    Toggle("Landmarks", isOn: $editor.landmarks).toggleStyle(.button)
                }
                GNMViewport(head: avatar.head, row: row, wire: editor.wireframe, landmarks: editor.landmarks)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            }
            if let source = editor.source, renderer.viewCount > 1 {
                Button { NSWorkspace.shared.activateFileViewerSelecting([source]) } label: {
                    Text("\(renderer.viewCount) views · Show in Finder").font(.app(.caption))
                }
            }
        }
        .padding(16)
    }

    private func previewPose(_ avatar: GNMReconstruction) -> [Float] {
        var edit = editor.edit
        if performance != nil { edit.presetDelta = [] }
        var row = avatar.pose(edit)
        performance?.animate(avatar.head, row: &row)
        return row
    }

    private var appearance: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let renderer = editor.renderer, editor.source?.lastPathComponent == "front.png" {
                if renderer.canRestyle {
                    Picker("Scalp hair", selection: Binding(get: { editor.appliedHair }, set: {
                        editor.changeHair(to: $0)
                    })) {
                        ForEach(GNMHairStyle.allCases, id: \.self) { option in
                            Text(option == .automatic && editor.appliedHair == .automatic ? "Auto · " + renderer.hairStyle.rawValue : option.rawValue).tag(option)
                        }
                    }.pickerStyle(.menu)
                } else {
                    Text("Regenerate with a hair style to enable restyling.")
                        .font(.app(.caption)).foregroundStyle(.secondary)
                }
            }
            if editor.renderer?.hairStyle.hasFibers == true {
                Picker("Hair color", selection: $editor.style.color) {
                    ForEach(GNMHairColor.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                Slider(value: $editor.style.highlights, in: 0...1) { Text("Highlights").font(.app(.body)) }
            }
            Picker("Facial hair", selection: $editor.style.facial) {
                ForEach(GNMFacialHair.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            if editor.style.facial != .none {
                Picker("Facial hair color", selection: $editor.style.facialColor) {
                    ForEach(GNMHairColor.allCases.filter { $0 != .automatic }, id: \.self) { Text($0.rawValue).tag($0) }
                }
            }
            Toggle("Gaussian skin detail · Experimental", isOn: $editor.style.splats)
        }
    }

    private var promptControls: some View {
        let models = ImageModelPreset.all.filter { $0.variant != .mageFlowEditTurbo }
        let model = editor.imageModel
        let ready = editor.lanModel != nil || downloads.bundleReady(model.bundle)
        return VStack(alignment: .leading, spacing: 10) {
            Text("Describe your avatar").font(.app(.headline))
            TextField("Age, features, hair…", text: $editor.prompt, axis: .vertical)
                .lineLimit(2...5)
            HStack {
                if let photo = editor.reference {
                    MediaImageView(url: photo, maxPixel: 120)
                        .frame(width: 40, height: 48).clipShape(RoundedRectangle(cornerRadius: 6))
                    Button(action: chooseReference) {
                        Text(photo.lastPathComponent).lineLimit(1).truncationMode(.middle)
                    }.help("Replace reference photo")
                    Spacer()
                    Button { editor.reference = nil } label: { Image(systemName: "xmark.circle.fill") }
                        .buttonStyle(.plain).accessibilityLabel("Remove reference photo")
                } else {
                    Text("Reference photo").font(.app(.callout))
                    Spacer()
                    Button(action: chooseReference) { Label("Add…", systemImage: "plus") }
                }
            }
            VStack(alignment: .leading, spacing: 5) {
                Text("Views").font(.app(.callout))
                Picker("Views", selection: $editor.viewCount) {
                    ForEach(GNMViewCount.allCases, id: \.self) { count in
                        Text(count == .ultra ? "16 Ultra" : "\(count.rawValue)").tag(count)
                    }
                }.labelsHidden().pickerStyle(.segmented)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Picker("Hair", selection: $editor.hairStyle) {
                ForEach(GNMHairStyle.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.menu)
            if editor.viewCount == .ultra {
                Text("7 angles and 9 expressions for speech and emotion.")
                    .font(.app(.caption)).foregroundStyle(.secondary)
            }
            if !editor.directFit {
                MediaModelChooser.pane(
                    all: models,
                    onThisMac: CustomMediaModels.imagePresets(from: server.allModels).filter { $0.variant != .mageFlowEditTurbo },
                    capability: "image", selected: $editor.imageModel, lanModel: $editor.lanModel,
                    capabilityOf: { $0.capabilityLabel },
                    resolveCustom: { [models = server.allModels] in CustomMediaModels.imagePreset(for: $0, from: models) },
                    bundleOf: { $0.bundle }, downloads: downloads,
                    onDownloadFinished: { appState.refreshModels() }, persist: {})
                if !ready { BundleDownloadBar(bundle: model.bundle, showsStartButton: false) }
                if editor.needsEditor && !model.supportsReferenceEdit {
                    Text("Choose a model that edits photos, such as Qwen or Ming.")
                        .font(.app(.caption)).foregroundStyle(.orange)
                }
            }
            Button { editor.generate(appState.imageGen, server: server) } label: {
                Label("Generate Avatar", systemImage: "person.crop.square").frame(maxWidth: .infinity)
            }
            .controlSize(.large).buttonStyle(.borderedProminent)
            .disabled(!editor.canGenerate(modelReady: ready))
            Button(action: chooseSet) { Label("Open view folder…", systemImage: "folder").font(.app(.callout)) }
                .buttonStyle(.link)
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private func chooseSet() {
        let panel = OpenPanel.make()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Select a folder containing " + editor.viewCount.angles.map { $0.rawValue + ".png" }.joined(separator: ", ")
        if AppActivation.runModal(panel) == .OK, let url = panel.url { editor.loadSet(url) }
    }

    private func chooseReference() {
        let panel = OpenPanel.make()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if AppActivation.runModal(panel) == .OK, let url = panel.url { editor.reference = url }
    }

    private func control(_ title: String, _ gain: Binding<Float>, _ range: ClosedRange<Float> = 0...2, angle: Bool = false) -> some View {
        VStack(spacing: 5) {
            HStack {
                Text(title).font(.app(.body))
                Spacer()
                if angle {
                    Text("\(gain.wrappedValue * 180 / .pi, specifier: "%.0f")°").font(.app(.callout)).monospacedDigit()
                } else {
                    Text(gain.wrappedValue, format: .percent.precision(.fractionLength(0))).font(.app(.callout)).monospacedDigit()
                }
            }
            Slider(value: gain, in: range, step: 0.01).accessibilityLabel(title)
        }
    }

}

struct GNMViewport: NSViewRepresentable {
    let head: GNMHead
    let row: [Float]
    let wire: Bool
    var landmarks = false

    func makeNSView(context: Context) -> SCNView {
        let view = SCNView()
        view.scene = Self.scene()
        view.backgroundColor = NSColor(white: 0.085, alpha: 1)
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        view.defaultCameraController.target = SCNVector3(0, 0.25, 0)
        return view
    }

    func updateNSView(_ view: SCNView, context: Context) {
        view.scene?.rootNode.childNode(withName: "head", recursively: false)?.geometry = geometry()
    }

    static func scene() -> SCNScene {
        let scene = SCNScene()
        let head = SCNNode()
        head.name = "head"
        scene.rootNode.addChildNode(head)
        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.zNear = 0.01
        camera.camera?.fieldOfView = 35
        camera.position = SCNVector3(0, 0.25, 0.68)
        scene.rootNode.addChildNode(camera)
        func light(_ type: SCNLight.LightType, _ power: CGFloat, _ angles: SIMD3<Float>) {
            let node = SCNNode()
            node.light = SCNLight()
            node.light?.type = type
            node.light?.intensity = power
            node.simdEulerAngles = angles
            scene.rootNode.addChildNode(node)
        }
        light(.ambient, 270, .zero)
        light(.directional, 940, SIMD3(-0.55, -0.65, 0))
        light(.directional, 540, SIMD3(-0.3, 2.1, 0))
        return scene
    }

    func geometry() -> SCNGeometry {
        let points = head.pose(row)
        let indices = head.triangles
        let normals = GNMStellaRenderer.normals(points, indices)
        func source(_ vectors: [SIMD3<Float>], _ kind: SCNGeometrySource.Semantic) -> SCNGeometrySource {
            SCNGeometrySource(data: vectors.withUnsafeBytes { Data($0) }, semantic: kind,
                              vectorCount: vectors.count, usesFloatComponents: true,
                              componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0,
                              dataStride: MemoryLayout<SIMD3<Float>>.stride)
        }
        var elements = [SCNGeometryElement(indices: indices, primitiveType: .triangles)]
        let material = SCNMaterial()
        material.diffuse.contents = NSColor(calibratedRed: 0.75, green: 0.79, blue: 0.86, alpha: 1)
        material.fillMode = wire ? .lines : .fill
        material.isDoubleSided = true
        var materials = [material]
        if landmarks {
            let dots = SCNGeometryElement(indices: head.landmarks, primitiveType: .point)
            dots.pointSize = 0.0016
            dots.minimumPointScreenSpaceRadius = 2
            dots.maximumPointScreenSpaceRadius = 5
            let marker = SCNMaterial()
            marker.lightingModel = .constant
            marker.diffuse.contents = NSColor.systemBlue
            elements.append(dots)
            materials.append(marker)
        }
        let geometry = SCNGeometry(sources: [source(points, .vertex), source(normals, .normal)], elements: elements)
        geometry.materials = materials
        return geometry
    }
}

struct GNMSkinView: NSViewRepresentable {
    let renderer: GNMStellaRenderer
    let row: [Float]
    let style: GNMStyle

    func makeNSView(context: Context) -> Preview {
        let view = Preview(frame: .zero, device: renderer.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.depthStencilPixelFormat = .depth32Float
        view.renderer = renderer
        return view
    }

    func updateNSView(_ view: Preview, context: Context) {
        if view.row != row || view.style != style {
            view.style = style
            view.row = row
            view.needsDisplay = true
            if renderer.hasLongHair { view.settleHair() }
        }
    }

    final class Preview: MTKView {
        var renderer: GNMStellaRenderer?
        var row = [Float]()
        var style = GNMStyle()
        private var turn: Float = 0
        private var tilt: Float = 0
        private var settleUntil: Double = 0
        private var settling: Task<Void,Never>?

        func settleHair() {
            settleUntil = CACurrentMediaTime() + 0.7
            guard settling == nil else { return }
            settling = Task { @MainActor [weak self] in
                while let self, self.window != nil, CACurrentMediaTime() < self.settleUntil {
                    try? await Task.sleep(for: .milliseconds(33))
                    self.needsDisplay = true
                }
                self?.settling = nil
            }
        }

        override func mouseDown(with event: NSEvent) {
            if event.clickCount == 2 { turn = 0; tilt = 0; needsDisplay = true }
        }

        override func mouseDragged(with event: NSEvent) {
            turn = (turn - Float(event.deltaX) * 0.008).truncatingRemainder(dividingBy: 2 * .pi)
            tilt = max(-0.7, min(0.7, tilt + Float(event.deltaY) * 0.008))
            needsDisplay = true
        }

        override func draw(_ dirtyRect: NSRect) {
            guard let renderer, row.count == GNMHead.poseSize, currentRenderPassDescriptor != nil,
                  let drawable = currentDrawable, let depth = depthStencilTexture else { return }
            do {
                try renderer.draw(to: drawable.texture, depthTexture: depth, row: row, turn: turn,
                                  tilt: tilt, drawable: drawable)
            } catch { NSLog("GNM preview failed: %@", error.localizedDescription) }
        }
    }
}
