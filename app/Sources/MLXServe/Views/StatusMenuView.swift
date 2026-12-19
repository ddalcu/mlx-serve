import SwiftUI
import AppKit
import UniformTypeIdentifiers

/// Claude logo icon from the official Claude AI symbol SVG.
struct ClaudeIcon: View {
    var size: CGFloat = 14

    var body: some View {
        ClaudeShape()
            .frame(width: size, height: size)
    }
}

private struct ClaudeShape: Shape {
    // SVG path coordinates from the official Claude AI symbol (1200x1200 viewBox).
    // One M, many L, one C, one Z — stored as (x,y) pairs for compact code.
    private static let points: [(CGFloat, CGFloat)] = [
        (233.96, 800.21), (468.64, 668.54), (472.59, 657.10), (468.64, 650.74),
        (457.21, 650.74), (417.99, 648.32), (283.89, 644.70), (167.60, 639.87),
        (54.93, 633.83), (26.58, 627.79), (0, 592.75), (2.74, 575.28),
        (26.58, 559.25), (60.72, 562.23), (136.19, 567.38), (249.42, 575.19),
        (331.57, 580.03), (453.26, 592.67), (472.59, 592.67), (475.33, 584.86),
        (468.72, 580.03), (463.57, 575.19), (346.39, 495.79), (219.54, 411.87),
        (153.10, 363.54), (117.18, 339.06), (99.06, 316.11), (91.25, 266.01),
        (123.87, 230.09), (167.68, 233.07), (178.87, 236.05), (223.25, 270.20),
        (318.04, 343.57), (441.83, 434.74), (459.95, 449.80), (467.19, 444.64),
        (468.08, 441.02), (459.95, 427.41), (392.62, 305.72), (320.78, 181.93),
        (288.81, 130.63), (280.35, 99.87),
    ]
    // C 277.37 87.22 275.19 76.59 275.19 63.62 (cubic bezier)
    private static let curveEnd: (c1: (CGFloat, CGFloat), c2: (CGFloat, CGFloat), to: (CGFloat, CGFloat)) =
        ((277.37, 87.22), (275.19, 76.59), (275.19, 63.62))
    private static let points2: [(CGFloat, CGFloat)] = [
        (312.32, 13.21), (332.86, 6.60), (382.39, 13.21), (403.25, 31.33),
        (434.01, 101.72), (483.87, 212.54), (561.18, 363.22), (583.81, 407.92),
        (595.89, 449.32), (600.40, 461.96), (608.21, 461.96), (608.21, 454.71),
        (614.58, 369.83), (626.34, 265.61), (637.77, 131.52), (641.72, 93.75),
        (660.40, 48.48), (697.53, 24.00), (726.52, 37.85), (750.36, 72.00),
        (747.06, 94.07), (732.89, 186.20), (705.10, 330.52), (686.98, 427.17),
        (697.53, 427.17), (709.61, 415.09), (758.50, 350.17), (840.64, 247.49),
        (876.89, 206.74), (919.17, 161.72), (946.31, 140.30), (997.61, 140.30),
        (1035.38, 196.43), (1018.47, 254.42), (965.64, 321.42), (921.83, 378.20),
        (859.01, 462.77), (819.79, 530.42), (823.41, 535.81), (832.75, 534.93),
        (974.66, 504.72), (1051.33, 490.87), (1142.82, 475.17), (1184.21, 494.50),
        (1188.72, 514.15), (1172.46, 554.34), (1074.60, 578.50), (959.84, 601.45),
        (788.94, 641.88), (786.85, 643.41), (789.26, 646.39), (866.26, 653.64),
        (899.19, 655.41), (979.81, 655.41), (1129.93, 666.60), (1169.15, 692.54),
        (1192.67, 724.27), (1188.72, 748.43), (1128.32, 779.19), (1046.82, 759.87),
        (856.59, 714.60), (791.36, 698.34), (782.34, 698.34), (782.34, 703.73),
        (836.70, 756.89), (936.32, 846.85), (1061.07, 962.82), (1067.44, 991.49),
        (1051.41, 1014.12), (1034.50, 1011.70), (924.89, 929.23), (882.60, 892.11),
        (786.85, 811.49), (780.48, 811.49), (780.48, 819.95), (802.55, 852.24),
        (919.09, 1027.41), (925.13, 1081.13), (916.67, 1098.60), (886.47, 1109.15),
        (853.29, 1103.11), (785.07, 1007.36), (714.68, 899.52), (657.91, 802.87),
        (650.98, 806.82), (617.48, 1167.70), (601.77, 1186.15), (565.53, 1200.00),
        (535.33, 1177.05), (519.30, 1139.92), (535.33, 1066.55), (554.66, 970.79),
        (570.36, 894.68), (584.54, 800.13), (593.00, 768.72), (592.43, 766.63),
        (585.50, 767.52), (514.23, 865.37), (405.83, 1011.87), (320.05, 1103.68),
        (299.52, 1111.81), (263.92, 1093.37), (267.22, 1060.43), (287.11, 1031.11),
        (405.83, 880.11), (477.42, 786.52), (523.65, 732.48), (523.33, 724.67),
        (520.59, 724.67), (205.29, 929.40), (149.15, 936.64), (125.00, 914.01),
        (127.97, 876.89), (139.41, 864.81), (234.20, 799.57),
    ]

    func path(in rect: CGRect) -> Path {
        let sx = rect.width / 1200
        let sy = rect.height / 1200

        var p = Path()
        let first = Self.points[0]
        p.move(to: CGPoint(x: first.0 * sx, y: first.1 * sy))

        for pt in Self.points.dropFirst() {
            p.addLine(to: CGPoint(x: pt.0 * sx, y: pt.1 * sy))
        }

        let c = Self.curveEnd
        p.addCurve(
            to: CGPoint(x: c.to.0 * sx, y: c.to.1 * sy),
            control1: CGPoint(x: c.c1.0 * sx, y: c.c1.1 * sy),
            control2: CGPoint(x: c.c2.0 * sx, y: c.c2.1 * sy)
        )

        for pt in Self.points2 {
            p.addLine(to: CGPoint(x: pt.0 * sx, y: pt.1 * sy))
        }

        p.closeSubpath()
        return p
    }
}

/// The native media-generation tools (image / video / audio) shown in the
/// "Experiments" section of the menu popover. Pure data (no SwiftUI) so the
/// section's membership, ordering, and help text stay unit-testable. Kept in
/// sync with `GenExperimentTests`.
enum GenExperiment: String, CaseIterable, Identifiable {
    case templates, image, video, audio, model3d

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .templates: "sparkles.rectangle.stack"
        case .image: "photo.on.rectangle.angled"
        case .video: "film.stack"
        case .audio: "waveform"
        case .model3d: "cube.transparent"
        }
    }

    var title: String {
        switch self {
        case .templates: "Quick Create"
        case .image: "Image"
        case .video: "Video"
        case .audio: "Audio"
        case .model3d: "3D"
        }
    }

    /// Tooltip for the tile.
    var help: String {
        switch self {
        case .templates: "One-tap videos, pictures and songs starring your people and pets"
        case .image: "Image Generation (FLUX.2 / Krea-2)"
        case .video: "Video Generation (LTX-Video 2.3)"
        case .audio: "Audio Generation — voice cloning & music"
        case .model3d: "3D Generation — photo to mesh (Hunyuan3D 2.1)"
        }
    }
}

/// Whether the tray panel's "no models yet" message should show, in place of
/// the model picker + Start Server controls. Checked against the
/// CHAT-PICKABLE subset, not the raw list — a Mac with only media/drafter
/// downloads has a non-empty `localModels` but nothing the picker can
/// actually offer, which used to fall through to a broken empty dropdown
/// instead of this message. LAN-discovered chat models count as usable: a
/// Mac with nothing downloaded can still chat on a peer's model. Pure so
/// it's unit-tested without SwiftUI.
func trayHasNoUsableModels(_ localModels: [LocalModel], lanChatModelCount: Int = 0) -> Bool {
    lanChatModelCount == 0 && !localModels.contains { $0.isChatPickable }
}

struct StatusMenuView: View {
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var server: ServerManager
    @EnvironmentObject var downloads: DownloadManager
    @ObservedObject private var music = MusicTransport.shared
    @State private var showDownloads = false
    /// Slot ids with an unload in flight (the eject button becomes a spinner —
    /// an unload can take seconds while the server drains a running request).
    @State private var unloadingIds: Set<String> = []
    /// The model slot whose name was just copied — flips its copy icon to a
    /// checkmark for 1.5 s, then reverts (mirrors the endpoint-copy feedback).
    @State private var copiedModelName: String?
    let openChat: () -> Void
    let openModelBrowser: () -> Void
    let openImageGen: () -> Void
    let openVideoGen: () -> Void
    let openAudioGen: () -> Void
    let openModel3DGen: () -> Void
    var openTemplates: () -> Void = {}
    let openSettings: () -> Void
    let openServerLog: () -> Void
    var openModelSettings: () -> Void = {}
    var openAgents: () -> Void = {}
    var openBenchmarks: () -> Void = {}

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header

            // Update card — shows a newer release from the daily GitHub check,
            // or the live phase of a check the user started from the tray
            // (checking / up to date / failed), so a manual check always has
            // somewhere to report. A self-observing subview so updater phase
            // changes re-render only this row, which is also why it sits
            // OUTSIDE the spaced stack below: a subview that renders nothing
            // still claims a slot, and the section gap would double when there
            // is nothing to say (i.e. almost always). It carries its own bottom
            // gap.
            UpdateTrayRow(updates: appState.updates)
                .padding(.horizontal, TrayMetrics.gutter)

            // Sections are separated by whitespace and grouped into cards —
            // the panel used to carry a full-width Divider between every one of
            // them, which flattened the hierarchy into a stack of equals.
            VStack(alignment: .leading, spacing: TrayMetrics.sectionSpacing) {
                serverSection

                musicSection

                if case .running = server.status {
                    residencySection
                }

                mediaSection

                utilitiesSection

                featuresSection
            }
            .padding(.horizontal, TrayMetrics.gutter)
            .padding(.bottom, 12)

            footer
        }
        .frame(width: TrayMetrics.width)
        // Drive ServerManager's /props live-polling from the popover's
        // visibility: poll on open, idle on close. SwiftUI's MenuBarExtra
        // (.window style) fires onAppear when the popover shows and
        // onDisappear when it dismisses — perfect hook for "user is or isn't
        // looking at the GPU-memory bar".
        .onAppear { server.setMenuVisible(true) }
        .onDisappear { server.setMenuVisible(false) }
    }

    // MARK: - Header

    /// App name + version, the single status chip, and Settings.
    private var header: some View {
        HStack(spacing: 8) {
            Text("MLX-Serve")
                .font(.app(.headline))
            Text(L10n.text(Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""))
                .font(.app(.caption))
                .foregroundStyle(.tertiary)
            Spacer(minLength: 6)
            TrayStatusChip(status: server.status)
            Button { openSettings() } label: {
                Image(systemName: "gearshape")
                    .font(.app(.body, weight: .medium))
                    .foregroundStyle(.secondary)
                    .frame(width: 22, height: 22)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Settings")
        }
        .padding(.horizontal, TrayMetrics.gutter)
        .padding(.top, 12)
        .padding(.bottom, 12)
    }

    // MARK: - Server

    private var hasNoUsableModels: Bool {
        trayHasNoUsableModels(appState.localModels,
                              lanChatModelCount: server.lanModels(capability: "chat").count)
    }

    private var serverSection: some View {
        VStack(alignment: .leading, spacing: TrayMetrics.rowSpacing) {
            HStack(spacing: 8) {
                TraySectionHeader(title: "Server").fixedSize()
                Spacer(minLength: 0)
            }
            TrayCard {
                if hasNoUsableModels {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("No models yet")
                            .font(.app(.subheadline).weight(.medium))
                        Text("Download a model below to start chatting.")
                            .font(.app(.caption))
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    HStack(spacing: 6) {
                        modelPicker
                        Button { openModelSettings() } label: {
                            Image(systemName: "slider.horizontal.3")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.regular)
                        .disabled(appState.selectedModelPath.isEmpty || server.lanChatModelId != nil || appState.useAppleModel)
                        .help("Model Settings for the selected model (context, KV cache, MTP)")
                    }
                    serverControls

                    // Show error details
                    if case .error = server.status, !server.lastError.isEmpty {
                        Text(L10n.text(server.lastError))
                            .font(.app(.caption2))
                            .foregroundStyle(.red)
                            .lineLimit(4)
                            .textSelection(.enabled)
                    }
                }
            }
        }
    }

    /// Hide drafter checkpoints (they pair with a base model via the Drafter
    /// toggle in Settings) and media / non-chat models (LTX, bert encoders) —
    /// not loadable as the server's primary chat model. The empty-state check
    /// must use THIS filtered set, not the raw `localModels` — a Mac with only
    /// media/drafter downloads has a non-empty `localModels` but nothing the
    /// picker can actually offer, which used to render a broken empty dropdown
    /// instead of the "No models yet" message.
    @ViewBuilder
    private func localModelSection(_ title: String, models: [LocalModel], dupNames: Set<String>) -> some View {
        if !models.isEmpty {
            Section(L10n.text(title)) {
                ForEach(models) { model in
                    Text(L10n.text(modelPickerLabel(model, dupNames: dupNames))).font(.app(.body)).tag(model.path)
                }
            }
        }
    }

    @ViewBuilder
    private func lanModelSection(_ title: String, models: [ModelInfo]) -> some View {
        if !models.isEmpty {
            Section(L10n.text(title)) {
                ForEach(models, id: \.name) { m in
                    Text(L10n.text(m.lanDisplayName)).font(.app(.body)).tag("lan:\(m.name)")
                }
            }
        }
    }

    private var modelPicker: some View {
        let pickable = appState.localModels.filter { $0.isChatPickable }
        // macOS .menu Pickers key the checkmark by item TITLE — two
        // same-named rows (one GGUF, one MLX) both rendered selected.
        // Suffix duplicated names with the engine tag so titles stay unique.
        let dupNames = LocalModel.duplicateNames(in: pickable)
        let lanChat = server.lanModels(capability: "chat")
        return Picker("Model", selection: trayModelSelection) {
            localModelSection("MLX-Serve Models", models: pickable.filter { $0.source == .mlxServe }, dupNames: dupNames)
            localModelSection(LocalModelSource.lmStudio.sectionTitle, models: pickable.filter { $0.source == .lmStudio }, dupNames: dupNames)
            localModelSection(LocalModelSource.mtplx.sectionTitle, models: pickable.filter { $0.source == .mtplx }, dupNames: dupNames)
            localModelSection(LocalModelSource.osaurus.sectionTitle, models: pickable.filter { $0.source == .osaurus }, dupNames: dupNames)
            localModelSection("Hugging Face Cache", models: pickable.filter { $0.source == .huggingFace }, dupNames: dupNames)
            localModelSection("Custom Folder", models: pickable.filter { $0.source == .custom }, dupNames: dupNames)
            // Chat models other Macs share on this network (server running with
            // LAN discovery on). Tags are "lan:"-prefixed so they can't collide
            // with paths.
            lanModelSection(ModelPalette.networkSection, models: lanChat.filter { $0.provider == nil })
            lanModelSection(ModelPalette.providersSection, models: lanChat.filter { $0.provider != nil })
            if case .available = AppleFoundationChat.availability {
                Section(L10n.text(ModelPalette.onDeviceSection)) {
                    Text(L10n.text(AppleFoundationChat.displayName)).font(.app(.body)).tag(ChatModelSelection.appleTag)
                }
            }
        }
        .labelsHidden()
        .pickerStyle(.menu).font(.app(.body))
    }

    /// The one state-driven action, plus the log window.
    private var serverControls: some View {
        // A hot-load stays `.running`, so the button reads `loadingModelPath` as the chat pill does.
        let control = ServerControlButtonPresentation(
            status: server.status,
            loadsModel: StartupModelChoice.trayStartLoadsModel(
                loadModelAtStart: appState.loadModelAtStart,
                selectedModelPath: appState.selectedModelPath),
            isLoadingModel: appState.loadingModelPath != nil)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                serverPrimaryButton(control)

                Button {
                    openServerLog()
                } label: {
                    Image(systemName: "macwindow.on.rectangle")
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)
                .help("Open Server Log in a separate window (easier copy/paste)")
            }
            ModelLoadProgressRow()
        }
    }

    @ViewBuilder
    private func serverPrimaryButton(_ control: ServerControlButtonPresentation) -> some View {
        let button = Button {
            if server.status == .running || server.status == .starting {
                server.stop()
            } else {
                appState.startServer(loadingSelection: appState.loadModelAtStart)
            }
        } label: {
            HStack(spacing: 8) {
                if control.showsProgress {
                    ProgressView()
                        .controlSize(.small)
                } else if let systemImageName = control.systemImageName {
                    Image(systemName: systemImageName)
                }
                Text(L10n.text(control.title)).font(.app(.body))
            }
            .frame(maxWidth: .infinity)
        }
        .tint(control.tint.color)
        .controlSize(.regular)
        .help(L10n.text(control.help))

        if control.isProminent {
            button.buttonStyle(.borderedProminent)
        } else {
            button.buttonStyle(.bordered)
        }
    }

    /// The engine the resident chat model runs on, as the SERVER reports it;
    /// before a load, the file-type guess for the selected model.
    // MARK: - Music

    /// The Music tab's track while it plays, pauses or a station is on air.
    @ViewBuilder private var musicSection: some View {
        if let track = music.track {
            VStack(alignment: .leading, spacing: TrayMetrics.rowSpacing) {
                TraySectionHeader(title: track.radioOn ? "AI Radio" : "Now Playing")
                TrayCard {
                    HStack(spacing: 8) {
                        Button {
                            UserDefaults.standard.set(AudioGenView.Tab.music.rawValue, forKey: "audioGenTab")
                            openAudioGen()
                        } label: {
                            Text(verbatim: track.title)
                                .font(.app(.body))
                                .lineLimit(1)
                                .truncationMode(.tail)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help("Open the Music tab")
                        transportButton("backward.fill", .previous, track,
                                        help: track.radioOn ? "AI Radio picks the next track" : "Previous track")
                        transportButton(track.playing ? "pause.fill" : "play.fill", .playPause, track,
                                        help: track.playing ? "Pause" : "Play")
                        transportButton("forward.fill", .next, track, help: "Next track")
                    }
                }
            }
        }
    }

    /// A locked key stays drawn, dimmed, so its tooltip can say why.
    private func transportButton(_ icon: String, _ key: DeckKey, _ track: MusicTransport.Track, help: String) -> some View {
        let locked = key.isLocked(radioOn: track.radioOn)
        return Button { music.press(key) } label: {
            Image(systemName: icon)
                .font(.app(.body))
                .foregroundStyle(locked ? HierarchicalShapeStyle.tertiary : .primary)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(L10n.text(help))
    }

    // MARK: - What's resident, and what it costs

    /// Resident model slots and the memory meter in ONE card: "what is loaded"
    /// and "what that leaves you" are the same question, and the old layout put
    /// a section header between them.
    private var residencySection: some View {
        // Model slots — one row per RESIDENT registry entry (chat,
        // image/video/audio gen, embeddings), each with an eject button that
        // frees its memory. Unloaded stubs are hidden.
        let loadedModels = server.residentModels
        return VStack(alignment: .leading, spacing: TrayMetrics.rowSpacing) {
            TraySectionHeader(title: "In Memory",
                              detail: loadedModels.count > 1 ? L10n.format("%lld models", loadedModels.count) : nil)
            TrayCard {
                let helping = ClusterWorker.part(of: appState.clusterWorker.state) != nil
                if loadedModels.isEmpty && !helping {
                    Text("None loaded — models load on demand")
                        .font(.app(.caption))
                        .foregroundStyle(.secondary)
                }
                ForEach(loadedModels, id: \.name) { info in
                    modelSlotRow(info)
                }
                WorkerPartRow(worker: appState.clusterWorker)

                if let mem = server.memoryInfo {
                    if !loadedModels.isEmpty {
                        TrayRowSeparator()
                    }
                    // Shared meter — the same bar the Recommended pane and
                    // welcome screen show.
                    // A Thunderbolt worker's part lives in its own process, beside the server's.
                    MemoryMeter(
                        gpuBytes: mem.activeBytes + appState.clusterWorker.residentBytes,
                        gpuLabel: mem.gpuMemoryLabel,
                        availableBytes: mem.availableBytes,
                        totalBytes: Int64(ProcessInfo.processInfo.physicalMemory),
                        gpuLimitBytes: mem.gpuLimitBytes,
                        breakdown: mem.gpuBreakdown
                    )
                }
                TrayThroughputRows(usage: server.usage)
            }
        }
    }

    // MARK: - Media generation

    /// Native media-generation tools. Tiles rather than a row of bordered pills:
    /// four labelled pills at this width needed `minimumScaleFactor(0.7)` to
    /// fit, which is a layout admitting it has overflowed.
    private var mediaSection: some View {
        VStack(alignment: .leading, spacing: TrayMetrics.rowSpacing) {
            TraySectionHeader(title: "Media Generation")
            HStack(spacing: 6) {
                ForEach(GenExperiment.allCases) { exp in
                    TrayTile(icon: exp.icon, title: exp.title, help: exp.help) { open(exp) }
                }
            }
        }
    }

    // MARK: - Utilities (endpoints + downloads)

    /// Two disclosure rows that share one card. Both are "open this when you
    /// need it" surfaces, and both keep their sibling action button on the
    /// header row — reaching the Model Browser must not require first expanding
    /// a curated download list you may not care about. The button is a sibling
    /// of the disclosure, never nested in its label, so the two targets stay
    /// distinct.
    private var utilitiesSection: some View {
        TrayCard {
            if case .running = server.status {
                // The Web UI button rides the header row; the console at `/` works with or without metrics.
                EndpointsSection(baseURL: server.baseURL)
                TrayRowSeparator()
            }

            TrayDisclosureHeader(title: "Download Models", isExpanded: $showDownloads) {
                TrayAccessoryButton(title: "Browse", icon: "magnifyingglass",
                                    help: "Open the Model Browser") {
                    openModelBrowser()
                }
            }
            if showDownloads {
                ModelDownloadView()
                    .environmentObject(downloads)
                    .environmentObject(appState)
            }
        }
    }

    // MARK: - Always-on features

    /// Voice, the Quick Launcher and the Agent Sandbox are the same kind of
    /// thing — a capability you switch on or step into — so they share one card
    /// and one row shape (`TrayFeatureRow`). They used to be three sections with
    /// three different layouts separated by dividers.
    private var featuresSection: some View {
        TrayCard {
            // Persistent, window-independent voice assistant. Toggle it on and
            // talk hands-free with no chat window.
            VoiceTrayPanel(voice: appState.voice, openAgents: openAgents)

            TrayRowSeparator()

            // Spotlight-style ⌃Space prompt panel, summonable from any app
            // while MLX Core runs in the tray.
            QuickLauncherTrayRow()

            TrayRowSeparator()

            TranscriptTrayRow()
        }
    }

    // MARK: - Footer

    /// Chat, Benchmark, Claude Code & Quit — the panel's exits, on their own bar so
    /// they read as chrome rather than as one more section. Same tiles as the
    /// Media Generation row: one shape for everything you can open from here.
    private var footer: some View {
        VStack(spacing: 0) {
            Divider()
            HStack(spacing: 6) {
                TrayTile(icon: "bubble.left.and.bubble.right", title: "Chat",
                         help: "Open the chat window") { openChat() }

                // Tasks moved to the chat sidebar; the benchmark loads its own
                // model, so the tile needs no running server.
                TrayTile(icon: "speedometer", title: "Benchmark",
                         help: "Benchmark this Mac and compare with the community") { openBenchmarks() }

                // The App Store build can't detect or launch other apps'
                // CLIs, so its Code button shows copy-paste terminal
                // instructions instead — the app only displays text, the
                // user runs it (CLISetupInstructions). The DMG build keeps
                // the one-click launcher.
                if BuildFeatures.current.cliLauncher {
                    CLILauncherButton(
                        baseURL: server.baseURL,
                        servedModelId: server.chatModelId ?? "mlx-serve",
                        serverContextLength: server.chatModelInfo?.contextLength,
                        models: server.allModels,
                        isEnabled: server.status == .running,
                        openSandboxAgent: { appState.startTerminal(agentId: $0) },
                        openHostCLI: { appState.startTerminal(hostCLI: $0) }
                    )
                } else {
                    CLISetupInstructionsButton(
                        baseURL: server.baseURL,
                        servedModelId: server.chatModelId ?? "mlx-serve",
                        serverBudget: server.chatModelInfo?.agentBudget,
                        isEnabled: server.status == .running
                    )
                }

                // Named and red: the bare power glyph read as "stop the
                // server", which is the control directly above it.
                TrayTile(icon: "power", title: "Quit",
                         help: "Quit MLX-Serve — stops the server and closes the app",
                         tint: .red) {
                    server.stop()
                    NSApplication.shared.terminate(nil)
                }
            }
            .padding(.horizontal, TrayMetrics.gutter)
            .padding(.vertical, 10)
        }
        .background(Color.primary.opacity(0.03))
    }

    /// Route a media tile to its window opener.
    private func open(_ exp: GenExperiment) {
        switch exp {
        case .templates: openTemplates()
        case .image: openImageGen()
        case .video: openVideoGen()
        case .audio: openAudioGen()
        case .model3d: openModel3DGen()
        }
    }

    /// The one tray picker drives BOTH selections: a local model path (the
    /// existing `selectedModelPath` flow: launch/hot-switch) or a LAN model
    /// ("lan:<id>@<peer>" tags — recorded on the ServerManager and carried by
    /// every chat request; the local server proxies it to the hosting Mac).
    /// Picking a local model always clears the LAN choice.
    /// Tag semantics live in `ChatModelSelection`, shared with the chat window's
    /// toolbar picker — two copies is how one surface silently stops honouring a
    /// LAN selection.
    private var trayModelSelection: Binding<String> {
        Binding(
            get: { ChatModelSelection.tag(localPath: appState.selectedModelPath,
                                          lanChatModelId: server.lanChatModelId,
                                          apple: appState.useAppleModel) },
            // Applying a pick is `AppState.applyChatModelPick` — one method,
            // shared with the chat window's pill and the ⌘L palette.
            set: { picked in appState.applyChatModelPick(picked) }
        )
    }

    private func modelPickerLabel(_ model: LocalModel, dupNames: Set<String>) -> String {
        // `displayLabel`, not `name`: a GGUF repo ships several quants and each
        // is its own row here, so the row has to say WHICH quant it loads
        // ("unsloth/Qwen3.5-4B-GGUF · Q4_K_M") — sibling quants share a name.
        var label = model.displayLabel
        if dupNames.contains(label) {
            label += " · \(model.engine.shortLabel)"
        }
        return label
    }

    /// One resident-model slot: modality icon, the whole name, copy and eject buttons; beneath it
    /// the badges (quant, engine, KV, spec-decode) and the resident size.
    @ViewBuilder
    private func modelSlotRow(_ info: ModelInfo) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Image(systemName: info.slotKind.icon)
                    .font(.app(.caption))
                    .foregroundStyle(.secondary)
                    .frame(width: 16)
                    .help(L10n.text(info.slotKind.label))
                Text(info.name)
                    .font(.app(.caption).monospaced())
                    .lineLimit(2)
                    .truncationMode(.middle)
                    .fixedSize(horizontal: false, vertical: true)
                    .help(info.slotKind == .chat
                          ? L10n.format("%@ — %lld layers, %lld-dim",
                                        L10n.text(info.slotKind.label), Int64(info.layers), Int64(info.hiddenSize))
                          : L10n.text(info.slotKind.label))
                let paired = server.cluster.map { $0.joined && $0.serves(info.name) } ?? false
                if paired {
                    ThunderboltBadge()
                        .help(L10n.text("Runs across the two Macs of a Thunderbolt pair; unloading it frees it on both."))
                }
                Spacer(minLength: 4)
                // Copy the model's full name/id to the clipboard (paste into a curl,
                // a config file, etc.).
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(info.name, forType: .string)
                    copiedModelName = info.name
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                        if copiedModelName == info.name { copiedModelName = nil }
                    }
                } label: {
                    Image(systemName: copiedModelName == info.name ? "checkmark" : "doc.on.doc")
                        .font(.app(.caption2))
                }
                .buttonStyle(.borderless)
                .foregroundStyle(copiedModelName == info.name ? .green : .secondary)
                .help("Copy model name")
                if unloadingIds.contains(info.name) {
                    ProgressView()
                        .controlSize(.mini)
                        .help("Unloading — waits for any running request to finish")
                } else {
                    Button {
                        unloadSlot(info.name)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.app(.caption))
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                    .help("Unload from memory (the model reloads on its next use)")
                }
            }
            HStack(spacing: 6) {
                Spacer()
                if info.quantBits > 0 {
                    Text("\(info.quantBits)-bit")
                        .font(.app(.caption2).weight(.semibold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(.quaternary)
                        .clipShape(Capsule())
                }
                let ane = info.engineBadge == "ANE"
                Text(verbatim: info.engineBadge)
                    .font(.app(.caption2).weight(.semibold))
                    .foregroundStyle(ane ? Color.purple : Color.secondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(ane ? Color.purple.opacity(0.15) : Color.secondary.opacity(0.15))
                    .clipShape(Capsule())
                    .help("Engine serving this model")
                if let kv = info.kvBadge {
                    Text(kv)
                        .font(.app(.caption2).weight(.semibold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(.quaternary)
                        .clipShape(Capsule())
                        .help("KV cache stored at \(info.kvQuant)-bit")
                }
                // Speculative-decoding speedup badge (DFlash family / MTP / drafter).
                if let badge = info.specDecodeBadge {
                    Text(L10n.text(badge))
                        .font(.app(.caption2).weight(.semibold))
                        .foregroundStyle(.green)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.green.opacity(0.15))
                        .clipShape(Capsule())
                        .help(badge == "+MTP"
                              ? L10n.text("Native multi-token-prediction head loaded — faster decode via speculative decoding")
                              : L10n.format("%@ loaded — faster decode via speculative decoding",
                                            info.drafterStone?.label ?? L10n.text("Assistant drafter")))
                }
                if info.bytesResident > 0 {
                    Text(MemoryInfo.format(Int64(clamping: info.bytesResident)))
                        .font(.app(.caption2).monospaced())
                        .foregroundStyle(.tertiary)
                }
            }
        }
    }

    /// Eject a resident model. The server marks the entry evicting, waits for
    /// in-flight requests to drain, frees it on the inference thread, and the
    /// registry keeps the stub — the next request that targets it reloads.
    private func unloadSlot(_ id: String) {
        unloadingIds.insert(id)
        Task {
            try? await server.unloadModel(id: id)
            unloadingIds.remove(id)
        }
    }
}

/// In-app update card for the tray menu. It renders whenever there is
/// something to say: a newer GitHub release from the daily `UpdateChecker`
/// run, OR a non-idle phase from a check the user started here. That second
/// half is the point of the card existing in the tray at all — `.checking`,
/// `.upToDate` and `.failed` used to be indistinguishable from idle, because
/// the row was gated on `available` alone and a user-initiated check usually
/// finds nothing. The install button downloads the notarized DMG, swaps the
/// installed bundle, and relaunches; failures render inline.
struct UpdateTrayRow: View {
    @ObservedObject var updates: UpdateChecker

    private var isBusy: Bool {
        switch updates.phase {
        case .checking, .downloading, .installing: return true
        default: return false
        }
    }

    /// One line that carries both the version in play and what is happening.
    private var statusLine: String {
        if let update = updates.available {
            switch updates.phase {
            case .downloading: return L10n.format("Downloading MLX-Serve v%@…", update.version)
            case .installing: return L10n.format("Installing MLX-Serve v%@…", update.version)
            default: return L10n.format("MLX-Serve v%@ is available", update.version)
            }
        }
        switch updates.phase {
        case .checking: return L10n.text("Checking for updates…")
        case .upToDate: return L10n.format("v%@ is up to date", updates.currentVersion)
        case .failed: return L10n.text("Update check failed")
        case .downloading: return L10n.text("Downloading update…")
        case .installing: return L10n.text("Installing update…")
        case .idle: return "v\(updates.currentVersion)"
        }
    }

    var body: some View {
        if updates.available != nil || updates.phase != .idle {
            // A tinted card, not a banner with its own divider: it's the one
            // thing in the panel that wants to be noticed, and tint is how the
            // rest of the design says "look here".
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Image(systemName: updates.available == nil
                          ? "arrow.triangle.2.circlepath" : "sparkles")
                        .foregroundStyle(updates.available == nil ? Color.secondary : Color.blue)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(statusLine)
                            .font(.app(.subheadline).weight(.medium))
                        if case .failed(let message) = updates.phase {
                            Text(message)
                                .font(.app(.caption2))
                                .foregroundStyle(.red)
                                .lineLimit(3)
                                .textSelection(.enabled)
                        } else if let update = updates.available, let page = update.releasePageURL {
                            Link("Release notes", destination: page)
                                .font(.app(.caption2))
                        }
                    }
                    Spacer()
                    trailingControl
                }
                if case .downloading(let fraction) = updates.phase {
                    ProgressView(value: max(0, min(1, fraction)))
                        .progressViewStyle(.linear)
                }
                if case .installing = updates.phase {
                    Text("Installing — the app will relaunch")
                        .font(.app(.caption2))
                        .foregroundStyle(.secondary)
                }
                HStack(spacing: 6) {
                    if let relative = UpdateChecker.relativeLastCheck(
                        now: Date(), last: updates.lastCheck) {
                        Text(L10n.format("Last checked %@", relative))
                            .font(.app(.caption2))
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                    if !isBusy {
                        Button("Check Now") {
                            Task { await updates.check(userInitiated: true) }
                        }
                        .buttonStyle(.plain)
                        .font(.app(.caption2))
                        .foregroundStyle(.blue)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(TrayMetrics.cardPadding)
            .background(
                RoundedRectangle(cornerRadius: TrayMetrics.cardRadius, style: .continuous)
                    .fill((updates.available == nil ? Color.primary : Color.blue).opacity(0.12))
            )
            .overlay(
                RoundedRectangle(cornerRadius: TrayMetrics.cardRadius, style: .continuous)
                    .strokeBorder(
                        (updates.available == nil ? Color.primary : Color.blue).opacity(0.25),
                        lineWidth: 1)
            )
            // The gap to the next section belongs to the card, not to the stack
            // above. See the call site.
            .padding(.bottom, TrayMetrics.sectionSpacing)
        }
    }

    /// Busy states spin; an available update offers its install button;
    /// everything else (a check that found nothing, a failure) leaves the
    /// trailing slot to the footer's Check Now.
    @ViewBuilder
    private var trailingControl: some View {
        switch updates.phase {
        case .checking, .downloading, .installing:
            ProgressView()
                .controlSize(.small)
        default:
            if let update = updates.available {
                Button("Update") {
                    Task { await updates.downloadAndInstall() }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .help("Download v\(update.version), install, and relaunch")
            }
        }
    }
}

struct ServerControlButtonPresentation: Equatable {
    enum Tint: Equatable {
        case accent
        case loading
        case red

        var color: Color {
            switch self {
            case .accent: .accentColor
            case .loading: Color(red: 0.78, green: 0.32, blue: 0.0)
            case .red: .red
            }
        }
    }

    let title: String
    let systemImageName: String?
    let showsProgress: Bool
    let tint: Tint
    let help: String
    /// Whether this state earns the panel's ONE filled control. Starting the
    /// server is the thing to do next when it's down; with it up, the next
    /// thing is Chat — so "Stop Server" keeps its red as a tinted bezel rather
    /// than a full-width slab that dominates the state the app lives in.
    let isProminent: Bool

    /// `loadsModel`: whether THIS start loads a model. `isLoadingModel` outranks
    /// `.running`: the server is up but cannot answer yet; a click still stops it.
    init(status: ServerStatus, loadsModel: Bool = true, isLoadingModel: Bool = false) {
        if isLoadingModel, status == .running {
            title = "Loading Model..."
            systemImageName = nil
            showsProgress = true
            tint = .loading
            help = L10n.text("Loading model. Click to stop the server.")
            isProminent = true
            return
        }
        switch status {
        case .starting:
            title = loadsModel ? "Loading Model..." : "Starting Server..."
            systemImageName = nil
            showsProgress = true
            tint = .loading
            help = L10n.text(loadsModel ? "Loading model. Click to stop." : "Starting the server. Click to stop.")
            isProminent = true
        case .running:
            title = "Stop Server"
            systemImageName = "stop.fill"
            showsProgress = false
            tint = .red
            help = L10n.text("Stop the running server.")
            isProminent = false
        case .stopped, .error:
            title = "Start Server"
            systemImageName = "play.fill"
            showsProgress = false
            tint = .accent
            help = L10n.text(loadsModel
                ? "Start the server and load the selected model."
                : "Start the server with no model resident — it loads one on demand at your first message. Settings ▸ Server ▸ \"Preload the model when the server starts\" changes this.")
            isProminent = true
        }
    }
}

struct StatusDot: View {
    let status: ServerStatus

    var body: some View {
        Circle()
            .fill(dotColor)
            .frame(width: 8, height: 8)
            .overlay {
                if case .starting = status {
                    Circle()
                        .stroke(dotColor.opacity(0.5), lineWidth: 2)
                        .frame(width: 14, height: 14)
                        .opacity(0.6)
                }
            }
    }

    var dotColor: Color {
        switch status {
        case .running: .green
        case .starting: .orange
        case .stopped: .red
        case .error: .red
        }
    }
}

struct EndpointsSection: View {
    let baseURL: String
    @State private var copiedEndpoint: String?
    @State private var isExpanded = false

    private let endpoints: [(method: String, path: String)] = [
        ("GET", "/health"),
        ("GET", "/v1/models"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/embeddings"),
    ]

    /// The server root (`/`) — the human-friendly status page. Pure so the
    /// "open in browser" wiring is testable without rendering the view, and so
    /// it normalizes to exactly one trailing slash regardless of how `baseURL`
    /// is formatted.
    static func rootURL(_ baseURL: String) -> URL? {
        URL(string: normalized(baseURL) + "/")
    }

    /// The OpenAI-compatible client base (`/v1/`) — what most people actually
    /// need from this accordion: the string they paste into a client's
    /// "base URL" field. Same trailing-slash tolerance as `rootURL`.
    static func v1BaseURL(_ baseURL: String) -> String {
        normalized(baseURL) + "/v1/"
    }

    private static func normalized(_ baseURL: String) -> String {
        baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            TrayDisclosureHeader(title: "Endpoints", isExpanded: $isExpanded) {
                TrayAccessoryButton(title: "Web UI", icon: "safari",
                                    help: "Open the web UI in your browser") {
                    if let root = Self.rootURL(baseURL) {
                        NSWorkspace.shared.open(root)
                    }
                }
            }

            if isExpanded {
                // The /v1/ client base — the row most people came for, so it
                // leads the list. A copy target like the API endpoints below.
                copyRow(method: "BASE", display: Self.v1BaseURL(baseURL),
                        copyKey: "/v1/", copyString: Self.v1BaseURL(baseURL))

                // Root status page — click anywhere on the row to open it in the
                // default browser (not a copy target like the API endpoints below).
                Button {
                    if let url = Self.rootURL(baseURL) {
                        NSWorkspace.shared.open(url)
                    }
                } label: {
                    HStack(spacing: 4) {
                        Text("GET")
                            .font(.app(.caption2, weight: .bold, design: .monospaced))
                            .foregroundStyle(.green)
                            .frame(width: 30, alignment: .leading)
                        Text(L10n.text(baseURL + "/"))
                            .font(.app(.caption2, design: .monospaced))
                            .foregroundStyle(.blue)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Image(systemName: "arrow.up.right.square")
                            .font(.app(.caption2))
                            .foregroundStyle(.secondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Open the server status page in your browser")
                .padding(.vertical, 1)

                ForEach(endpoints, id: \.path) { ep in
                    copyRow(method: ep.method, display: baseURL + ep.path,
                            copyKey: ep.path, copyString: baseURL + ep.path)
                }
            }
        }
    }

    /// One copy-target row: METHOD tag, monospaced URL, copy button with the
    /// 1.5 s checkmark flash. `copyKey` identifies the row for the flash.
    private func copyRow(method: String, display: String,
                         copyKey: String, copyString: String) -> some View {
        HStack(spacing: 4) {
            Text(L10n.text(method))
                .font(.app(.caption2, weight: .bold, design: .monospaced))
                .foregroundStyle(method == "GET" ? .green : .blue)
                .frame(width: 30, alignment: .leading)
            Text(L10n.text(display))
                .font(.app(.caption2, design: .monospaced))
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(copyString, forType: .string)
                copiedEndpoint = copyKey
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                    if copiedEndpoint == copyKey { copiedEndpoint = nil }
                }
            } label: {
                Image(systemName: copiedEndpoint == copyKey ? "checkmark" : "doc.on.doc")
                    .font(.app(.caption2))
            }
            .buttonStyle(.plain)
            .foregroundStyle(copiedEndpoint == copyKey ? .green : .secondary)
        }
        .padding(.vertical, 1)
    }
}

/// Show folder picker and launch Claude Code in the selected directory.
/// `@MainActor` because a modal panel can only run on the main thread — it was
/// already relying on that implicitly; presenting it through `AppActivation`
/// (which touches `NSApp`) just makes the requirement explicit.
@MainActor
func launchClaudeCodeWithPicker(baseURL: String, serverBudget: AgentBudget.Budget? = nil) {
    let panel = OpenPanel.make()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = false
    panel.canCreateDirectories = true
    panel.prompt = "Open"
    panel.message = "Select or create a working directory"
    let defaultWS = NSString(string: "~/.mlx-serve/workspace").expandingTildeInPath
    try? FileManager.default.createDirectory(atPath: defaultWS, withIntermediateDirectories: true)
    panel.directoryURL = URL(fileURLWithPath: defaultWS)
    guard AppActivation.runModal(panel) == .OK, let url = panel.url else { return }
    launchClaudeCode(baseURL: baseURL, workingDirectory: url.path,
                     serverBudget: serverBudget)
}

/// Launch Claude Code CLI configured to use the local mlx-serve server.
/// Shares `AgentConfigs.claudeCodeExports` with the CLI-launcher dropdown — the
/// env block must not drift between the two entry points.
func launchClaudeCode(baseURL: String, workingDirectory: String? = nil,
                      serverBudget: AgentBudget.Budget? = nil) {
    let budget = serverBudget ?? AgentBudget.fallback
    warnIfSmallContext(agentId: "claude", budget: budget)
    let scriptContent = claudeCodeScript(baseURL: baseURL, workingDirectory: workingDirectory,
                                         budget: budget, apiKey: APIClient.agentKey)
    let path = NSTemporaryDirectory() + "mlx-claude-code.command"
    try? scriptContent.write(toFile: path, atomically: true, encoding: .utf8)
    try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: path)
    NSWorkspace.shared.open(URL(fileURLWithPath: path))
}

func claudeCodeScript(baseURL: String, workingDirectory: String?, budget: AgentBudget.Budget,
                      apiKey: String) -> String {
    let model = "mlx-serve"
    let cdLine = workingDirectory.map { "cd '\($0)'" } ?? ""
    return """
    #!/bin/zsh -l
    \(AgentConfigs.claudeCodeExports(baseURL: baseURL, model: model, budget: budget, apiKey: apiKey))
    \(cdLine)
    claude --dangerously-skip-permissions --model \(model)
    """
}

/// Full-window terminal-style view of the live server stderr buffer.
struct ServerLogWindowView: View {
    @EnvironmentObject var server: ServerManager
    @State private var autoScroll = true
    @State private var copied = false
    @StateObject private var poller: LogPoller

    init() {
        // Closure captures nothing at init — it'll be rebound to `server`
        // on first appear via the environment-object lookup pattern below.
        _poller = StateObject(wrappedValue: LogPoller(interval: 0.5) { "" })
    }

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            logBody
        }
        .frame(minWidth: 600, minHeight: 360)
        .onAppear { startPolling() }
        .onDisappear { poller.stop() }
    }

    /// Bind the poller's snapshot closure to the environment server, then
    /// start ticking. Has to happen on appear because @StateObject's init
    /// runs before SwiftUI injects the environment object.
    private func startPolling() {
        poller.bind { [weak server] in
            server?.currentServerLogSnapshot() ?? ""
        }
        poller.start()
    }

    private var toolbar: some View {
        HStack(spacing: 10) {
            StatusDot(status: server.status)
            Text(L10n.text(statusLabel))
                .font(.app(.caption).weight(.medium))
                .foregroundStyle(.secondary)
            Text("·").font(.app(.body))
                .foregroundStyle(.tertiary)
            // Byte counter from the poller mirror — same data the body
            // shows, so the number matches what's on screen rather than
            // racing with the live buffer.
            Text("\(poller.characterCount) bytes")
                .font(.app(.caption).monospacedDigit())
                .foregroundStyle(.secondary)

            Spacer()

            Toggle(isOn: $autoScroll) {
                Label("Auto-scroll", systemImage: "arrow.down.to.line").font(.app(.body))
            }
            .toggleStyle(.button)
            .controlSize(.small)
            .help(autoScroll
                  ? "Auto-scroll is ON — new lines pin the view to the bottom"
                  : "Auto-scroll is OFF — the view stays where you left it")

            Button {
                copyLog()
            } label: {
                Label(L10n.text(copied ? "Copied" : "Copy"),
                      systemImage: copied ? "checkmark" : "doc.on.doc").font(.app(.body))
            }
            .controlSize(.small)
            .help("Copy the entire log to the clipboard")

            Button {
                saveLog()
            } label: {
                Label("Save…", systemImage: "square.and.arrow.down").font(.app(.body))
            }
            .controlSize(.small)
            .help("Save the log to a .log file")

            Button(role: .destructive) {
                server.clearServerLog()
            } label: {
                Label("Clear", systemImage: "trash").font(.app(.body))
            }
            .controlSize(.small)
            .help("Clear the in-memory log buffer (does not affect the running server)")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
    }

    private var logBody: some View {
        ZStack {
            // NSTextView, not SwiftUI Text — incremental textStorage.append
            // for new bytes (a few ms regardless of buffer size), preserves
            // user selection, native scroll. Driven by the poller's mirror;
            // updates at the poller's rate (~2 Hz) not at stderr arrival
            // rate.
            TerminalLogTextView(text: poller.text, autoScroll: autoScroll)

            // Empty-state placeholder. Pure poller.text check — re-renders
            // only when the log transitions to/from empty.
            if poller.text.isEmpty {
                Text("(server has produced no output yet)")
                    .font(.app(.callout, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .padding(12)
                    .frame(maxWidth: .infinity, maxHeight: .infinity,
                           alignment: .topLeading)
                    .allowsHitTesting(false)
            }
        }
        .background(Color.black)
    }

    private var statusLabel: String {
        switch server.status {
        case .running:  return "Running"
        case .starting: return "Starting…"
        case .stopped:  return "Stopped"
        case .error:    return "Error"
        }
    }

    private func copyLog() {
        // Pull from the live raw buffer so a copy taken right after a fresh
        // log line is never up-to-100-ms-stale relative to the displayed text.
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(server.currentServerLogSnapshot(), forType: .string)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
            copied = false
        }
    }

    private func saveLog() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plainText]
        panel.canCreateDirectories = true
        // ISO timestamp with `:` replaced — POSIX-safe filename on macOS.
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
        panel.nameFieldStringValue = "mlx-serve-\(stamp).log"
        guard AppActivation.runModal(panel) == .OK, let url = panel.url else { return }
        try? server.currentServerLogSnapshot()
            .write(to: url, atomically: true, encoding: .utf8)
    }
}

/// AppKit-backed terminal-style log view. Wraps `NSTextView` in an
/// `NSScrollView` and exposes a SwiftUI-friendly `text` + `autoScroll`
/// surface.
struct TerminalLogTextView: NSViewRepresentable {
    let text: String
    let autoScroll: Bool

    private static let textFont = AppType.monospaced(.callout)
    private static let textColor = NSColor(red: 0.86, green: 0.95, blue: 0.88, alpha: 1.0)
    private static let bg = NSColor.black

    func makeCoordinator() -> Coordinator { Coordinator() }

    /// Carries cross-update state SwiftUI itself doesn't preserve — used
    /// here to detect the autoScroll toggle so flipping it back on
    /// scrolls to bottom even if `text` hasn't changed since.
    final class Coordinator {
        var lastAutoScroll: Bool = true
    }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = false
        scroll.drawsBackground = true
        scroll.backgroundColor = Self.bg

        guard let textView = scroll.documentView as? NSTextView else { return scroll }
        textView.isEditable = false
        textView.isSelectable = true
        textView.isRichText = false
        textView.allowsUndo = false
        textView.usesFindBar = true
        textView.font = Self.textFont
        textView.textColor = Self.textColor
        textView.backgroundColor = Self.bg
        textView.drawsBackground = true
        textView.textContainerInset = NSSize(width: 8, height: 8)
        // Wrap lines to the visible width instead of horizontal-scrolling.
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.containerSize = NSSize(
            width: scroll.contentSize.width,
            height: .greatestFiniteMagnitude
        )
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let textView = scroll.documentView as? NSTextView,
              let storage = textView.textStorage else { return }

        let attrs: [NSAttributedString.Key: Any] = [
            .font: Self.textFont,
            .foregroundColor: Self.textColor,
        ]

        let current = storage.string
        let textChanged = (text != current)
        if textChanged {
            if !current.isEmpty && text.hasPrefix(current) {
                // Cheap incremental append — preserves user selection and
                // scroll position. This is the hot path while the server
                // streams stderr below the 64 KB cap.
                let suffix = String(text.dropFirst(current.count))
                storage.append(NSAttributedString(string: suffix, attributes: attrs))
            } else {
                // Buffer was trimmed from the head (cap kicked in) or
                // cleared via `clearServerLog()`. Full replacement is
                // unavoidable; selection is lost but the user explicitly
                // accepted that by streaming past the cap.
                storage.beginEditing()
                storage.setAttributedString(NSAttributedString(string: text, attributes: attrs))
                storage.endEditing()
            }
        }

        // Auto-scroll: every text change while on, plus the off→on toggle
        // (so flipping the switch back to ON catches up immediately).
        let toggledOn = autoScroll && !context.coordinator.lastAutoScroll
        if autoScroll && (textChanged || toggledOn) {
            textView.scrollToEndOfDocument(nil)
        }
        context.coordinator.lastAutoScroll = autoScroll
    }
}

/// "Thunderbolt" on a model the two Macs of a pair run together.
struct ThunderboltBadge: View {
    var body: some View {
        Label("Thunderbolt", systemImage: "bolt.fill")
            .font(.app(.caption2))
            .labelStyle(.titleAndIcon)
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .foregroundStyle(Color.accentColor)
            .background(Capsule().fill(Color.accentColor.opacity(0.15)))
            .fixedSize()
            .help(L10n.text("Runs across the two Macs of a Thunderbolt pair."))
    }
}

/// The part of a pair's model this Mac holds for the Mac that leads, while it helps one.
private struct WorkerPartRow: View {
    @ObservedObject var worker: ClusterWorker

    var body: some View {
        if let part = ClusterWorker.part(of: worker.state) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: "bolt.horizontal")
                        .font(.app(.caption))
                        .foregroundStyle(.secondary)
                        .frame(width: 16)
                    Text(verbatim: part.model)
                        .font(.app(.caption).monospaced())
                        .lineLimit(2)
                        .truncationMode(.middle)
                    ThunderboltBadge()
                    Spacer(minLength: 4)
                    if worker.residentBytes > 0 {
                        Text(verbatim: MemoryInfo.format(worker.residentBytes)).font(.app(.caption2)).foregroundStyle(.secondary)
                    }
                    if !part.ready { ProgressView().controlSize(.mini) }
                }
                Text(part.detail.isEmpty
                     ? L10n.text("This Mac's part, for the Mac that leads")
                     : L10n.format("This Mac's part (%@), for the Mac that leads", part.detail))
                    .font(.app(.caption2))
                    .foregroundStyle(.secondary)
                    .padding(.leading, 22)
            }
        }
    }
}

/// Serving throughput, from the usage tracker the chat window's strip reads, so the two show the same figures. "now" is
/// the gauge delta between its last two looks; the averages are whole-session.
private struct TrayThroughputRows: View {
    @ObservedObject var usage: UsageTracker

    var body: some View {
        if let t = usage.live {
            TrayRowSeparator()
            VStack(alignment: .leading, spacing: 2) {
                statRow("Tokens generated", ThroughputSnapshot.formatTokens(t.displayedTokens))
                statRow("Decode", L10n.format("%@ now · %@ avg tok/s", ThroughputSnapshot.formatTPS(usage.decodeTPS), ThroughputSnapshot.formatTPS(t.avgDecodeTPS)))
                statRow("Prefill", L10n.format("%@ now · %@ avg tok/s", ThroughputSnapshot.formatTPS(usage.prefillTPS), ThroughputSnapshot.formatTPS(t.avgPrefillTPS)))
            }
        }
    }

    @ViewBuilder private func statRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(L10n.text(label)).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit()
        }
        .font(.app(.caption2))
    }
}
