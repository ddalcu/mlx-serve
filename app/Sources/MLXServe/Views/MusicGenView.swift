import SwiftUI
import AppKit

/// Music tab — prompt-driven music generation ("in the style of…"), run
/// natively by the embedded mlx-serve server (ACE-Step v1.5 XL Turbo). Same
/// visual language as VoiceGenView/Model3DGenView: prompt + optional lyrics,
/// model picker, duration, advanced section, and a player for the result.
struct MusicGenView: View {
    @EnvironmentObject var service: MusicGenService
    @EnvironmentObject var server: ServerManager
    @Environment(\.openWindow) private var openWindow
    @EnvironmentObject var downloads: DownloadManager
    /// For the model row's Download button (`MediaModelChooser`) — a completed
    /// transfer has to re-scan the models directory.
    @EnvironmentObject var appState: AppState

    @State private var prompt: String = ""
    @State private var lyrics: String = ""
    /// Height of the lyrics editor — dragged by `lyricsResizeHandle`, sticky.
    @State private var lyricsHeight: Double = PromptEditorHeight.defaultHeight
    @State private var model: MusicModelPreset = .acestepXLTurbo8bit
    /// Selected network model's routing id (`<model>@<peer>`); nil = local.
    @State private var lanModel: String? = nil
    @State private var durationSeconds: Double = 60
    /// YuE2: no cap; the model ends the song after the last lyric.
    @State private var autoLength = true
    @State private var vocalLanguage: String = "en"
    @State private var bpm: Int? = nil
    @State private var keyscale: String = ""
    @State private var timesignature: String = ""
    @State private var seed: Int = -1
    @State private var steps: Int? = nil
    @State private var instrumental: Bool = false
    /// YuE2: plan a score first, and the ABC that replaces the model's own.
    @State private var plan: MusicPlan = .full
    @State private var score: String = ""
    @State private var scoreHeight: Double = 120
    /// ACE-Music: plan an intermediate ABC score before rendering.
    @State private var useAbc: Bool = false
    /// Open by default — see MusicGenSettings.showAdvanced.
    @State private var showAdvanced: Bool = true
    @StateObject private var library = MusicPromptLibrary()
    @State private var showPlaylist = true
    @State private var confirmStopRadio = false
    @AppStorage("aiRadio.theme") private var radioTheme = ""
    @AppStorage(InterfacePrefKey.audioPlayerStyle) private var playerStyle = AudioPlayerStyle.defaultStyle
    @State private var showSaveStyle = false
    @State private var showSaveLyrics = false
    @State private var saveTitle = ""
    @State private var rewriteKind: MusicPromptRewriter.Kind? = nil

    @State private var showRAMWarning: Bool = false
    @State private var ramWarningMessage: String = ""
    @State private var pendingRequest: MusicGenRequest? = nil
    // The app-wide singleton, not a per-view instance: this view unmounts on
    // navigation (see the tab-persistence note on AudioGenView), and a track
    // keeps playing across that until Stop; a private player would be a leaked
    // NSSound with no reachable Stop button.
    @ObservedObject private var clipPlayer = AudioClipPlayer.shared
    @ObservedObject private var radio = AIRadio.shared
    // Kept across preset switches like the video pane's first frame; the
    // SERVICE gates the field on `supportsReferenceAudio`.
    @State private var refAudioURL: URL? = nil
    @State private var refError: String? = nil
    @State private var isRefDropTargeted: Bool = false
    @State private var refBusy: Bool = false
    // Source-audio tasks (ACE-Step only). The SERVICE gates every field on
    // `supportsSourceAudio` + the task, so a clip left behind by a model
    // switch never reaches a server that refuses it.
    @State private var task: MusicTask = .text2music
    @State private var srcAudioURL: URL? = nil
    /// The clip's length, read from its header once when it arrives — the file
    /// runs to ~100 MB, so this is never re-read while the pane redraws.
    @State private var srcSeconds: Double? = nil
    @State private var srcError: String? = nil
    @State private var isSrcDropTargeted: Bool = false
    @State private var srcBusy: Bool = false
    @State private var coverStrength: Double = 1.0
    @State private var coverNoiseStrength: Double = 0.0
    @State private var trackClasses: [String] = []
    /// HeartMuLa's sampler; nil = the server default.
    @State private var cfgScale: Double? = nil
    @State private var temperature: Double? = nil
    @State private var topK: Int? = nil
    /// Keep the model resident after generating (default off → unload).
    @State private var keepResident: Bool = false
    /// An ACE-Music pack downloaded before the bundle kept `drafter/` fetches it
    /// once, into the pack: the server drafts music with it from the next load.
    private func fetchAceMusicDrafter() {
        guard model.family == .acemusic,
              let dir = ServerManager.resolveModelDir(repo: model.repo),
              AceMusicDrafter.missing(packDir: dir) else { return }
        let gem = AceMusicDrafter.gem(repo: model.repo)
        if !downloads.isFetchingGem(gem) { downloads.startGem(gem, modelDir: dir) }
    }

    /// Hydration guard — see ImageGenView for the full rationale.
    @State private var hydrating: Bool = false
    @State private var unresolvedId: String?
    @State private var didHydrate: Bool = false

    var body: some View {
        // No window-sized floor — see ImageGenView: pages shrink their
        // preview side, they don't overflow the detail column.
        readyView
        .onAppear {
            if !didHydrate {
                hydrating = true
                hydrate()
                didHydrate = true
                DispatchQueue.main.async { hydrating = false; adoptUsePick() }
            }
            // Freshen the network-model list so LAN entries are current in
            // the picker (discovery lands seconds after the server boots).
            if server.status == .running { Task { await server.refreshModels() } }
        }
        .onChange(of: appState.mediaRowsKey(busy: service.isRunning || radio.isOn)) { _, _ in
            adoptUsePick()
            appState.reselect($unresolvedId, $model, $hydrating, busy: service.isRunning || radio.isOn, MusicGenSettings.load().resolvedModel)
            if !model.availableTasks.contains(task) { task = .text2music }
        }
        .onDisappear { appState.mediaPick = nil }
        .task(id: model) { fetchAceMusicDrafter() }
        .onChange(of: model) { _, m in
            guard !hydrating else { return }
            durationSeconds = min(max(durationSeconds, m.durationRange.lowerBound), m.durationRange.upperBound)
            if !m.availableTasks.contains(task) { task = .text2music }
            persist()
        }
        // Everything the pane shows is sticky, the typed draft included — it
        // all used to reset on every navigation away from the Audio page,
        // since the view unmounts. ONE onChange on the snapshot: a chain of
        // fourteen is where the type-checker gives up.
        .onChange(of: stickySnapshot) { _, _ in guard !hydrating else { return }; persist() }
        .onChange(of: service.phase) { _, phase in
            if let path = MusicGenPlayback.trackToPlay(on: phase, radioOn: radio.isOn) { play(path) }
        }
        .alert("Stop AI Radio?", isPresented: $confirmStopRadio) {
            Button(role: .destructive) { radio.stop(); stopPlayback() } label: { Text("Stop Radio").font(.app(.body)) }
                .keyboardShortcut(.defaultAction)
            Button(role: .cancel) {} label: { Text("Keep Playing").font(.app(.body)) }
        } message: {
            Text("The music stops and the track being composed is discarded.").font(.app(.body))
        }
        .alert("Save style prompt", isPresented: $showSaveStyle) {
            TextField("Name", text: $saveTitle)
            Button { library.saveStyle(title: saveTitle, body: prompt) } label: { Text("Save")
                .font(.app(.body)) }
                .keyboardShortcut(.defaultAction)
            Button(role: .cancel) {} label: { Text("Cancel")
                .font(.app(.body)) }
        } message: {
            Text("Give this style a name to reuse it from the Templates menu.").font(.app(.body))
        }
        .alert("Save lyrics", isPresented: $showSaveLyrics) {
            TextField("Name", text: $saveTitle)
            Button { library.saveLyrics(title: saveTitle, body: lyrics) } label: { Text("Save")
                .font(.app(.body)) }
                .keyboardShortcut(.defaultAction)
            Button(role: .cancel) {} label: { Text("Cancel")
                .font(.app(.body)) }
        } message: {
            Text("Give these lyrics a name to reuse them from the Templates menu.").font(.app(.body))
        }
        .sheet(item: $rewriteKind) { kind in
            PromptRewriteSheet(
                title: kind == .style ? "Rewrite style prompt" : "Rewrite lyrics",
                request: { _ in MusicPromptRewriter.request(
                    kind, text: kind == .style ? prompt : lyrics, family: model.family,
                    other: kind == .style ? lyrics : prompt,
                    instrumental: instrumental, language: vocalLanguage) },
                onApply: { if kind == .style { prompt = $0 } else { lyrics = $0 } })
            .environmentObject(appState)
        }
    }

    private func play(_ path: String) { clipPlayer.play(path) }
    private func stopPlayback() { clipPlayer.stop() }

    private var readyView: some View {
        HSplitView {
            ScrollView {
                // The model decides what the rest of the pane means — whether
                // there are source-audio modes at all, what Advanced holds,
                // how long a track may be — so it is read first.
                VStack(alignment: .leading, spacing: 14) {
                    modelSection
                    if model.availableTasks.count > 1 { modeSection }
                    if sourceTask { sourceSection }
                    promptSection
                    lyricsSection
                    if model.supportsScore { scoreSection }
                    if model.supportsAceMusicScore && task == .cover { aceMusicScoreSection }
                    if model.supportsReferenceAudio { referenceSection }
                    // No Duration in a source task: the clip is the length, and
                    // the Source well already says how long that is.
                    if !sourceTask { durationSection }
                    // The 8 is a compensation, not a taste: a drop-target
                    // section carries `.padding(6)` for its dashed highlight
                    // whether or not a drag is in the air, so the Voice pane's
                    // well opens this gap for free and Duration does not.
                    advancedSection.padding(.top, 8)
                }
                // Full-width, leading-aligned frame OUTSIDE the padding — see
                // AudioGenView.
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .disabled(radio.isOn)
            .opacity(radio.isOn ? 0.45 : 1)
            .safeAreaInset(edge: .top, spacing: 0) {
                if radio.isOn { RadioLockBanner() }
            }
            // Generate is pinned under the form, so a long one never scrolls it away.
            .safeAreaInset(edge: .bottom, spacing: 0) {
                VStack(spacing: 0) {
                    Divider()
                    VStack(alignment: .leading, spacing: 8) {
                        actionRow
                        LoadingModelsRow()
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                }
                .background(.bar)
            }
            .frame(minWidth: 340, idealWidth: 380)

            // One docked window: the deck on top, the playlist filling the rest.
            VStack(spacing: 12) {
                switch playerStyle {
                case .mlxAmp:
                    MlxAmpStretched { width, height in
                        VStack(spacing: 0) {
                            deck(width: width)
                            if showPlaylist {
                                MlxAmpPlaylist(width: width, height: max(MlxAmpPlaylist.minHeight, height - MlxAmpPlayer.height),
                                               paths: service.recent, current: clipPlayer.playingPath,
                                               locked: DeckKey.historyRow.isLocked(radioOn: radio.isOn),
                                               onPlay: { play($0) }, onStop: { stopPlayback() })
                            }
                        }
                    }
                case .modern:
                    modernDeck
                    if showPlaylist {
                        ModernPlaylist(paths: service.recent, current: clipPlayer.playingPath, paused: clipPlayer.isPaused,
                                       locked: DeckKey.historyRow.isLocked(radioOn: radio.isOn),
                                       onPlay: { play($0) }, onStop: { stopPlayback() })
                            .frame(maxHeight: .infinity)
                    } else {
                        Spacer(minLength: 0)
                    }
                }
                outputFolderLink
            }
            .padding(16)
            .onAppear { clipPlayer.queue = service.recent }
            .onChange(of: service.recent) { _, recent in clipPlayer.queue = recent }
            // The preview gives way in a small window.
            .frame(minWidth: 280)
        }
        .alert("Model exceeds your Mac's RAM", isPresented: $showRAMWarning) {
            Button(role: .cancel) { pendingRequest = nil } label: { Text("Cancel")
                .font(.app(.body)) }
            Button(role: .destructive) {
                if let req = pendingRequest { service.generate(req, server: server, downloads: downloads) }
                pendingRequest = nil
            } label: { Text("Generate Anyway")
                .font(.app(.body)) }
        } message: {
            Text(L10n.text(ramWarningMessage)).font(.app(.body))
        }
    }

    // MARK: - Sections

    private var promptSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Style prompt").font(.app(.headline).weight(.semibold))
                Spacer()
                PromptEnhanceButton(disabled: prompt.isBlank) { rewriteKind = .style }
                styleExamplesMenu
            }
            TextEditor(text: $prompt)
                .font(.app(.body))
                .frame(height: 80)
                .overlay(
                    RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.3), lineWidth: 0.5)
                )
            Text(L10n.text(model.family == .yue2
                 ? "Comma-separated tags: language or genre, instruments, mood, lead vocal — e.g. \"English, indie pop, bright acoustic guitar, soft drums, warm lead vocal\"."
                 : model.family == .heartmula
                 ? "A few short tags, one of each kind it needs: genre (just one), timbre, gender, mood, instrument, scene, region, topic — e.g. \"pop,bright,female,happy,piano\"."
                 : "Genre, mood, instruments — e.g. \"upbeat synthwave with driving bass and dreamy pads\"."))
                .font(.app(.caption2)).foregroundStyle(.secondary)
        }
    }

    private var lyricsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Lyrics").font(.app(.headline).weight(.semibold))
                // The instrumental switch. Both engines can make a wordless
                // track, but only ACE-Step ever said so (empty lyrics) and
                // Music 3 refused outright — the server 400s an empty lyric
                // block there, so this needed the `instrumental` field before a
                // checkbox could work.
                if model.supportsInstrumental {
                    Toggle("Instrumental", isOn: $instrumental)
                        .font(.app(.caption))
                        .fixedSize()
                        .help(L10n.text(model.family == .minimaxMusic3
                              ? "Asks for a track with no singing. This model has no dedicated instrumental switch, so it is requested in text — it may still add wordless vocals."
                              : "Generate music with no singing. The lyrics below are not used."))
                }
                Spacer()
                PromptEnhanceButton(disabled: lyrics.isBlank || wordless) { rewriteKind = .lyrics }
                lyricsExamplesMenu
            }
            if wordless {
                // The box goes away, the words do not: `lyrics` is untouched
                // and still persisted, so turning the switch back off returns
                // the verse. Deleting it here is the failure mode the server's
                // named 400 exists to prevent. Music 3 is hedged because its
                // open weights expose no `is_instrumental` equivalent and every
                // text arm tried so far still produced wordless vocal texture;
                // ACE-Step's marker is its own documented convention.
                Text(L10n.text(model.family == .minimaxMusic3
                     ? "In instrumental mode, lyrics are not used. This model has no instrumental switch of its own, so it is asked in text and may still add wordless vocals. This is an experimental feature."
                     : "In instrumental mode, lyrics are not used."))
                    .font(.app(.caption2)).foregroundStyle(.secondary)
            } else {
                ZStack(alignment: .topLeading) {
                    TextEditor(text: $lyrics)
                        .font(.app(.body))
                        .frame(height: lyricsHeight)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.3), lineWidth: 0.5)
                        )
                    if lyrics.isEmpty {
                        Text(model.requiresLyrics
                             ? L10n.format("This model sings your lyrics. Section tags go on their own lines: %@", MusicOptions.sectionTagHint(for: model.family))
                             : L10n.format("Leave empty, or tick Instrumental, for a track with no vocals. Section tags: %@", MusicOptions.sectionTagHint))
                            .font(.app(.body))
                            .foregroundStyle(.secondary.opacity(0.6))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 8)
                            .clearOfEditorScroller()
                            .allowsHitTesting(false)
                    }
                }
                lyricsResizeHandle
            }
        }
    }

    /// A wordless track is only a thing on models that have one.
    private var wordless: Bool { instrumental && model.supportsInstrumental }

    private var engineName: String {
        switch model.family {
        case .acestep: return "ACE-Step"
        case .minimaxMusic3: return "MiniMax Music 3"
        case .yue2: return "YuE2"
        case .heartmula: return "HeartMuLa"
        case .acemusic: return "ACE-Music"
        }
    }

    @ViewBuilder
    private func abcScoreEditor(placeholder: String) -> some View {
        ZStack(alignment: .topLeading) {
            TextEditor(text: $score)
                .font(.app(.caption).monospaced())
                .frame(height: scoreHeight)
                .overlay(
                    RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.3), lineWidth: 0.5)
                )
            if score.isEmpty {
                Text(L10n.text(placeholder))
                    .font(.app(.body))
                    .foregroundStyle(.secondary.opacity(0.6))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 8)
                    .clearOfEditorScroller()
                    .allowsHitTesting(false)
            }
        }
        EditorResizeHandle(height: $scoreHeight, onCommit: {}, help: "Drag to resize the score box.")
        HStack(spacing: 8) {
            Button { if let last = service.lastScore { score = last } } label: {
                Text("Use last score").font(.app(.caption))
            }
            .disabled(service.lastScore == nil)
            .help("Fills the box with the score the last song was rendered from, so you can change it and render again.")
            Button { score = "" } label: { Text("Clear").font(.app(.caption)) }
                .disabled(score.isEmpty)
        }
    }

    /// YuE2 writes a score (ABC notation) before it sings. The plan decides
    /// whether it does; the text box lets you render your own — a cover from a
    /// transcribed melody, or the last song's score with the chords changed.
    private var scoreSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Score").font(.app(.headline).weight(.semibold))
            Picker("", selection: $plan) {
                ForEach(MusicPlan.allCases, id: \.self) { p in
                    Text(L10n.text(p.label)).tag(p)
                }
            }
            .labelsHidden().pickerStyle(.segmented)
            Text(L10n.text(plan.hint)).font(.app(.caption2)).foregroundStyle(.secondary)
            if plan != .off {
                abcScoreEditor(placeholder: "Leave empty and the model writes the score. Paste ABC notation to render your own.")
            }
        }
    }

    /// ACE-Music symbolic Cover: conditions the song on a pasted or reused ABC score.
    private var aceMusicScoreSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("ABC score").font(.app(.headline).weight(.semibold))
            abcScoreEditor(placeholder: "Paste ABC notation (needs a K: header and at least one bar), or click Use last score.")
            Text("Tempo, key and time signature default from the score headers unless overridden in Advanced options.")
                .font(.app(.caption2)).foregroundStyle(.secondary)
        }
    }

    /// A verse is a document, and 90pt of it is a keyhole. The height sticks,
    /// clamped both ways so one dragged on a tall window cannot come back
    /// unusable.
    private var lyricsResizeHandle: some View {
        EditorResizeHandle(height: $lyricsHeight, onCommit: persist,
                           help: "Drag to resize the lyrics box.")
    }

    /// The task actually in force: the mode control only exists on models
    /// with source-audio tasks, so elsewhere the sticky value is inert.
    private var sourceTask: Bool { model.supportsSourceAudio && task.needsSource }

    private var modeHint: String {
        switch task {
        case .cover:
            return model.supportsAceMusicScore
                ? "Renders a new arrangement from an ABC score: melody and harmony follow the score while the prompt and lyrics decide the style."
                : "Re-sings an existing track in the style you describe: melody and structure stay, the caption and lyrics decide the rest."
        case .complete:
            return "Builds an arrangement around a vocal stem (or any part): pick the instruments to add, or leave them all off to let the model decide."
        case .text2music:
            return "A new track from the style prompt and lyrics."
        }
    }

    /// What the track is made from. Cover keeps the source's melody and
    /// structure under a new caption; Vocal to BGM arranges around a vocal
    /// stem. Source-audio tasks take their length from the clip, so Duration disappears.
    private var modeSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            SegmentedOrMenu(Picker("", selection: $task) {
                // The Cover segment declares a missing tokenizer in its OWN
                // label, so the reason is readable before the mode is even
                // selected — the whole point of #269.
                ForEach(model.availableTasks, id: \.self) { t in
                    let decision: CoverWeightsFetch.Decision = (model.supportsSourceAudio && t == .cover) ? coverWeights : .ready
                    Text(L10n.text(CoverWeightsFetch.modeLabel(t, decision: decision))).tag(t)
                }
            }
            .labelsHidden())
            Text(L10n.text(modeHint))
                .font(.app(.caption2)).foregroundStyle(.secondary)
            if model.supportsSourceAudio { coverWeightsNotice }
        }
    }

    /// Whether Cover can run against the pack on THIS Mac. Purely local — the
    /// pack dir resolves across every served root, so an LM Studio or custom
    /// folder answers too, and no generation has to be set up to find out.
    private var coverWeights: CoverWeightsFetch.Decision {
        CoverWeightsFetch.decide(
            task: .cover,
            modelSupportsSourceAudio: model.supportsSourceAudio,
            isRemote: lanModel != nil,
            packDir: lanModel == nil ? ServerManager.resolveModelDir(repo: model.repo) : nil,
            fetching: downloads.isFetchingPackFile(repoId: model.repo))
    }

    /// Says what is missing, by name, and offers the ONE file — never the 5 GB
    /// pack again. The engine stats for the tokenizer on every cover request
    /// (`acestep.Engine.fsqAvailable`), so a resident model picks the file up
    /// as soon as it lands: no reload, no app restart, nothing to warn about.
    @ViewBuilder
    private var coverWeightsNotice: some View {
        if task == .cover, let text = CoverWeightsFetch.notice(coverWeights) {
            VStack(alignment: .leading, spacing: 6) {
                Text(text).font(.app(.caption2)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                switch coverWeights {
                case .fetch:
                    Button {
                        downloads.startPackFile(repoId: model.repo,
                                                fileName: CoverWeightsFetch.fileName) {
                            appState.refreshModels()
                        }
                    } label: {
                        Label("Download \(CoverWeightsFetch.fileName) (\(CoverWeightsFetch.approxMB) MB)",
                              systemImage: "arrow.down.circle")
                            .font(.app(.caption))
                    }
                    .buttonStyle(.bordered)
                case .downloading:
                    HStack(spacing: 8) {
                        ProgressView(value: downloads.downloads[model.repo]?.progress ?? 0)
                            .progressViewStyle(.linear)
                        Text(downloads.downloads[model.repo]?.percentFormatted ?? "")
                            .font(.app(.caption2).monospacedDigit()).foregroundStyle(.secondary)
                        // Cancels ONLY this single-file fetch — a full pack
                        // download for the same repo is never touched.
                        Button { downloads.cancelPackFile(repoId: model.repo) } label: { Text("Cancel")
                            .font(.app(.body)) }
                            .buttonStyle(.borderless).font(.app(.caption))
                    }
                default:
                    EmptyView()
                }
            }
            .padding(8)
            .background(Color.orange.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    /// The source clip for Cover / Vocal to BGM: full length (up to 10 minutes),
    /// because the track is made exactly as long as it. Same pick / drop /
    /// preview / clear shape as the reference well below.
    private var sourceSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L10n.text(task == .cover ? "Source track" : "Source stem")).font(.app(.subheadline).weight(.semibold))
                Spacer()
            }
            if let url = srcAudioURL {
                MediaDropWellFilled(isTargeted: isSrcDropTargeted) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Image(systemName: "waveform.circle.fill").foregroundStyle(.blue)
                            Text(url.lastPathComponent)
                                .font(.app(.caption)).lineLimit(1).truncationMode(.middle)
                            Spacer()
                            if clipPlayer.playingPath == url.path {
                                Button { clipPlayer.stop() } label: { Image(systemName: "stop.circle.fill") }
                                    .buttonStyle(.borderless).help("Stop preview")
                            } else {
                                Button { clipPlayer.play(url.path) } label: { Image(systemName: "play.circle") }
                                    .buttonStyle(.borderless).help("Preview source")
                            }
                            Button { clearSource() } label: { Image(systemName: "xmark.circle.fill") }
                                .buttonStyle(.borderless).foregroundStyle(.secondary).help("Clear source")
                        }
                        // A header we cannot read leaves the pane with nothing
                        // to say about length, which is the one thing a source
                        // task decides for you.
                        Text(srcSeconds.map { "The new track will be \(SourceTrackLength.spoken(seconds: $0)) long." }
                             ?? "The new track will be exactly as long as this clip.")
                            .font(.app(.caption2)).foregroundStyle(.secondary)
                    }
                }
            } else if srcBusy {
                MediaDropWellFilled(isTargeted: isSrcDropTargeted) { converting }
            } else {
                MediaDropWell(title: "Choose file…",
                              systemImage: "waveform.badge.plus",
                              caption: "10 seconds to 10 minutes. The new track will have the same length.",
                              isTargeted: isSrcDropTargeted,
                              action: chooseSourceFile)
            }
            if let err = srcError {
                Text(err).font(.app(.caption2)).foregroundStyle(.orange)
            }
            if task == .cover {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text("Cover strength").font(.app(.rowTitle))
                        Spacer()
                        Text(String(format: "%.2f", coverStrength)).font(.app(.caption).monospacedDigit()).foregroundStyle(.secondary)
                    }
                    Slider(value: $coverStrength, in: 0...1, step: 0.05)
                    Text("How many of the steps follow the source. 1 keeps it all the way; lower lets the caption take over for the last steps.")
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                }
                // The knobs under the clip are their own step, not a caption
                // of the well above them.
                .padding(.top, 6)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text("Noise strength").font(.app(.rowTitle))
                        Spacer()
                        Text(String(format: "%.2f", coverNoiseStrength)).font(.app(.caption).monospacedDigit()).foregroundStyle(.secondary)
                    }
                    Slider(value: $coverNoiseStrength, in: 0...1, step: 0.05)
                    Text("0 starts from pure noise (the default). Higher starts closer to the original audio, so more of it comes through.")
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                }
                .padding(.top, 6)
            }
            if task == .complete {
                Text("Add").font(.app(.caption)).padding(.top, 6)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 110), alignment: .leading)], alignment: .leading, spacing: 4) {
                    ForEach(MusicTask.trackClasses, id: \.self) { name in
                        Toggle(L10n.text(name.replacingOccurrences(of: "_", with: " ")),
                               isOn: Binding(get: { trackClasses.contains(name) },
                                             set: { on in
                                                 if on { if !trackClasses.contains(name) { trackClasses.append(name) } }
                                                 else { trackClasses.removeAll { $0 == name } }
                                             }))
                            .font(.app(.caption))
                    }
                }
            }
        }
        .mediaDrop(.audio, isTargeted: $isSrcDropTargeted) { urls in
            if let url = urls.first { acceptSource(url) }
        }
    }

    private func chooseSourceFile() {
        srcError = nil
        let panel = OpenPanel.make()
        panel.allowedContentTypes = [.audio, .wav, .mp3, .mpeg4Audio, .aiff]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard AppActivation.runModal(panel) == .OK, let url = panel.url else { return }
        acceptSource(url)
    }

    private func acceptSource(_ url: URL) {
        guard !srcBusy else { return }
        srcError = nil
        srcBusy = true
        transcode(url, maxSeconds: 600) { result in
            srcBusy = false
            switch result {
            case .success(let wav):
                srcAudioURL = wav
                srcSeconds = SourceTrackLength.seconds(ofWavAt: wav)
            case .failure(let err): srcError = err.localizedDescription
            }
        }
    }

    /// Decode + resample + write off the main thread: a 10-minute clip took
    /// seconds, and the drop animation sat frozen for all of them.
    private func transcode(_ url: URL, maxSeconds: Double, done: @escaping @MainActor (Result<URL, Error>) -> Void) {
        Task.detached(priority: .userInitiated) {
            let result = Result { try AudioReference.referenceWav(fromFile: url, maxSeconds: maxSeconds) }
            await done(result)
        }
    }

    private func clearSource() {
        if let url = srcAudioURL { try? FileManager.default.removeItem(at: url) }
        srcAudioURL = nil
        srcSeconds = nil
    }

    /// ACE-Step's timbre slot (#259): a clip whose style the track follows.
    /// Same pick / drop / preview / clear shape as the Audio pane's voice
    /// reference, minus recording — a mic clip is no style reference.
    private var referenceSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Reference audio (optional)").font(.app(.headline).weight(.semibold))
                Spacer()
            }
            if let url = refAudioURL {
                MediaDropWellFilled(isTargeted: isRefDropTargeted) {
                    HStack(spacing: 8) {
                        Image(systemName: "waveform.circle.fill").foregroundStyle(.blue)
                        Text(url.lastPathComponent)
                            .font(.app(.caption)).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        if clipPlayer.playingPath == url.path {
                            Button { clipPlayer.stop() } label: { Image(systemName: "stop.circle.fill") }
                                .buttonStyle(.borderless).help("Stop preview")
                        } else {
                            Button { clipPlayer.play(url.path) } label: { Image(systemName: "play.circle") }
                                .buttonStyle(.borderless).help("Preview reference")
                        }
                        Button { clearReference() } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.borderless).foregroundStyle(.secondary).help("Clear reference")
                    }
                }
            } else if refBusy {
                MediaDropWellFilled(isTargeted: isRefDropTargeted) { converting }
            } else {
                MediaDropWell(title: "Choose file…",
                              systemImage: "music.note",
                              caption: "A light touch: the model takes the overall feel and timbre from up to 30 seconds of the clip, it does not recreate the song.",
                              isTargeted: isRefDropTargeted,
                              action: chooseReferenceFile)
            }
            if let err = refError {
                Text(err).font(.app(.caption2)).foregroundStyle(.orange)
            }
        }
        .mediaDrop(.audio, isTargeted: $isRefDropTargeted) { urls in
            if let url = urls.first { acceptReference(url) }
        }
    }

    private var converting: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small)
            Text("Converting…").font(.app(.caption)).foregroundStyle(.secondary)
        }
    }

    private func chooseReferenceFile() {
        refError = nil
        let panel = OpenPanel.make()
        panel.allowedContentTypes = [.audio, .wav, .mp3, .mpeg4Audio, .aiff]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard AppActivation.runModal(panel) == .OK, let url = panel.url else { return }
        acceptReference(url)
    }

    /// Picked or dropped, a file becomes the reference the same way: a 48 kHz
    /// stereo transcode, or a visible reason instead of a clip that silently
    /// doesn't attach.
    private func acceptReference(_ url: URL) {
        guard !refBusy else { return }
        refError = nil
        refBusy = true
        transcode(url, maxSeconds: 30) { result in
            refBusy = false
            switch result {
            case .success(let wav): refAudioURL = wav
            case .failure(let err): refError = err.localizedDescription
            }
        }
    }

    private func clearReference() {
        if let url = refAudioURL { try? FileManager.default.removeItem(at: url) }
        refAudioURL = nil
    }

    /// Best-per-capability up front, everything else behind "Other Models", and
    /// the Download button ON the model — see `MediaModelChooser`. The transfer
    /// bar and residency both belong to the model, not to the track, so they
    /// sit with it rather than beside Generate.
    private var modelSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            modelChooser
            // ACE Music asks to be credited wherever its model is offered.
            if model.family == .acemusic {
                Link(destination: URL(string: "https://acemusic.ai")!) {
                    Text("Model by ACE Music").font(.app(.caption))
                }
            }
            if lanModel == nil && !downloads.bundleReady(model.bundle) {
                // Local-only models have no HF download yet — steer the user to
                // the on-device conversion instead of a Download button.
                if model.isLocalOnly { convertHint } else { BundleDownloadBar(bundle: model.bundle, showsStartButton: false) }
            }
        }
    }

    /// Residency rides the switcher's row: it is a property of the model, and
    /// the only thing about it the pane still has to say once it is picked.
    private var keepResidentToggle: AnyView {
        AnyView(
            Toggle(isOn: $keepResident) {
                Text("Keep model loaded after generating")
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
                .font(.app(.caption))
                .controlSize(.small)
                .help("On: the model stays resident so the next generation is instant. Off (default): it's unloaded to free GPU memory.")
        )
    }

    private var modelChooser: some View {
        MediaModelChooser.pane(
            all: MusicModelPreset.all,
            onThisMac: CustomMediaModels.musicPresets(from: server.allModels),
            capability: "music",
            selected: $model, lanModel: $lanModel,
            capabilityOf: { $0.capabilityLabel },
            resolveCustom: { [models = server.allModels] in
                CustomMediaModels.musicPreset(for: $0, from: models)
            },
            bundleOf: { $0.bundle },
            downloads: downloads, appState: appState,
            onDownloadFinished: { appState.refreshModels() },
            persist: { unresolvedId = nil; persist() },
            accessory: keepResidentToggle)
    }

    private var durationSection: some View {
        VStack(alignment: .leading, spacing: 2) {
            // YuE2 ends its own song after the last lyric; a length only caps it.
            if model.supportsAutoLength {
                Toggle(isOn: $autoLength) {
                    Text("Length: Auto").font(.app(.headline).weight(.semibold))
                }
                .toggleStyle(.checkbox)
                if autoLength {
                    Text(L10n.text(model.family == .acemusic
                         ? "The model picks the length, at least 30 seconds."
                         : "The model ends the song after the last lyric."))
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                }
            }
            if !(model.supportsAutoLength && autoLength) {
                // The box belongs NEXT to the label it edits. Right-justifying it
                // against the pane margin puts a number and its name at opposite
                // ends of a wide row with nothing between them to tie the two.
                HStack(spacing: 6) {
                    Text(model.endsOwnSong ? "Limit" : "Duration").font(.app(.headline).weight(.semibold))
                    // Typed entry beside the slider: the slider steps by 5 and
                    // landing on 95 s by dragging is not a thing anyone should do.
                    NumberField(range: durationRangeInt,
                                value: Binding(get: { Int(durationSeconds) },
                                               set: { durationSeconds = Double($0) }),
                                width: 52,
                                help: "Seconds. \(durationRangeInt.lowerBound)–\(durationRangeInt.upperBound) for this model.")
                    Text("sec · \(formattedDuration)").font(.app(.caption2)).foregroundStyle(.secondary)
                    Spacer()
                }
                Slider(value: $durationSeconds, in: model.durationRange, step: 5)
                if model.endsOwnSong {
                    Text("A limit with a few seconds of grace — the model ends the song earlier when it can.")
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                } else if model.family != .acestep {
                    Text("An upper bound — the model may end the song earlier.")
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                }
            }
        }
    }

    /// Label over control, pinned to the cell's leading edge.
    private func advancedCell<C: View>(_ label: String, @ViewBuilder control: () -> C) -> some View {
        // No `maxWidth: .infinity`: that stretched every cell across its whole
        // grid column, which reads as an arbitrary gap between two controls.
        // The cell hugs its content and the grid sets it at the leading edge.
        VStack(alignment: .leading, spacing: 2) {
            Text(L10n.text(label)).font(.app(.caption))
            control()
        }
    }

    /// The model's server-valid duration bounds as integers, for the typed box.
    private var durationRangeInt: ClosedRange<Int> {
        Int(model.durationRange.lowerBound)...Int(model.durationRange.upperBound)
    }

    /// The shared seed component (dice + forgiving paste). The pane's old bare
    /// TextField parsed with `Int(...)`, so a pasted "Seed: 3,847,592" fell
    /// through to -1 and rolled a RANDOM seed — the user believed they had
    /// reproduced a track and had not.
    private var seedControl: some View {
        SeedField(label: "Seed", placeholder: "Random",
                  range: -1...Int(UInt32.max), value: $seed)
    }

    private var formattedDuration: String {
        let s = Int(durationSeconds)
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    private var advancedSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            FoldingSectionHeader(title: "Advanced options", isExpanded: $showAdvanced)
            if showAdvanced { advancedBody }
        }
    }

    private var advancedBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Refinement passes. Music 3 only: ACE-Step Turbo is distillation-
            // fixed at 8 and the server ignores the field, so a control there
            // would visibly do nothing.
            if model.supportsSteps {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text("Quality passes").font(.app(.caption))
                        NumberField(range: model.stepsRange,
                                    value: Binding(get: { steps ?? model.fixedSteps },
                                                   set: { steps = $0 }),
                                    width: 52,
                                    help: "Flow-matching steps, \(model.stepsRange.lowerBound)–\(model.stepsRange.upperBound). Default \(model.fixedSteps).")
                        Spacer()
                    }
                    Slider(value: Binding(get: { Double(steps ?? model.fixedSteps) },
                                          set: { steps = Int($0.rounded()) }),
                           in: Double(model.stepsRange.lowerBound)...Double(model.stepsRange.upperBound),
                           step: 1)
                    Text("More passes means more detail and a slower render.")
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                }
            }
            if model.supportsSampling { samplingControls }
            // Dropdowns only — every choice is a value the server accepts,
            // "Auto" leaves the decision to the model (field omitted). The
            // whole musical-metadata knob set is ACE-Step's; Music 3 has no
            // equivalent (the server names each field a 400), so the controls
            // disappear with it — and `requestBody` gates the FIELDS too.
            // Tempo and key are supported by BOTH engines — conditioning fields
            // on ACE-Step, caption text on Music 3 — so they sit OUTSIDE the
            // acestep-only block. Hiding them on Music 3 read as "this model
            // cannot do tempo", which its own model card contradicts.
            // Tempo, key and seed share a row when the pane is wide enough and
            // WRAP when it is not. Never a fixed-width HStack: that set the
            // left pane's minimum width (~540 pt) above what the default
            // window gives it, and the HSplitView pushed the whole column
            // under the sidebar (live 2026-08-22). `FlowLayout` reports no
            // more width than it is offered, which is what holds that line.
            FlowLayout(spacing: 14, rowSpacing: 10) {
                if model.supportsTempoAndKey {
                    advancedCell("Tempo (BPM)") {
                        // Typed, because the server takes 30–300 and the ten
                        // anchors in the menu could not express 92. The menu stays
                        // as a shortcut for people who think in genres, not numbers.
                        HStack(spacing: 4) {
                            OptionalNumberField(range: MusicOptions.bpmRange, value: $bpm,
                                                placeholder: "Auto", width: 64,
                                                help: "\(MusicOptions.bpmRange.lowerBound)–\(MusicOptions.bpmRange.upperBound), or leave empty to let the model decide.")
                            Menu {
                                Button { bpm = nil } label: { Text("Auto")
                                    .font(.app(.body)) }
                                ForEach(MusicOptions.bpms, id: \.bpm) { opt in
                                    Button { bpm = opt.bpm } label: { Text(L10n.text(opt.label))
                                        .font(.app(.body)) }
                                }
                            } label: {
                                Image(systemName: "chevron.down").modifier(PaneChip(square: true))
                            }
                            .modifier(PaneChipMenu())
                            .help("Common tempos")
                        }
                    }
                    advancedCell("Key") {
                        Picker("", selection: $keyscale) {
                            Text("Auto").font(.app(.body)).tag("")
                            ForEach(MusicOptions.keyscales, id: \.self) { key in
                                Text(MusicOptions.keyLabel(key)).font(.app(.body)).tag(key)
                            }
                        }
                        .labelsHidden().pickerStyle(.menu).fixedSize()
                    }
                }
                if model.supportsMusicalMeta {
                    advancedCell("Vocal language") {
                        Picker("", selection: $vocalLanguage) {
                            ForEach(MusicOptions.languages, id: \.code) { opt in
                                Text(L10n.text(opt.label)).font(.app(.body)).tag(opt.code)
                            }
                        }
                        .labelsHidden().pickerStyle(.menu).fixedSize()
                    }
                    advancedCell("Time signature") {
                        Picker("", selection: $timesignature) {
                            Text("Auto").font(.app(.body)).tag("")
                            ForEach(MusicOptions.timeSignatures, id: \.value) { opt in
                                Text(L10n.text(opt.label)).font(.app(.body)).tag(opt.value)
                            }
                        }
                        .labelsHidden().pickerStyle(.menu).fixedSize()
                    }
                }
                seedControl
            }
            if model.supportsTempoAndKey && model.family == .minimaxMusic3 {
                Text("Tempo and key are written into the style prompt for this model — it has no separate fields for them.")
                    .font(.app(.caption2)).foregroundStyle(.secondary)
            }
            if model.supportsAceMusicScore && task == .text2music {
                VStack(alignment: .leading, spacing: 2) {
                    Toggle(isOn: $useAbc) {
                        Text("Plan ABC score before rendering").font(.app(.caption))
                    }
                    .toggleStyle(.checkbox)
                    Text("Writes an intermediate ABC score and saves it beside the WAV so you can edit and re-render in Cover mode.")
                        .font(.app(.caption2)).foregroundStyle(.secondary)
                }
            }
            Text("Same seed + prompt reproduces the track.")
                .font(.app(.caption2)).foregroundStyle(.secondary)
        }
    }

    /// HeartMuLa's sampler. Each control shows the server default until moved; Reset sends none.
    private var samplingControls: some View {
        VStack(alignment: .leading, spacing: 8) {
            samplingSlider("Guidance (CFG)", value: $cfgScale, fallback: 3.0, range: MusicModelPreset.cfgRange, step: 0.25,
                           note: "How closely the song follows the style tags. Higher is stricter, lower sounds more natural. Default 3.")
            samplingSlider("Temperature", value: $temperature, fallback: 1.0, range: MusicModelPreset.temperatureRange, step: 0.05,
                           note: "Lower plays it safe, higher takes more chances. Default 1.")
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text("Top-k").font(.app(.caption))
                    NumberField(range: MusicModelPreset.topKRange,
                                value: Binding(get: { topK ?? 50 }, set: { topK = $0 }),
                                width: 60, help: "Candidates per step, 1–1000. Default 50.")
                    Spacer()
                }
                Text("How many candidate sounds the model picks from at each step. Default 50.")
                    .font(.app(.caption2)).foregroundStyle(.secondary)
            }
            if cfgScale != nil || temperature != nil || topK != nil {
                Button { cfgScale = nil; temperature = nil; topK = nil } label: {
                    Text("Reset to defaults").font(.app(.caption))
                }
            }
        }
    }

    private func samplingSlider(_ label: String, value: Binding<Double?>, fallback: Double,
                                range: ClosedRange<Double>, step: Double, note: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text(L10n.text(label)).font(.app(.caption))
                Spacer()
                Text(String(format: "%.2f", value.wrappedValue ?? fallback))
                    .font(.app(.caption).monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: Binding(get: { value.wrappedValue ?? fallback }, set: { value.wrappedValue = $0 }),
                   in: range, step: step)
            Text(L10n.text(note)).font(.app(.caption2)).foregroundStyle(.secondary)
        }
    }

    private var actionRow: some View {
        HStack {
            if radio.isOn {
                Button {} label: {
                    Label("AI Radio is on", systemImage: "dot.radiowaves.left.and.right").font(.app(.body)).frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(true)
            } else if case .running(let step, let total, let message) = service.phase {
                let progress = MusicGenPlayback.buttonProgress(step: step, total: total, message: message)
                GeneratingBar(text: progress.text, fraction: progress.fraction)
                Button(role: .destructive) { service.cancel() } label: {
                    Image(systemName: "stop.fill").font(.app(.body))
                }
                .buttonStyle(.bordered)
                .help("Cancel generation")
            } else {
                Button { tryGenerate() } label: {
                    Label("Generate", systemImage: "music.note").font(.app(.body)).frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                          || !MusicGenRequest.lyricsSatisfied(model: model, lyrics: lyrics,
                                                              instrumental: instrumental)
                          || (sourceTask && srcAudioURL == nil)
                          || (model.supportsAceMusicScore && task == .cover
                              && score.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                          || (lanModel == nil && !downloads.bundleReady(model.bundle)))
            }
        }
    }

    private var convertHint: some View {
        VStack(alignment: .leading, spacing: 5) {
            Label("Weights not found", systemImage: "wrench.and.screwdriver")
                .font(.app(.caption).weight(.semibold)).foregroundStyle(.secondary)
            Text("\(model.name) has no download yet — convert the weights on-device with the matching script in the repo (see its README). They install to ~/.mlx-serve/models/local/.")
                .font(.app(.caption2)).foregroundStyle(.secondary)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.08)))
    }

    /// The player shows whatever played last, generated or picked from History;
    /// while generating or after a failure its title line says so.
    private func deck(width: CGFloat) -> some View {
        let (path, status) = deckState()
        return MlxAmpPlayer(player: clipPlayer, radio: radio, width: width, path: path,
                            showPlaylist: $showPlaylist, radioTheme: $radioTheme, onRadioStart: { startRadio() }, onRadioStop: { confirmStopRadio = true }, status: status, onShowLog: { showLogWindow() })
    }

    private var modernDeck: some View {
        let (path, status) = deckState()
        return ModernAudioDeck(player: clipPlayer, radio: radio, path: path, showPlaylist: $showPlaylist, radioTheme: $radioTheme,
                               onRadioStart: { startRadio() }, onRadioStop: { confirmStopRadio = true },
                               status: status, onShowLog: { showLogWindow() })
    }

    /// The track the deck holds and what its title says instead, for either look.
    private func deckState() -> (path: String, status: MlxAmpPlayer.Status?) {
        var status: MlxAmpPlayer.Status?
        // The radio's progress lives in its own strip; the title keeps the track playing.
        if let p = MusicGenPlayback.deckProgress(phase: service.phase, radioOn: radio.isOn,
                                                 playing: clipPlayer.playingPath != nil) {
            status = .busy(p.message, progress: p.progress)
        } else if !radio.isOn, case .failed(let message) = service.phase {
            status = .failed(message)
        }
        // Before anything has played, the deck holds the newest track so Play
        // has something to start.
        let path = clipPlayer.loadedPath ?? service.recent.first ?? ""
        if path.isEmpty, status == nil, case .idle = service.phase { status = .busy(L10n.text("No music yet"), progress: nil) }
        return (path, status)
    }

    private func showLogWindow() {
        AppActivation.openWindow(id: "serverLog", using: openWindow)
    }

    private var outputFolderLink: some View {
        Button {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: MediaStorage.musicRoot)])
        } label: {
            Label("Open output folder in Finder", systemImage: "folder").font(.app(.caption))
        }
        .buttonStyle(.borderless)
        .foregroundStyle(.secondary)
        .help(MediaStorage.musicRoot)
    }

    // MARK: - Sticky settings

    private func adoptUsePick() {
        guard let preset = appState.takeMediaPick(.music, catalog: MusicModelPreset.all, custom: CustomMediaModels.musicPreset(for:from:)) else { return }
        lanModel = nil
        unresolvedId = nil
        model = preset
        // Saved here as in the chooser: picking the current preset fires no onChange.
        persist()
    }

    private func hydrate() {
        let s = MusicGenSettings.load()
        model = s.resolvedModel(models: appState.mediaRows())
        lanModel = LanPick.lanId(s.modelId)
        unresolvedId = lanModel != nil || model.id == s.modelId ? nil : s.modelId
        durationSeconds = Double(s.durationSeconds)
        autoLength = s.autoLength
        vocalLanguage = s.vocalLanguage
        keepResident = s.keepResident
        bpm = s.bpm
        keyscale = s.keyscale
        timesignature = s.timesignature
        seed = s.seed
        steps = s.steps
        instrumental = s.instrumental
        plan = s.plan
        score = s.score
        useAbc = s.useAbc
        showAdvanced = s.showAdvanced
        prompt = s.prompt
        lyrics = s.lyrics
        lyricsHeight = PromptEditorHeight.clamp(s.lyricsHeight)
        refAudioURL = s.refAudioPath.flatMap { FileManager.default.fileExists(atPath: $0) ? URL(fileURLWithPath: $0) : nil }
        task = model.availableTasks.contains(s.task) ? s.task : .text2music
        srcAudioURL = s.srcAudioPath.flatMap { FileManager.default.fileExists(atPath: $0) ? URL(fileURLWithPath: $0) : nil }
        srcSeconds = srcAudioURL.flatMap { SourceTrackLength.seconds(ofWavAt: $0) }
        coverStrength = s.coverStrength
        coverNoiseStrength = s.coverNoiseStrength
        trackClasses = s.trackClasses
        cfgScale = s.cfgScale
        temperature = s.temperature
        topK = s.topK
    }

    /// Every sticky field, as the blob it would persist to — `Equatable`, so
    /// one `onChange` covers all of them.
    private var stickySnapshot: MusicGenSettings {
        var s = MusicGenSettings()
        s.modelId = unresolvedId ?? LanPick.persisted(lanModel: lanModel, presetId: model.id)
        s.durationSeconds = Int(durationSeconds)
        s.autoLength = autoLength
        s.vocalLanguage = vocalLanguage
        s.keepResident = keepResident
        s.bpm = bpm
        s.keyscale = keyscale
        s.timesignature = timesignature
        s.seed = seed
        s.steps = steps
        s.instrumental = instrumental
        s.plan = plan
        s.score = score
        s.useAbc = useAbc
        s.showAdvanced = showAdvanced
        s.prompt = prompt
        s.lyrics = lyrics
        s.lyricsHeight = PromptEditorHeight.clamp(lyricsHeight)
        s.refAudioPath = refAudioURL?.path
        s.task = task
        s.srcAudioPath = srcAudioURL?.path
        s.coverStrength = coverStrength
        s.coverNoiseStrength = coverNoiseStrength
        s.trackClasses = trackClasses
        s.cfgScale = cfgScale
        s.temperature = temperature
        s.topK = topK
        return s
    }

    private func persist() { stickySnapshot.save() }


    // MARK: - Examples

    /// Style-prompt Templates menu: Save current + your saved styles (with a
    /// Delete submenu) + the built-in genre starters.
    private var styleExamplesMenu: some View {
        Menu {
            Button {
                saveTitle = MusicPromptStore.autoTitle(from: prompt)
                showSaveStyle = true
            } label: { Text("Save current…")
                .font(.app(.body)) }
            .disabled(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            if !library.savedStyles.isEmpty {
                Section("Saved") {
                    ForEach(library.savedStyles) { p in
                        Button { prompt = p.body } label: { Text(L10n.text(p.title))
                            .font(.app(.body)) }
                    }
                }
                Menu("Delete saved…") {
                    ForEach(library.savedStyles) { p in
                        Button(role: .destructive) { library.deleteStyle(title: p.title) } label: {
                            Label(L10n.text(p.title), systemImage: "trash")
                        }
                    }
                }
            }
            // Named after the engine, because the two sets are not
            // interchangeable: ACE-Step reads a one-line genre description and
            // Music 3 a structured caption.
            Section("Example templates for \(engineName)") {
                ForEach(MusicPrompt.builtinStyles(for: model.family)) { p in
                    Button { prompt = p.body } label: { Text(L10n.text(p.title))
                        .font(.app(.body)) }
                }
            }
        } label: {
            templatesChip
        }
        .modifier(PaneChipMenu())
    }

    /// The menu's own button face: the system indicator is hidden so the
    /// chevron sits INSIDE the chip, beside the word.
    private var templatesChip: some View {
        HStack(spacing: 5) {
            Text("Templates").font(.app(.body))
            Image(systemName: "chevron.down")
        }
        .modifier(PaneChip())
    }

    /// Lyrics Templates menu: Save current + your saved lyrics (with a Delete
    /// submenu) + built-in ORIGINAL lyric templates to start from.
    private var lyricsExamplesMenu: some View {
        Menu {
            Button {
                saveTitle = MusicPromptStore.autoTitle(from: lyrics)
                showSaveLyrics = true
            } label: { Text("Save current…")
                .font(.app(.body)) }
            .disabled(lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            if !library.savedLyrics.isEmpty {
                Section("Saved") {
                    ForEach(library.savedLyrics) { p in
                        Button { lyrics = p.body } label: { Text(L10n.text(p.title))
                            .font(.app(.body)) }
                    }
                }
                Menu("Delete saved…") {
                    ForEach(library.savedLyrics) { p in
                        Button(role: .destructive) { library.deleteLyrics(title: p.title) } label: {
                            Label(L10n.text(p.title), systemImage: "trash")
                        }
                    }
                }
            }
            Section("Example templates") {
                ForEach(MusicPrompt.builtinLyrics(for: model.family)) { p in
                    Button { lyrics = p.body } label: { Text(L10n.text(p.title))
                        .font(.app(.body)) }
                }
            }
        } label: {
            templatesChip
        }
        .modifier(PaneChipMenu())
    }

    // MARK: - Generate

    private func currentRequest() -> MusicGenRequest {
        MusicGenRequest(
            model: model,
            prompt: prompt,
            lyrics: lyrics,
            instrumental: instrumental,
            vocalLanguage: vocalLanguage,
            bpm: bpm,
            keyscale: keyscale,
            timesignature: timesignature,
            durationSeconds: Int(durationSeconds),
            autoLength: autoLength,
            seed: seed,
            steps: steps,
            keepResident: keepResident,
            plan: plan,
            score: score,
            useAbc: useAbc,
            refAudioPath: refAudioURL?.path,
            task: task,
            srcAudioPath: srcAudioURL?.path,
            coverStrength: coverStrength,
            coverNoiseStrength: coverNoiseStrength,
            trackClasses: trackClasses,
            cfgScale: cfgScale,
            temperature: temperature,
            topK: topK,
            lanModelId: lanModel
        )
    }

    private func startRadio() {
        guard !radioTheme.isBlank else { return }
        appState.mediaPick = nil
        persist()
        radio.start(theme: radioTheme, template: currentRequest(), service: service, server: server,
                    downloads: downloads, appState: appState)
    }

    private func tryGenerate() {
        appState.mediaPick = nil
        let req = currentRequest()
        persist()
        let total = RAMChecker.totalGB
        let needed = model.approxRAMGB
        if total < needed {
            ramWarningMessage = "This model needs about \(needed) GB of RAM, but your Mac has \(total) GB total. It may run very slowly or fail. Continue?"
            pendingRequest = req
            showRAMWarning = true
            return
        }
        service.generate(req, server: server, downloads: downloads)
    }
}

/// What the Music pane does with playback while a song generates: the song that
/// is playing keeps playing, and the new one takes over once it is done.
enum MusicGenPlayback {
    /// The track to switch to on a phase change; the radio plays its own.
    static func trackToPlay(on phase: MusicGenService.Phase, radioOn: Bool) -> String? {
        guard !radioOn, case .completed(let path) = phase else { return nil }
        return path
    }

    /// The deck's generation readout, or nil while a song is playing: the deck
    /// keeps showing that song, and the progress is on the Generate button.
    static func deckProgress(phase: MusicGenService.Phase, radioOn: Bool,
                             playing: Bool) -> (message: String, progress: Double?)? {
        guard !radioOn, !playing, case .running(let step, let total, let message) = phase else { return nil }
        return (message, total == 0 ? nil : Double(step) / Double(max(1, total)))
    }

    /// The Generate button while it runs; a total of 0 means the length is the model's to decide.
    static func buttonProgress(step: Int, total: Int, message: String) -> (text: String, fraction: Double?) {
        guard total > 0 else { return (message, nil) }
        let fraction = min(1, Double(step) / Double(total))
        return ("\(message) \(Int((fraction * 100).rounded()))%", fraction)
    }
}

/// The Generate button turned into its own progress bar: the fill is how far
/// the song is, the spinner says it is still working when there is no total.
private struct GeneratingBar: View {
    let text: String
    let fraction: Double?

    var body: some View {
        ZStack(alignment: .leading) {
            RoundedRectangle(cornerRadius: 6).fill(Color.accentColor.opacity(0.55))
            if let fraction {
                GeometryReader { g in
                    RoundedRectangle(cornerRadius: 6).fill(Color.accentColor)
                        .frame(width: g.size.width * fraction)
                }
            }
            HStack(spacing: 6) {
                ProgressView().controlSize(.small).environment(\.colorScheme, .dark)
                Text(verbatim: text).font(.app(.body)).lineLimit(1).truncationMode(.tail)
            }
            .foregroundStyle(.white)
            .padding(.horizontal, 10)
            .frame(maxWidth: .infinity)
        }
        .frame(height: 28)
        .accessibilityElement(children: .combine)
    }
}

/// Above the Music settings while AI Radio runs: a card inside the column's
/// margin, so it reaches neither the floating sidebar nor the window's edge.
struct RadioLockBanner: View {
    var body: some View {
        Label("AI Radio is running. Settings are locked until you stop it.", systemImage: "lock.fill")
            .font(.app(.caption)).padding(8).frame(maxWidth: .infinity)
            .glassEffect(.regular, in: .rect(cornerRadius: 8))
            .padding([.horizontal, .top], 16)
    }
}
