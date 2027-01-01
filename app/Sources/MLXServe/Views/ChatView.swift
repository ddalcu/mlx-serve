import SwiftUI
import PDFKit
import UniformTypeIdentifiers
import AppKit

/// A tool-call awaiting user approval. The agent loop suspends on
/// `continuation` while the SwiftUI sheet shows the request; the sheet's
/// buttons resume it with the user's choice.
struct ToolApprovalRequest: Identifiable {
    var id = UUID()
    var allowsAlways = true
    /// The chat that asked; nil for voice, which shows its own card.
    var sessionId: UUID? = nil
    let toolName: String
    let arguments: [String: String]
    /// Raw JSON arguments — used when `arguments` is the post-parse dict but
    /// we want to display the verbatim JSON (handy for nested objects /
    /// arrays the dict-flattening loses).
    let rawArguments: String
    let continuation: CheckedContinuation<ToolApprovalChoice, Never>
}

enum ToolApprovalChoice {
    case allow
    case deny
}

/// Sheet body. Renders the tool name, a pretty-printed argument block, and
/// three buttons. Allow / Deny resume the continuation with that choice;
/// Always Allow also flips the asking chat's allow-all flag.
struct ToolApprovalSheet: View {
    let request: ToolApprovalRequest
    /// Which chat is asking: the sheet can come up over another one.
    var chatTitle: String? = nil
    let onAllow: () -> Void
    let onDeny: () -> Void
    let onAllowAll: () -> Void

    /// Short, human-readable summary for the most common tools. Falls back to
    /// "Run <tool>" so unknown tools (e.g. MCP server tools) still render.
    private var headline: String {
        switch request.toolName {
        case "shell":      return "Run a shell command"
        case "cwd":        return "Change working directory"
        case "writeFile":  return "Write a file"
        case "editFile":   return "Edit a file"
        case "readFile":   return "Read a file"
        case "searchFiles":return "Search the workspace"
        case "listFiles":  return "List files"
        case "browse":     return "Browse the web"
        case "webSearch":  return "Search the web"
        case "saveMemory": return "Save a memory"
        case "generate_image": return "Generate an image"
        case "generate_speech": return "Generate spoken audio"
        case "generate_music": return "Generate a music track"
        case "generate_sound": return "Generate a sound effect"
        case "generate_video": return "Generate a video"
        default:           return "Run \(request.toolName)"
        }
    }

    /// Sorted arg pairs. Prefer the parsed dict; if it's empty (raw is the
    /// only source of truth for arrays/objects), show the raw JSON inline.
    private var argPairs: [(String, String)] {
        request.arguments.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.app(.title2))
                    .foregroundStyle(.orange)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L10n.text("Allow this tool call?"))
                        .font(.app(.headline))
                    Text(L10n.text(headline))
                        .font(.app(.subheadline))
                        .foregroundStyle(.secondary)
                    if let chatTitle {
                        Label(chatTitle, systemImage: "bubble.left")
                            .font(.app(.caption))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                Spacer()
            }

            VStack(alignment: .leading, spacing: 6) {
                Text(L10n.format("Tool: %@", request.toolName))
                    .font(.app(.caption).weight(.semibold))
                    .foregroundStyle(.secondary)
                if argPairs.isEmpty && !request.rawArguments.isEmpty {
                    ScrollView {
                        Text(L10n.text(request.rawArguments))
                            .font(.app(.subheadline, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                    }
                    .frame(maxHeight: 200)
                    .background(Color(NSColor.textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                } else if argPairs.isEmpty {
                    Text("(no arguments)")
                        .font(.app(.caption).italic())
                        .foregroundStyle(.tertiary)
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(argPairs, id: \.0) { (k, v) in
                                HStack(alignment: .firstTextBaseline, spacing: 6) {
                                    Text(L10n.text(k))
                                        .font(.app(.subheadline, design: .monospaced).weight(.semibold))
                                        .foregroundStyle(.secondary)
                                    Text(L10n.text(v))
                                        .font(.app(.subheadline, design: .monospaced))
                                        .textSelection(.enabled)
                                        .lineLimit(8)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                    }
                    .frame(maxHeight: 240)
                    .background(Color(NSColor.textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                }
            }

            HStack(spacing: 8) {
                Button(role: .destructive) {
                    onDeny()
                } label: {
                    Text("Deny").font(.app(.body)).frame(minWidth: 70)
                }
                .keyboardShortcut(.cancelAction)

                Spacer()

                if request.allowsAlways {
                    Button {
                        onAllowAll()
                    } label: {
                        Text("Allow all tools this session").font(.app(.body)).frame(minWidth: 180)
                    }
                }

                Button {
                    onAllow()
                } label: {
                    Text("Allow").font(.app(.body)).frame(minWidth: 70)
                }
                .keyboardShortcut(.defaultAction)
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(20)
        .frame(width: 520)
    }
}

/// The window's approval sheet, over whichever pane is up: the chat that asked
/// may not be on screen.
private struct ToolApprovalPresenter: ViewModifier {
    @ObservedObject var approvals: ToolApprovals
    let chatTitle: (UUID?) -> String?

    func body(content: Content) -> some View {
        // Only an answer removes a request, so a dismissal writes nothing back.
        let first = Binding(get: { approvals.pending.first }, set: { _ in })
        content.sheet(item: first) { req in
            ToolApprovalSheet(request: req,
                              chatTitle: chatTitle(req.sessionId),
                              onAllow: { approvals.resolve(req.id, .allow) },
                              onDeny: { approvals.resolve(req.id, .deny) },
                              onAllowAll: { approvals.resolve(req.id, .allow, allowAll: true) })
                // The next request can take over an open sheet, whose buttons
                // would keep this one's actions.
                .id(req.id)
        }
    }
}

/// Horizontal strip of pending attachment chips (images, documents, audio) shown
/// above the message input. Extracted from `ChatDetailView` so its body stays
/// within the Swift type-checker's complexity budget.
private struct AttachmentPreviewRow: View {
    @Binding var images: [PendingImage]
    @Binding var docs: [PendingTextDoc]
    @Binding var videos: [ChatVideo]
    @Binding var audio: [ChatAudio]

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(Array(images.enumerated()), id: \.offset) { idx, pending in
                    imageChip(idx: idx, img: pending.image)
                }
                // Each `detail` is localized by its producer, not by `fileChip`:
                // a format key has to be completed BEFORE the catalog lookup, or
                // the lookup keys on the finished sentence and can never match.
                ForEach(Array(docs.enumerated()), id: \.offset) { idx, doc in
                    fileChip(idx: idx, name: doc.name,
                             detail: doc.kind == .pdf ? L10n.format("PDF · %lld chars", doc.text.count) : L10n.format("Text · %lld chars", doc.text.count),
                             icon: doc.kind == .pdf ? "doc.text.fill" : "doc.plaintext.fill",
                             tint: doc.kind == .pdf ? .red : .blue) { docs.remove(at: idx) }
                }
                ForEach(Array(videos.enumerated()), id: \.offset) { idx, vid in
                    fileChip(idx: idx, name: vid.name, detail: L10n.format("Video · %lld frames", vid.frameCount),
                             icon: "video.fill", tint: .orange) { videos.remove(at: idx) }
                }
                ForEach(Array(audio.enumerated()), id: \.offset) { idx, clip in
                    fileChip(idx: idx, name: clip.name, detail: L10n.format("Audio · %.1fs", clip.durationSeconds),
                             icon: "waveform", tint: .purple) { audio.remove(at: idx) }
                }
            }
        }
        .frame(height: 64)
    }

    @ViewBuilder
    private func removeButton(_ action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: "xmark.circle.fill")
                .font(.app(.body))
                .foregroundStyle(.white)
                .background(Circle().fill(.black.opacity(0.5)))
        }
        .buttonStyle(.plain)
        .offset(x: 4, y: -4)
    }

    @ViewBuilder
    private func imageChip(idx: Int, img: NSImage) -> some View {
        ZStack(alignment: .topTrailing) {
            Image(nsImage: img)
                .resizable()
                .aspectRatio(contentMode: .fill)
                .frame(width: 56, height: 56)
                .clipShape(RoundedRectangle(cornerRadius: 8))
            removeButton { images.remove(at: idx) }
        }
    }

    @ViewBuilder
    private func fileChip(idx: Int, name: String, detail: String, icon: String, tint: Color, remove: @escaping () -> Void) -> some View {
        ZStack(alignment: .topTrailing) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.app(.title2))
                    .foregroundStyle(.white)
                    .frame(width: 32, height: 32)
                    .background(tint.opacity(0.85))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                VStack(alignment: .leading, spacing: 1) {
                    Text(name)
                        .font(.app(.caption).weight(.medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    // Verbatim: every caller hands in text its producer already
                    // localized, so a lookup here would re-key the sentence.
                    Text(detail)
                        .font(.app(.caption2))
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .frame(maxWidth: 200, minHeight: 56, maxHeight: 56)
            .background(Color.secondary.opacity(0.15))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            removeButton(remove)
        }
    }
}

/// A chat image decoded off-main once, not per bubble redraw.
private struct AttachmentImageCell: View {
    let image: ChatImage
    @State private var decoded: NSImage?
    @State private var undecodable = false

    var body: some View {
        Group {
            if let decoded {
                // `.fill`: the rounded corners clip the frame,
                // so a letterboxed picture keeps square corners.
                Image(nsImage: decoded)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: ChatImagePreview.displayWidth(for: decoded),
                           height: ChatMetrics.attachmentHeight)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .onTapGesture(count: 2) { ChatImagePreview.openInPreview(image) }
                    .help("Double-click to open in Preview")
            } else if !undecodable {
                // Hold the row's height so the transcript does not jump.
                Color.clear
                    .frame(width: ChatMetrics.attachmentHeight,
                           height: ChatMetrics.attachmentHeight)
            }
        }
        .task(id: image.id) {
            let loaded = await MediaImage.load(data: image.data,
                                               id: image.id.uuidString,
                                               maxPixel: 1536)
            guard !Task.isCancelled else { return }
            if let loaded { decoded = loaded } else { undecodable = true }
        }
    }
}

/// Chip for the attached document folder (mini RAG): shows live indexing
/// progress, then the indexed file/chunk totals, with an ✕ to detach. Styled
/// to match the `AttachmentPreviewRow` file chips.
private struct DocumentFolderChip: View {
    @ObservedObject var index: DocumentIndex
    let onRemove: () -> Void

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: iconName)
                .font(.app(.title2))
                .foregroundStyle(.white)
                .frame(width: 32, height: 32)
                .background(tint.opacity(0.85))
                .clipShape(RoundedRectangle(cornerRadius: 6))
            VStack(alignment: .leading, spacing: 1) {
                Text(L10n.text(index.folderName))
                    .font(.app(.caption).weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(L10n.text(statusText))
                    .font(.app(.caption2))
                    .foregroundStyle(.secondary)
            }
            if case .indexing(let done, let total) = index.state {
                ProgressView(value: total > 0 ? Double(done) / Double(total) : 0)
                    .progressViewStyle(.linear)
                    .frame(width: 70)
            }
            Button(action: onRemove) {
                Image(systemName: "xmark.circle.fill")
                    .font(.app(.body))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Detach folder")
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .frame(maxWidth: 320, minHeight: 44, alignment: .leading)
        .background(Color.secondary.opacity(0.15))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var iconName: String {
        if case .failed = index.state { return "exclamationmark.triangle.fill" }
        return "folder.fill"
    }

    private var tint: Color {
        if case .failed = index.state { return .orange }
        return .blue
    }

    private var statusText: String {
        switch index.state {
        case .preparing:
            return "Preparing embeddings…"
        case .indexing(let done, let total):
            return total > 0 ? "Indexing \(done)/\(total) files…" : "Scanning folder…"
        case .ready(let files, let chunks):
            return "\(files) files · \(chunks) excerpts — ask away"
        case .failed(let msg):
            return msg
        }
    }
}

/// Record-audio button shown next to the paperclip on audio-capable models.
/// Tap to start (mic icon), tap again to stop (red pill with elapsed time).
private struct MicButton: View {
    @ObservedObject var recorder: AudioRecorder
    let toggle: () -> Void

    var body: some View {
        Button(action: toggle) {
            HStack(spacing: 4) {
                Image(systemName: recorder.isRecording ? "stop.fill" : "mic.fill")
                    .font(.app(.callout, weight: .medium))
                if recorder.isRecording {
                    Text(timeString(recorder.duration))
                        .font(.app(.caption2).monospacedDigit().weight(.medium))
                }
            }
            .foregroundStyle(recorder.isRecording ? Color.white : Color.secondary)
            .frame(minWidth: ChatMetrics.composerIconSize,
                   minHeight: ChatMetrics.composerIconSize, maxHeight: ChatMetrics.composerIconSize)
            .padding(.horizontal, recorder.isRecording ? 8 : 0)
            .background(recorder.isRecording ? Color.red : Color.secondary.opacity(0.15))
            .clipShape(Capsule())
            .overlay(alignment: .leading) {
                if recorder.isRecording {
                    Circle().fill(Color.white.opacity(0.9))
                        .frame(width: 5, height: 5)
                        .scaleEffect(0.6 + 0.4 * CGFloat(recorder.level))
                        .padding(.leading, 3)
                        .allowsHitTesting(false)
                }
            }
            // Same full-height frame as the attach/send controls so the
            // bottom-aligned composer row centers everything against the pill.
            .frame(minWidth: ChatMetrics.composerControlSize, minHeight: ChatMetrics.composerControlSize)
        }
        .buttonStyle(.plain)
        .help(recorder.isRecording ? "Stop recording and attach" : "Record audio for the model to hear")
    }

    private func timeString(_ t: TimeInterval) -> String {
        let s = Int(t)
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// What a pasted/dropped file URL should become, by extension + directory flag.
/// A top-level (non-`@MainActor`) type so the routing is unit-testable without
/// the rendered view — it mirrors the attach button's dispatch (see ChatPasteTests).
enum PasteFileKind: String, Equatable {
    case folder, pdf, text, audio, video, image, unhandled

    static func classify(ext: String, isDirectory: Bool, audioSupported: Bool, videoSupported: Bool = false) -> PasteFileKind {
        if isDirectory { return .folder }
        let e = ext.lowercased()
        if e == "pdf" { return .pdf }
        if TextAttachment.isTextFile(ext: e) { return .text }
        if let ut = UTType(filenameExtension: e) {
            if ut.conforms(to: .audio) { return audioSupported ? .audio : .unhandled }
            if ut.conforms(to: .movie) { return videoSupported ? .video : .unhandled }
            if ut.conforms(to: .image) { return .image }
        }
        return .unhandled
    }
}

struct ChatView: View {
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var server: ServerManager
    /// The two-column (chat) split's visibility.
    @State private var columnVisibility = NavigationSplitViewVisibility.automatic
    /// The three-column (Tasks / Agents) split's visibility. `.all` is the only
    /// value that means "show all three" — the state above cannot supply it.
    @State private var tasksColumnVisibility = NavigationSplitViewVisibility.all
    /// The Agents pane's editing state, owned here so it survives while the
    /// user moves between agents. The standalone Agents window owns its own —
    /// two surfaces editing one draft would fight over it.
    @StateObject private var agentsModel = AgentsWorkspaceModel()
    /// Flipped by the gate sheet's Cancel, and by nothing else.
    @State private var gateCancelled = false

    /// The starter recommendation this Mac gets — same function the welcome
    /// window and the Model Browser read.
    private var starterPick: RecommendedModelPick {
        RecommendedModelPick.starterPick(memory: .current())
    }

    /// Blocking whenever nothing on this Mac can serve a chat. The progress
    /// argument is nil here on purpose: this only decides WHETHER to block, and
    /// `appState.localModels` is what flips it back. The sheet itself observes
    /// the download manager for the live figure.
    private var gateIsBlocking: Bool {
        ChatGateState.resolve(localModels: appState.localModels,
                              activeDownload: nil,
                              lanChatModelCount: server.lanModels(capability: "chat").count).isBlocking
    }

    var body: some View {
        // Tasks gets a THIRD column: its list belongs beside the app's sidebar,
        // not inside the content area — a list of tasks is navigation, and
        // nesting it in the detail column made the window look like it had two
        // unrelated sidebars stacked horizontally.
        Group {
            if appState.chatWorkspace.isThreeColumn {
                threeColumnSplitView
            } else {
                standardSplitView
            }
        }
        // Reads one object, handed over explicitly: no environment to forget at the sheet.
        .sheet(isPresented: $appState.usageDashboardPresented) {
            UsageDashboardSheet(usage: server.usage)
        }
        // Typed turns only: voice approves inline next to its orb (and in the tray).
        .modifier(ToolApprovalPresenter(approvals: appState.chatEngine.approvals,
                                        chatTitle: approvalChatTitle))
    }

    private func approvalChatTitle(_ id: UUID?) -> String? {
        guard let session = appState.chatSessions.first(where: { $0.id == id }) else { return nil }
        let title = ChatSessionTitle.display(title: session.title,
                                             agentName: appState.agents.agent(id: session.agentId)?.name)
        return ChatSessionTitle.isPlaceholder(title) ? L10n.text(title) : title
    }

    /// The three-column modes (Tasks, Agents), in ONE split view.
    @ViewBuilder
    private var threeColumnSplitView: some View {
        NavigationSplitView(columnVisibility: $tasksColumnVisibility) {
            ChatSidebar()
                .navigationSplitViewColumnWidth(min: 180, ideal: 220, max: 280)
        } content: {
            // A pane TYPE, never `SomeView().someProperty`: an environment
            // reader has to be the column itself, or its @EnvironmentObject is
            // read out of a value SwiftUI never installed (see `TaskListPane`).
            Group {
                if appState.chatWorkspace.isAgents {
                    AgentListPane(model: agentsModel)
                } else {
                    TaskListPane()
                }
            }
            .navigationSplitViewColumnWidth(min: 240, ideal: 280, max: 340)
        } detail: {
            Group {
                if appState.chatWorkspace.isAgents {
                    AgentDetailPane(model: agentsModel)
                } else {
                    TaskDetailPane()
                }
            }
        }
        .navigationTitle("")
        // Nothing lives in the toolbar here — each pane draws its own title
        // row — so the band carries no material. Its BAR still has to exist:
        .toolbarBackground(.hidden, for: .windowToolbar)
        .onAppear { AppActivation.focus() }
    }

    private var standardSplitView: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            ChatSidebar()
                .navigationSplitViewColumnWidth(min: 180, ideal: 220, max: 280)
        } detail: {
            // Two modes in one column: the transcript, or the model browser
            // (`ChatWorkspace`). The browser used to be its own Window, so
            // every route to it was a route OUT of this one — and a window the
            // user then had to find their own way back from.
            if case .models(let section) = appState.chatWorkspace {
                // Content only — the sections and the way back are the SIDEBAR
                // while this mode is up (`ChatSidebar.modelsRow`).
                ModelBrowserPane(section: Binding(
                    get: { section },
                    set: { appState.selectModelSection($0) }))
            } else if appState.chatWorkspace.isSettings {
                SettingsView()
            } else if case .terminal(let id) = appState.chatWorkspace {
                TerminalPane(sessionId: id)
            } else if case .create(let experiment) = appState.chatWorkspace {
                // The four generators were four Window scenes; they are pages
                // of this window now. Each keeps its own view untouched — only
                // the hosting moved.
                createPane(experiment)
            } else if let sessionId = appState.activeChatId,
               appState.chatSessions.contains(where: { $0.id == sessionId }) {
                ChatDetailView(sessionId: sessionId)
            } else {
                // No conversation yet — open one immediately rather than showing
                // a "Start a conversation" wall with a button. The first thing a
                // chat app should present is somewhere to type: `ChatDetailView`
                // already renders the greeting above a centered composer while a
                // session has no messages, so a fresh launch and a fresh chat
                // look the same. Creating it in `onAppear` (not during the view
                // update) keeps SwiftUI from seeing state mutate mid-layout; the
                // branch can only fire once, because it sets `activeChatId`.
                Color.clear
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .onAppear { _ = appState.newChatSession() }
            }
        }
        .navigationTitle("")
        // No toolbar material in ANY of this split's modes — the transcript,
        // Models, Settings and the Create pages alike (the three-column split
        // carries the same modifier). On the SPLIT, not on ChatDetailView:
        // there it covered only conversation mode, and the chrome flipped as
        // you switched panes. The BAR itself stays — the traffic lights and
        // the sidebar-collapse button live in it (live 2026-08-09); see the
        // long note above `threeColumnSplitView` and ChatDetailView's body.
        .toolbarBackground(.hidden, for: .windowToolbar)
        // Blocking: the setter drops SwiftUI's own dismissals, so nothing but
        // Cancel takes this sheet down. The getter is recomputed every update,
        // so it also clears ITSELF the moment a chat model lands.
        .sheet(isPresented: Binding(
            get: {
                ChatWorkspace.gateShouldPresent(gateIsBlocking: gateIsBlocking,
                                                cancelled: gateCancelled,
                                                workspace: appState.chatWorkspace,
                                                welcomePresented: appState.showWelcome,
                                                palettePresented: appState.modelPalettePresented,
                                                usagePresented: appState.usageDashboardPresented)
            },
            set: { _ in })) {
            ChatModelGateSheet(pick: starterPick, onCancel: cancelGate)
                .environmentObject(appState)
                .environmentObject(appState.downloads)
                .environmentObject(server)
        }
        .onAppear {
            // Menu bar apps need explicit activation for keyboard focus — and
            // the `.regular` flip must come FIRST. (The old comment here claimed
            // ActivationPolicyManager would handle it "when this window becomes
            // key", which is the bug: an inactive accessory app has no key
            // window, so that notification never arrives.)
            DispatchQueue.main.async {
                AppActivation.focus()
            }
            // The gate reads `localModels`; a chat window opened right after a
            // download landed elsewhere must not show a stale one.
            appState.refreshModels()
        }
    }

    /// One generator page. `GenExperiment` is the shared catalogue (tray tiles,
    /// discovery chips, Tools menu), so this switch is the only place that maps
    /// a case to its view and cannot fall out of sync with what is offered.
    @ViewBuilder
    private func createPane(_ experiment: GenExperiment) -> some View {
        switch experiment {
        case .image:   ImageGenView().environmentObject(appState.imageGen)
        case .video:   VideoGenView().environmentObject(appState.videoGen)
        case .audio:   AudioGenView()
                           .environmentObject(appState.audioGen)
                           .environmentObject(appState.musicGen)
                           .environmentObject(appState.soundGen)
        case .model3d: Model3DGenView().environmentObject(appState.model3dGen)
        }
    }

    /// Cancel on the gate: end the sheet, THEN close the window. Both halves
    /// are required and the order is load-bearing — a window with an attached
    /// sheet can't be closed, and dismissing to the composer underneath is the
    /// dead end this gate exists to replace.
    /// Ends the sheet and leaves the window open to look around; it comes back
    /// the next time the chat window opens with nothing to chat with.
    private func cancelGate() {
        gateCancelled = true
    }
}

/// Drag-to-reorder for one sidebar row: the row is a drag source carrying its
/// id, and a drop target that takes the dragged row into its slot the moment
/// the drag ENTERS it. `onDrag`/`onDrop` rather than `.draggable`, because the
/// live reorder needs `dropEntered`, which only a `DropDelegate` gets.
struct SidebarReorder: ViewModifier {
    let id: UUID
    @Binding var dragging: UUID?
    let move: (UUID, UUID) -> Void

    func body(content: Content) -> some View {
        content
            .onDrag {
                dragging = id
                return NSItemProvider(object: id.uuidString as NSString)
            }
            .onDrop(of: [.text], delegate: Delegate(id: id, dragging: $dragging, move: move))
    }

    private struct Delegate: DropDelegate {
        let id: UUID
        @Binding var dragging: UUID?
        let move: (UUID, UUID) -> Void

        func dropEntered(info: DropInfo) {
            guard let moved = dragging, moved != id else { return }
            move(moved, id)
        }
        func dropUpdated(info: DropInfo) -> DropProposal? { DropProposal(operation: .move) }
        func performDrop(info: DropInfo) -> Bool {
            dragging = nil
            return true
        }
        func dropExited(info: DropInfo) {}
    }
}

/// A group heading (or the Sessions one, nil) as a drop target: the dragged
/// row joins it as the drag enters, the same live idiom as `SidebarReorder`.
struct SidebarGroupDrop: DropDelegate {
    @Binding var dragging: UUID?
    let assign: (UUID) -> Void

    func dropEntered(info: DropInfo) {
        if let id = dragging { assign(id) }
    }
    func dropUpdated(info: DropInfo) -> DropProposal? { DropProposal(operation: .move) }
    func performDrop(info: DropInfo) -> Bool {
        dragging = nil
        return true
    }
}

/// A sidebar destination's chrome: nothing drawn until you hover it, and the
/// SAME gray when it is the selected one.
struct DestinationRowButton<Label: View>: View {
    let selected: Bool
    let action: () -> Void
    @ViewBuilder var label: Label

    @State private var hovering = false

    var body: some View {
        Button(action: action) { label }
            .buttonStyle(.plain)
            .frame(height: ChatMetrics.sidebarButtonHeight)
            .background(
                RoundedRectangle(cornerRadius: ChatMetrics.sidebarButtonCornerRadius)
                    .fill(SidebarRowStyle.fill(selected: selected, hovering: hovering))
            )
            .onHover { hovering = $0 }
    }
}

/// The one place the panel's row fill is decided — destinations and
/// conversations both read it, so "selected" cannot look like two things.
enum SidebarRowStyle {
    static func fill(selected: Bool, hovering: Bool) -> Color {
        if selected { return Color.primary.opacity(0.10) }
        return hovering ? Color.primary.opacity(0.05) : Color.clear
    }
}

/// The conversation list's modifier-aware selection maths. Pure, and at file
/// scope rather than inside `ChatSidebar`, so it can be driven from
/// `SidebarMultiSelectTests` without a rendered view — same reason
/// `ChatRowBuilder` and `ChatModeToggles` live out here.
///
/// The list stopped being a `List` (see `conversationsSidebar`), and with it
/// went the cmd/shift behaviour a `selection:` binding gives you for free.
/// This is that behaviour, written out.
enum SidebarMultiSelect {
    struct Outcome: Equatable {
        var selection: Set<UUID>
        /// What a subsequent shift-click ranges FROM.
        var anchor: UUID?
        /// The chat the detail column should show, or nil to leave it where it
        /// is — a cmd-click that deselects some OTHER row changes what is
        /// selected without changing where you are.
        var activate: UUID?
    }

    /// - Parameters:
    ///   - ordered: every visible row id in panel order, both sections
    ///     flattened — a shift-range crosses the Agents/Chats boundary.
    ///   - active: the chat currently on screen.
    static func click(_ id: UUID,
                      ordered: [UUID],
                      selection: Set<UUID>,
                      anchor: UUID?,
                      active: UUID?,
                      command: Bool,
                      shift: Bool) -> Outcome {
        // Shift wins when both are held, as it does in every macOS list.
        if shift, let anchor, anchor != id,
           let from = ordered.firstIndex(of: anchor),
           let to = ordered.firstIndex(of: id) {
            let span = from <= to ? from...to : to...from
            // The range REPLACES the selection and the anchor stays put, so
            // shift-clicking around re-ranges from one origin instead of
            // accumulating every range you passed through.
            return Outcome(selection: Set(ordered[span]), anchor: anchor, activate: id)
        }
        guard command else {
            return Outcome(selection: [id], anchor: id, activate: id)
        }
        guard selection.contains(id) else {
            return Outcome(selection: selection.union([id]), anchor: id, activate: id)
        }
        // Cmd-clicking the ONLY selected row is a no-op: this selection is also
        // the panel's "you are here", and emptying it would leave a transcript
        // on screen with nothing in the list pointing at it.
        guard selection.count > 1 else {
            return Outcome(selection: selection, anchor: id, activate: nil)
        }
        var next = selection
        next.remove(id)
        // Deselecting the row you were READING moves to the nearest survivor —
        // otherwise the transcript belongs to a row that is no longer lit.
        let activate = active == id ? nearest(to: id, in: ordered, within: next) : nil
        return Outcome(selection: next, anchor: id, activate: activate)
    }

    /// What the selection becomes when the composer takes the keyboard, or nil
    /// when it already says that.
    ///
    /// Typing is a statement that you are working in ONE conversation. Without
    /// this the multi-selection stayed lit behind the field, and since a
    /// multi-selection outranks focus for ⌘⌫ (`ChatDeleteShortcut.route`) the
    /// chord kept raising a delete dialog mid-message — two rules each reading
    /// a true fact and disagreeing about which one meant "the user is deleting
    /// chats". The chat you are typing IN is the survivor: its transcript is
    /// the one on screen above the field.
    ///
    /// Nil rather than an equal set, so a focus event that changes nothing does
    /// not publish.
    static func focusingComposer(in sessionId: UUID, selection: Set<UUID>) -> Set<UUID>? {
        selection == [sessionId] ? nil : [sessionId]
    }

    private static func nearest(to id: UUID, in ordered: [UUID], within set: Set<UUID>) -> UUID? {
        guard let origin = ordered.firstIndex(of: id) else { return set.first }
        return ordered.enumerated()
            .filter { set.contains($0.element) }
            .min { abs($0.offset - origin) < abs($1.offset - origin) }?
            .element
    }
}

/// Which deletions stop and ask first. Pure, and beside `SidebarMultiSelect`
/// for the same reason — the rule is worth pinning, and there is nothing to
/// see on screen until you have already lost the conversations.
enum SidebarDeleteConfirm {
    /// ⌘⌫ ALWAYS asks: the key names no row, so its target is implicit — every
    /// selected row, or, with nothing selected, whichever chat you happen to be
    /// reading. And any BULK delete asks whichever control started it, because
    /// N conversations go on one action and nothing undoes it. A single
    /// deliberate delete on a named row (the row's ✕, its context menu) still
    /// goes straight through, as it always has.
    static func required(count: Int, keyboard: Bool) -> Bool {
        count > 0 && (keyboard || count > 1)
    }

    /// What ⌘⌫ acts on: the sidebar's selection, or — with nothing selected —
    /// the chat being read. Nil when there is nothing to delete, which is also
    /// what disables the menu item, since a command that does nothing when you
    /// pick it is the dead-control class.
    static func target(selection: Set<UUID>, activeChatId: UUID?) -> Set<UUID>? {
        let ids = selection.isEmpty ? (activeChatId.map { Set([$0]) } ?? []) : selection
        return ids.isEmpty ? nil : ids
    }

    /// The count is the thing to check before agreeing, so it is in the title.
    /// The dialog renders this verbatim, so the format runs here.
    static func title(count: Int) -> String {
        count == 1 ? L10n.text("Delete this chat?")
                   : L10n.format("Delete %lld chats?", Int64(count))
    }
}

/// Where ⌘⌫ goes.
///
/// A menu item's key equivalent is offered the keystroke by
/// `performKeyEquivalent` BEFORE the first responder ever sees it, so a Delete
/// Chat command in the menu bar takes ⌘⌫ away from every text field in the app
/// — including the composer, where it has meant "delete to the start of the
/// line" since long before this app existed. Typing it mid-message raised a
/// delete-chat dialog, and `.disabled(chatDeletionTarget == nil)` cannot help:
/// a chat is open in exactly the state where you are typing into one.
///
/// So the command ROUTES rather than claims. The keyboard's own owner wins
/// while it has focus, and the menu item keeps its slot — which is the half
/// that made the shortcut discoverable in the first place.
enum ChatDeleteShortcut {
    enum Route: Equatable {
        /// Hand it back to the text being edited (see `deleteToBeginningOfLine`
        /// — the menu has already swallowed the event, so returning early
        /// would make ⌘⌫ do nothing at all in the composer).
        case deleteToLineStart
        case deleteChats
    }

    /// - Parameter selectedChats: how many rows the sidebar has picked. Several
    ///   is unambiguous — you were working in the list — and it OUTRANKS focus,
    ///   because focus alone is not a signal this window can be trusted to get
    ///   right: nothing in it takes the keyboard off the composer except
    ///   `KeyboardFocus.resignTextEditor`, and one stuck reading would
    ///   otherwise make ⌘⌫ a line delete forever with a dozen chats selected
    ///   behind it. Belt and braces on a key that deletes conversations.
    static func route(editingText: Bool, selectedChats: Int) -> Route {
        if selectedChats > 1 { return .deleteChats }
        return editingText ? .deleteToLineStart : .deleteChats
    }
}

/// Who holds the keyboard.
///
/// The chat window has no real focus model: its conversation rows are
/// `.buttonStyle(.plain)` Buttons, which take no first responder under macOS's
/// default keyboard navigation — the same fact that made `.onDeleteCommand` on
/// that column never fire. So clicking a chat moved the selection while the
/// COMPOSER kept the keyboard, and every keystroke-owning decision downstream
/// read "the user is typing" forever (live 2026-08-12: after one click in the
/// composer, ⌘⌫ never deleted a chat again).
enum KeyboardFocus {

    /// Whether the responder holding the keyboard is text being typed into.
    ///
    /// `NSTextView` covers both cases and is the only type that needs naming: a
    /// focused `NSTextField` never becomes first responder itself — the
    /// window's FIELD EDITOR does, and that is an `NSTextView`.
    static func isTextEditor(_ responder: NSResponder?) -> Bool {
        responder is NSTextView
    }

    /// Move the keyboard out of a text field, because nothing else in this
    /// window will. Only when a text editor actually has it — an unconditional
    /// `makeFirstResponder(nil)` would yank focus off whatever else legitimately
    /// holds it.
    static func resignTextEditor(in window: NSWindow?) {
        guard let window, isTextEditor(window.firstResponder) else { return }
        window.makeFirstResponder(nil)
    }
}

// MARK: - Sidebar

/// Every measured row, so the quick-switch can number only the ones in the
/// clear. Published per row and merged on the way up.
struct SidebarRowSpansKey: PreferenceKey {
    static let defaultValue: [UUID: SidebarRowSpan] = [:]
    static func reduce(value: inout [UUID: SidebarRowSpan],
                       nextValue: () -> [UUID: SidebarRowSpan]) {
        value.merge(nextValue()) { _, new in new }
    }
}

/// The bottom edge of the destination block, measured in the column's own
/// space — rows above this line have scrolled out of sight.
struct SidebarClearBandTopKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// The bottom edge of the panel — rows below this line are off the fold.
struct SidebarClearBandBottomKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

struct ChatSidebar: View {
    @AppStorage(InterfacePrefKey.sidebarShow3D) private var sidebarShow3D = false

    private enum GroupSheet: Identifiable {
        case create(Set<UUID>)
        case rename(UUID, String)

        var id: String {
            switch self {
            case .create: return "create"
            case .rename(let id, _): return id.uuidString
            }
        }
    }

    /// The one coordinate space the three band measurements share.
    ///
    /// Load-bearing that it is the COLUMN's own space and not `.global`: a
    /// global frame is not re-published when a view merely MOVES, and entering
    /// fullscreen translates the whole column without resizing the pinned
    /// destination block — so the block went on reporting the maxY it had in
    /// the smaller window while the rows slid out from under it, and rows in
    /// plain sight lost their badges. Measured here, the top edge is the
    /// block's own height and the bottom edge is the column's, both of which
    /// change only when there is genuinely a new layout to report.
    static let bandSpace = "chatSidebarBand"

    @EnvironmentObject var appState: AppState
    /// Observed directly — AppState forwards objectWillChange only for the
    /// server and the agent store, so a badge reading `appState.downloads`
    /// never repainted while a transfer started, progressed or finished.
    @EnvironmentObject var downloads: DownloadManager
    /// Sandbox terminals share the Chats section with the conversations.
    @EnvironmentObject var terminals: TerminalSessionStore
    @Environment(\.openWindow) private var openWindow
    @State private var hoveredSessionId: UUID?
    /// Mirror of `ChatTurnEngine.activity`, received explicitly for the same
    /// reason `downloads` is: AppState does not forward the engine's changes.
    @State private var activity = SidebarActivity()
    /// The row being dragged to a new slot, nil outside a drag.
    @State private var draggingRowId: UUID?
    /// The rename dialog's text.
    @State private var renameDraft = ""
    /// The group name sheet, nil when closed.
    @State private var groupSheet: GroupSheet?
    /// Where a shift-click ranges FROM. Moved by every plain / cmd click, left
    /// alone by shift itself so dragging a range up and down keeps re-ranging
    /// from the same origin instead of walking away from it.
    @State private var selectionAnchor: UUID?
    private let cliDetector = CLILauncher.shared
    /// Holding ⌘ numbers the conversation rows. A modifier held down is STATE,
    /// which SwiftUI does not report outside a hovered view — see the monitor.
    @StateObject private var modifiers = ModifierKeyMonitor()
    /// Where the destination block ENDS, and where the panel ends, in the
    /// column's own space — the band a conversation row has to sit inside to
    /// be readable. Measured rather than derived from the block's height:
    /// the block's contents vary (the Create list, the download badge), so the
    /// one number that cannot go stale is the one the block reports itself.
    @State private var clearBandTop: CGFloat = 0
    @State private var clearBandBottom: CGFloat = 0
    /// Each conversation row's vertical extent, reported only while ⌘ is down.
    @State private var rowSpans: [UUID: SidebarRowSpan] = [:]

    /// The rows a number may land on: those fully clear of the destination block
    /// and inside the panel. `nil` means "not measured" — before the first
    /// layout after ⌘ goes down — and numbers everything, which is the old
    /// behaviour rather than a sidebar of blank rows for one frame.
    private var numberedRows: Set<UUID>? {
        guard modifiers.commandHeld else { return nil }
        return ChatQuickSwitch.numbering(rowSpans: rowSpans,
                                         clearBandTop: clearBandTop,
                                         clearBandBottom: clearBandBottom)
    }

    var body: some View {
        VStack(spacing: 0) {
            conversationsSidebar
            UsageStrip(usage: appState.server.usage,
                       sandboxOn: AgentSandbox.resolveEnabled(requested: appState.serverOptions.sandbox.enabled)) {
                appState.showUsageDashboard()
            }
        }
    }

    /// ⌘1…⌘9 jumps to the row wearing that number; ⌃⌘1…⌃⌘9 ranges to it from
    /// where you are, selecting everything in between.
    ///
    /// Zero-size hidden buttons, the same idiom as ⌘R regenerate: they need
    /// THIS view's session list, and a key equivalent works wherever focus is,
    /// including while the composer's text view has it.
    ///
    /// **Ranging is ⌃⌘, not the ⇧⌘ every macOS list uses, because macOS took
    /// those digits first**: ⇧⌘3/4/5 are screen capture and ⇧⌘6 grabs the
    /// Touch Bar, all system-level, so they never reach an app — four of the
    /// nine ranged silently and the other five worked, which is worse than a
    /// shortcut that is simply somewhere else. Control is the replacement
    /// rather than Option because it is the one modifier that does not rewrite
    /// the character its key produces (⌥4 is ¢), so key-equivalent matching
    /// stays boring. ⌃ alone would collide with Mission Control's
    /// switch-to-desktop-N; with ⌘ it does not.
    private var quickSwitchShortcuts: some View {
        ForEach(1...ChatQuickSwitch.maxSlots, id: \.self) { slot in
            let key = KeyEquivalent(Character("\(slot)"))
            Group {
                Button { quickSwitch(to: slot, extend: false) } label: { EmptyView() }
                    .keyboardShortcut(key, modifiers: .command)
                Button { quickSwitch(to: slot, extend: true) } label: { EmptyView() }
                    .keyboardShortcut(key, modifiers: [.command, .control])
            }
            .frame(width: 0, height: 0)
            .opacity(0)
        }
    }

    /// Go to a numbered chat, or range to it. Not `selectRow`: that one reads
    /// the CURRENT event's modifier flags, and the event behind these always
    /// has ⌘ down — every jump would toggle the row into a multi-selection
    /// instead of going to it. The flags are stated explicitly instead, and the
    /// decision itself is `ChatQuickSwitch.outcome`.
    private func quickSwitch(to slot: Int, extend: Bool) {
        let rows = panelRows
        switch ChatQuickSwitch.target(
            slot: slot,
            visible: rows.visible,
            chats: rows.chats,
            numbering: numberedRows,
            selection: appState.sidebarSelection,
            anchor: selectionAnchor,
            active: appState.activeChatId,
            extend: extend) {
        case .chat(let outcome)?: apply(outcome)
        case .terminal(let id)?: showTerminal(id)
        case nil: break
        }
    }

    /// The panel top to bottom: ungrouped Agents rows, the user's groups, then
    /// ungrouped Sessions rows (chats and terminals interleaved), all in the
    /// ONE dragged order. `visible` is what the ⌘ numbers read (collapsed
    /// groups hide theirs); `all` is what a drop reorders, so a drag never
    /// forgets a collapsed row's slot; `chats` is the conversation subset a
    /// shift-range runs over — the split is a heading, not a wall.
    private var panelRows: (agents: [SidebarChatRows.Row],
                            groups: [(group: SidebarGroups.Group, rows: [SidebarChatRows.Row])],
                            sessions: [SidebarChatRows.Row],
                            visible: [UUID], all: [UUID], chats: [UUID]) {
        let agentIds = Set(SidebarSessionGroups.split(appState.visibleChatSessions).agents.map(\.id))
        let parts = appState.sidebarGroups.partition(appState.sidebarRows)
        let agents = parts.ungrouped.filter { agentIds.contains($0.id) }
        let sessions = parts.ungrouped.filter { !agentIds.contains($0.id) }
        let shown = agents + parts.groups.flatMap { $0.group.collapsed ? [] : $0.rows } + sessions
        let all = agents + parts.groups.flatMap(\.rows) + sessions
        let chats = shown.compactMap { row -> UUID? in
            if case .chat(let s) = row { return s.id }
            return nil
        }
        return (agents, parts.groups, sessions, shown.map(\.id), all.map(\.id), chats)
    }

    /// Write a selection outcome back. Selection BEFORE `activeChatId`, for the
    /// same reason `selectRow` does it in that order.
    private func apply(_ outcome: SidebarMultiSelect.Outcome) {
        appState.showConversation()
        selectionAnchor = outcome.anchor
        if appState.sidebarSelection != outcome.selection {
            appState.sidebarSelection = outcome.selection
        }
        if let target = outcome.activate, appState.activeChatId != target {
            appState.activeChatId = target
        }
    }

    private var sessionList: some View {
        // No `selection:` binding: a List draws its own selection tint UNDER
        // `listRowBackground`, which is the double highlight — two grays, the
        // inner one a different value from the destinations above, and an accent
        // agent label sitting on whichever won. Selection is ours now, drawn by
        // the one `SidebarRowStyle` both halves of this panel read — and the
        // cmd/shift behaviour the binding used to supply is `SidebarMultiSelect`.
        // A ScrollView, not a List. These rows draw everything themselves —
        // background, hover, selection, separators — so the only thing
        // `.listStyle(.sidebar)` still contributed was its own horizontal
        // margin around the content, which held every row ~18pt in from the
        // panel edge while the destinations above sat at the 8pt gutter. That
        // margin is NOT what `listRowInsets` controls (zeroing those changed
        // nothing), and there is no API to remove it. A plain stack takes the
        // same `.padding(.horizontal, sidebarGutter)` the destination column
        // takes, so the two halves line up because they are laid out the same
        // way — not because two numbers were talked into agreeing.
        ScrollView {
            // Two sections, one row builder. Agent threads sit above the plain
            // chats — the section is HIDDEN when there are none, because an
            // empty heading is a promise of content that isn't there.
            // Conversations and sandbox terminals, one list (`panelRows`).
            // Terminals take no part in multi-select; they do wear ⌘ numbers.
            let rows = panelRows
            LazyVStack(alignment: .leading, spacing: 2) {
                if !rows.agents.isEmpty {
                    sectionHeader("Agents")
                    ForEach(rows.agents) { panelRow($0, ordered: rows.chats, all: rows.all) }
                }
                ForEach(rows.groups, id: \.group.id) { entry in
                    groupHeader(entry.group)
                    if !entry.group.collapsed {
                        ForEach(entry.rows) { panelRow($0, ordered: rows.chats, all: rows.all) }
                    }
                }
                sectionHeader("Sessions") { newSessionMenu() }
                    .onDrop(of: [.text], delegate: groupDrop(nil))
                ForEach(rows.sessions) { panelRow($0, ordered: rows.chats, all: rows.all) }
            }
            .padding(.horizontal, ChatMetrics.sidebarGutter)
            .padding(.bottom, 8)
        }
        .onReceive(appState.chatEngine.$activity) { activity = $0; clearSeenActivity(in: $0) }
        .onChange(of: appState.sidebarSelection) { _, _ in clearSeenActivity(in: activity) }
        .onChange(of: appState.chatWorkspace) { _, _ in clearSeenActivity(in: activity) }
        .onAppear {
            // The rows READ the selection to decide their highlight, so it has
            // to be primed: `activeChatId` is usually set long before this panel
            // first appears, and an .onChange can't fire for a value that was
            // already there.
            if appState.sidebarSelection.isEmpty, let id = appState.activeChatId {
                appState.sidebarSelection = [id]
                selectionAnchor = id
            }
        }
        // Deletions from anywhere else (the tray, a task run, another window)
        // must not leave ids in the selection that no longer name a chat — a
        // stale one would be counted by the context menu's "Delete N Chats" and
        // handed straight back to `deleteSessions` by ⌫.
        .onChange(of: appState.visibleChatSessions.count) { _, _ in
            let live = Set(appState.visibleChatSessions.map(\.id))
            if !appState.sidebarSelection.isSubset(of: live) {
                appState.sidebarSelection.formIntersection(live)
            }
            if let anchor = selectionAnchor, !live.contains(anchor) { selectionAnchor = nil }
        }
        .onChange(of: appState.sidebarSelection) { _, newSelection in
            // When the sidebar's selection becomes a single id, make that the
            // active chat so the detail column follows the user's intent.
            if newSelection.count == 1, let id = newSelection.first {
                if appState.activeChatId != id { appState.activeChatId = id }
            }
        }
        .onChange(of: appState.activeChatId) { _, newActive in
            // Keep the sidebar selection in sync when other parts of the app
            // change the active chat (open-from-tray, quick launcher, etc.).
            // Only COLLAPSE it when the new active chat isn't already IN it:
            // this ran unconditionally, so a cmd-click that added a second row
            // was overwritten by `[id]` on its way out and the panel could never
            // hold more than one — the multi-select bug. A chat the selection
            // already contains is a move WITHIN the selection, and leaves it be.
            guard let id = newActive else {
                appState.sidebarSelection.removeAll()
                selectionAnchor = nil
                return
            }
            if !appState.sidebarSelection.contains(id) {
                appState.sidebarSelection = [id]
                selectionAnchor = id
            }
        }
        // NO `.onDeleteCommand`: it only fires while its view is in the
        // responder chain, which is why it is List API — a `List(selection:)`
        // becomes first responder when you click a row. This column stopped
        // being a List (see above) and its rows are `.buttonStyle(.plain)`
        // Buttons, which take no focus under macOS's default keyboard
        // navigation, so the modifier sat here reading like a working ⌫ and
        // never once ran. The keyboard route is the File menu's Delete Chat
        // (⌘⌫, Finder's own shortcut), which is a menu command and therefore
        // needs no focus at all — and being IN a menu, it is also visible.
        //
        // The dialog it raises is the one every delete control shares, so its
        // state lives on AppState where the menu command can reach it.
        .confirmationDialog(
            SidebarDeleteConfirm.title(count: appState.pendingChatDeletion?.count ?? 1),
            isPresented: Binding(get: { appState.pendingChatDeletion != nil },
                                 set: { if !$0 { appState.pendingChatDeletion = nil } }),
            presenting: appState.pendingChatDeletion
        ) { ids in
            Button(role: .destructive) {
                deleteChats(ids)
                appState.pendingChatDeletion = nil
            } label: { Text("Delete")
                .font(.app(.body)) }
            // Return deletes. The dialog is the second time you have said so
            // (a menu command or a row's Delete raised it), and reaching for
            // the trackpad to confirm a decision already made is the whole
            // reason this asked to be a keyboard app. Escape still cancels —
            // AppKit gives the `.cancel` role that for free.
            .keyboardShortcut(.defaultAction)
            Button(role: .cancel) { appState.pendingChatDeletion = nil } label: { Text("Cancel")
                .font(.app(.body)) }
        } message: { _ in
            Text(L10n.text("This can't be undone.")).font(.app(.body))
        }
        // ⌘1…⌘9. In the sidebar rather than the window's `.commands` because
        // they address THIS view's conversation list; hidden in a background so
        // they cost no layout.
        .background(quickSwitchShortcuts)
        .background(renameDialog)
        .sheet(item: $groupSheet) { sheet in
            switch sheet {
            case .create(let ids):
                SidebarGroupSheet(title: "New Group", action: "Create", name: "") {
                    appState.createSidebarGroup(named: $0, with: ids)
                }
            case .rename(let id, let name):
                SidebarGroupSheet(title: "Rename Group", action: "Rename", name: name) {
                    appState.sidebarGroups.rename(id, to: $0)
                }
            }
        }
        // The platform's own soft scroll edge at both ends. Not a hand-drawn
        // band — a custom strip pulled into this area once looked native and
        // swallowed every click in it.
        .scrollEdgeEffectStyle(.soft, for: [.top, .bottom])
        // No blanket `.onChange(of: activeChatId) { showConversation() }`:
        // every deliberate route into a conversation (the row button above,
        // New Chat, the quick launcher) calls showConversation() itself, and
        // the id ALSO moves on deleteSession's fallback — which yanked the
        // user out of the Models/Create/Settings pane they were browsing when
        // they deleted the active chat from the sidebar.
    }

    private var destinations: some View {
        // No Agents entry here: "Manage Agents…" lives in the composer's agent
        // chip, next to the control it configures, and a second route to the
        // same window only competed with the conversation list. Models is a
        // different animal — it is not a window any more but a MODE of this
        // one, so this row is the mode switch, not a duplicate route.
        // Destinations above the conversation list, in one column: what the
        // window can BE, then what you've said. Selecting any of them changes
        // only the content area — the sidebar never rearranges itself, so the
        // list of places stays where the eye learned it.
        VStack(spacing: 2) {
            // Starting something new (a chat, a coding CLI) is the +
            // beside the Sessions heading — one place, next to the list
            // it adds to — rather than two destination rows up here.
            destinationRow("Models", icon: "square.stack.3d.up",
                           selected: appState.chatWorkspace.isModels,
                           badge: activeDownloadCount) {
                appState.chatWorkspace.isModels ? appState.showConversation() : appState.showModels()
            }
            destinationRow("Settings", icon: "gearshape",
                           selected: appState.chatWorkspace.isSettings) {
                appState.chatWorkspace.isSettings ? appState.showConversation() : appState.showSettings()
            }

            // The Create pages, from the SAME catalogue the discovery chips
            // and the Tools menu iterate (`sidebarCreateItems` — a filter on
            // `mediaItems`, so the three surfaces cannot drift). Each row is
            // the mode switch for its generator page, exactly like Models.
            sectionHeader("Create")
            ForEach(ChatEmptyState.sidebarCreateItems(include3D: sidebarShow3D)) { item in
                if case .create(let experiment) = item.action {
                    destinationRow(item.title, icon: item.systemImage,
                                   selected: appState.chatWorkspace.experiment == experiment) {
                        if appState.chatWorkspace.experiment == experiment {
                            appState.showConversation()
                        } else {
                            appState.showCreate(experiment)
                        }
                    }
                }
            }

            // The agent/automation cluster, below Create. A GAP on its
            // first row instead of a heading: nothing here is a Create
            // item, and proximity is what would say otherwise.
            agentsRow
                .padding(.top, 10)
            destinationRow("Tasks", icon: "clock.badge.checkmark",
                           selected: appState.chatWorkspace.isTasks) {
                appState.chatWorkspace.isTasks ? appState.showConversation() : appState.showTasks()
            }
            // No "Chats" heading here: the list carries its own section
            // headers ("Agents", "Sessions"), and one of them appears only
            // when it has rows. A heading pinned in this inset could not
            // do that — it would sit above an empty list announcing a
            // section that isn't there.
        }
        // One gutter for the whole panel — the conversation rows below
        // apply the same constant, so the two halves are the same width by
        // construction rather than by two numbers that happen to agree.
        .padding(.horizontal, ChatMetrics.sidebarGutter)
        .padding(.top, 10)
        .padding(.bottom, 8)
        // Where the visible list begins: rows above this line have scrolled
        // out of sight. No constant to keep in step with the block's contents.
        .background {
            GeometryReader { proxy in
                Color.clear.preference(
                    key: SidebarClearBandTopKey.self,
                    value: proxy.frame(in: .named(ChatSidebar.bandSpace)).maxY)
            }
        }
    }

    /// The destinations ABOVE the session list, never a `safeAreaInset` over it:
    /// the platform frosts only what scrolls under the toolbar's bar, so rows
    /// scrolled under the inset drew straight over Agents and Tasks.
    private var conversationsSidebar: some View {
        VStack(spacing: 0) {
            destinations
            sessionList
        }
        // The panel's own bottom edge closes the band — in this space that is
        // the column's HEIGHT, which is the whole "how much window is there?"
        // question the badge count answers. Applied to the stack holding both
        // so it measures the whole column, and so the three readers below are
        // ancestors of the block that publishes the top edge — a preference
        // only travels up.
        //
        // There was a second publisher for the TOP edge here, `frame.minY +
        // safeAreaInsets.top`, described as the same line derived a second way.
        // It never was: measured, it reported 104 against a frost line at 370,
        // because this reader sits below the toolbar (so it has already lost
        // that inset) and the block's height is not part of what it reads back.
        // It was harmless only because the key reduces by `max` and the real
        // measurement was always larger — a fallback that could only ever be
        // wrong is worse than none.
        .background {
            GeometryReader { proxy in
                Color.clear.preference(
                    key: SidebarClearBandBottomKey.self,
                    value: proxy.frame(in: .named(ChatSidebar.bandSpace)).maxY)
            }
        }
        // Declared here, OUTSIDE both readers, so the block, the column and
        // every row resolve against the same origin.
        .coordinateSpace(.named(ChatSidebar.bandSpace))
        .onPreferenceChange(SidebarClearBandTopKey.self) { value in
            applyMeasurement(value, to: $clearBandTop)
        }
        .onPreferenceChange(SidebarClearBandBottomKey.self) { value in
            applyMeasurement(value, to: $clearBandBottom)
        }
        .onPreferenceChange(SidebarRowSpansKey.self) { value in
            guard rowSpans != value else { return }
            // Async for the same reason the transcript's scroll correction is
            // (issue #136): a geometry-driven write that lands inside the
            // layout flush re-enters layout, and under a scroll it does so
            // every frame. One turn later it coalesces instead.
            DispatchQueue.main.async { rowSpans = value }
        }
    }

    /// Store a measured edge, ignoring sub-pixel noise. The equality gate is
    /// load-bearing, not an optimisation: a write per layout would re-enter
    /// layout and never settle.
    private func applyMeasurement(_ value: CGFloat, to binding: Binding<CGFloat>) {
        guard abs(binding.wrappedValue - value) > 0.5 else { return }
        DispatchQueue.main.async { binding.wrappedValue = value }
    }

    // MARK: Selection

    /// Whether a conversation row can be lit at ALL in the current workspace
    /// mode. Asked of the active chat against itself, so the answer is the mode
    /// question alone — the per-row half is now selection membership.
    private var conversationsAreLit: Bool {
        guard let active = appState.activeChatId else { return false }
        return SidebarSelection.isConversationSelected(
            sessionId: active, activeChatId: active, workspace: appState.chatWorkspace)
    }

    /// A finished mark on a selected, lit row has been seen. Deferred one
    /// turn: this runs from the engine's own publisher.
    private func clearSeenActivity(in activity: SidebarActivity) {
        guard conversationsAreLit else { return }
        let seen = activity.unseen.intersection(appState.sidebarSelection)
        guard !seen.isEmpty else { return }
        Task { @MainActor in
            for id in seen { appState.chatEngine.markActivitySeen(id) }
        }
    }

    /// The row's turn mark: green pulsing disc generating, blue spinning
    /// dashed disc running tools; once a turn ended in a chat that was not
    /// open, a grey check, or an orange mark when it ended on an error card.
    /// Three separate views, not one image swapping symbols: a symbol effect
    /// deactivated on a shared view finishes its cycle, so the grey check
    /// would still make one turn.
    @ViewBuilder
    private func activityDot(for dot: SidebarActivity.Dot) -> some View {
        switch dot {
        case .generating:
            Image(systemName: "inset.filled.circle")
                .font(.app(.subheadline))
                .foregroundStyle(.green)
                .symbolEffect(.pulse.byLayer, options: .repeat(.continuous))
                .help("Generating")
        case .tool:
            Image(systemName: "inset.filled.circle.dashed")
                .font(.app(.subheadline))
                .foregroundStyle(.blue)
                .symbolEffect(.rotate.clockwise.byLayer, options: .repeat(.continuous))
                .help("Running a tool")
        case .finished:
            Image(systemName: "checkmark.circle.fill")
                .font(.app(.subheadline))
                .foregroundStyle(Color(nsColor: .tertiaryLabelColor))
                .help("Finished")
        case .attention:
            Image(systemName: "exclamationmark.circle.fill")
                .font(.app(.subheadline))
                .foregroundStyle(.orange)
                .help("Stopped with an error")
        }
    }

    /// One click on a conversation row. The modifier maths is pure and lives in
    /// `SidebarMultiSelect`; this is only the wiring — read the flags off the
    /// event AppKit is currently dispatching (a SwiftUI Button action has no
    /// other way to see them), then apply the outcome.
    ///
    /// Selection is written BEFORE `activeChatId` on purpose: the sync above
    /// collapses the selection for an active chat it doesn't already contain,
    /// so the other order would undo a cmd-click on its way out.
    private func selectRow(_ id: UUID, ordered: [UUID]) {
        // Clicking a row means you are working in the LIST, so the keyboard
        // comes with you. Nothing else moves it: these rows take no first
        // responder, so the composer keeps the keyboard while you click around
        // the sidebar — which is what made ⌘⌫ a line delete forever after one
        // click in the field. Deliberately NOT done by `quickSwitch`: ⌘\<digit\>
        // is for jumping to a chat and typing in it, so the composer stays
        // armed there (a multi-selection is what tells ⌘⌫ otherwise).
        KeyboardFocus.resignTextEditor(in: NSApp.keyWindow)
        let flags = (NSApp.currentEvent?.modifierFlags ?? NSEvent.modifierFlags)
            .intersection(.deviceIndependentFlagsMask)
        let outcome = SidebarMultiSelect.click(
            id, ordered: ordered,
            selection: appState.sidebarSelection,
            anchor: selectionAnchor,
            active: appState.activeChatId,
            command: flags.contains(.command),
            shift: flags.contains(.shift))
        apply(outcome)
    }

    /// Every control that deletes conversations comes through here, so which
    /// ones ask first is `SidebarDeleteConfirm`'s decision and not a per-button
    /// habit. `keyboard` is what separates ⌘⌫ — which names no row — from a
    /// click on one.
    private func requestDeleteChats(_ ids: Set<UUID>, keyboard: Bool) {
        guard !ids.isEmpty else { return }
        if SidebarDeleteConfirm.required(count: ids.count, keyboard: keyboard) {
            appState.pendingChatDeletion = ids
        } else {
            deleteChats(ids)
        }
    }

    /// Delete a set of conversations and leave the panel's own state consistent
    /// — the ids go out of the selection and the anchor FIRST, so nothing that
    /// reads them (the ⌫ handler, the context menu's count) can name a chat that
    /// is already gone.
    private func deleteChats(_ ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        appState.sidebarSelection.subtract(ids)
        if let anchor = selectionAnchor, ids.contains(anchor) { selectionAnchor = nil }
        appState.deleteSessions(ids)
    }

    @ViewBuilder
    private func panelRow(_ row: SidebarChatRows.Row, ordered: [UUID], all: [UUID]) -> some View {
        switch row {
        case .chat(let session):
            sessionRow(session, ordered: ordered)
                .modifier(reorderable(session.id, visible: all))
        case .terminal(let t):
            terminalRow(t)
                .modifier(reorderable(t.id, visible: all))
        }
    }

    /// A user group's heading: the label folds it, the + adds a chat or
    /// terminal straight into it, a row dropped on it joins it, right-click
    /// renames or deletes it (its rows go back to their sections).
    private func groupHeader(_ group: SidebarGroups.Group) -> some View {
        HStack(spacing: 4) {
            Button {
                withAnimation { appState.sidebarGroups.toggleCollapsed(group.id) }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: group.collapsed ? "chevron.right" : "chevron.down")
                        .frame(width: 10)
                    Image(systemName: "folder")
                    Text(verbatim: group.name)
                        .lineLimit(1)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(.app(.caption).weight(.semibold))
                .foregroundStyle(.secondary)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            newSessionMenu(group: group.id)
        }
        .padding(.horizontal, ChatMetrics.sidebarRowInset)
        .padding(.top, 10)
        .padding(.bottom, 2)
        .onDrop(of: [.text], delegate: groupDrop(group.id))
        .contextMenu {
            Button { groupSheet = .rename(group.id, group.name) } label: { Text("Rename Group…")
                .font(.app(.body)) }
            Button(role: .destructive) { appState.deleteSidebarGroup(group.id) } label: { Text("Delete Group")
                .font(.app(.body)) }
        }
    }

    private func groupDrop(_ group: UUID?) -> SidebarGroupDrop {
        SidebarGroupDrop(dragging: $draggingRowId) { appState.moveToSidebarGroup([$0], group: group) }
    }

    /// "Move to Group" for a row, or for the multi-selection it sits in.
    @ViewBuilder
    private func groupMenu(for ids: Set<UUID>, current: UUID?) -> some View {
        Menu("Move to Group") {
            ForEach(appState.sidebarGroups.ordered) { group in
                Button { appState.moveToSidebarGroup(ids, group: group.id) } label: { Text(group.name)
                    .font(.app(.body)) }
                    .disabled(ids.count == 1 && group.id == current)
            }
            if !appState.sidebarGroups.groups.isEmpty { Divider() }
            Button { groupSheet = .create(ids) } label: { Text("New Group…")
                .font(.app(.body)) }
        }
        if current != nil {
            Button { appState.moveToSidebarGroup(ids, group: nil) } label: { Text("Remove from Group")
                .font(.app(.body)) }
        }
        Divider()
    }

    /// A section heading, sitting on the same left edge as the rows under it.
    private func sectionHeader(_ title: String) -> some View {
        sectionHeader(title) { EmptyView() }
    }

    /// A heading with an optional trailing control (the Sessions +).
    private func sectionHeader<T: View>(_ title: String,
                                        @ViewBuilder trailing: () -> T) -> some View {
        HStack(spacing: 4) {
        Text(L10n.text(title))
                .font(.app(.caption).weight(.semibold))
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
            trailing()
        }
        // The stack owns the gutter; the heading owes only the row's inner
        // inset, so it sits on the same left line as the labels under it.
        .padding(.horizontal, ChatMetrics.sidebarRowInset)
        .padding(.top, 10)
        .padding(.bottom, 2)
    }

    /// The + beside Sessions and each group: a new chat first, then the coding
    /// CLIs (the tray's own list, shared, so the two cannot drift; DMG-only —
    /// the App Store build can't detect or launch other apps' CLIs). A group's
    /// + files the new row under it.
    private func newSessionMenu(group: UUID? = nil) -> some View {
        Menu {
            Button {
                appState.showConversation()
                appState.newChatSession(group: group)
            } label: {
                Label("New Chat", systemImage: "square.and.pencil").font(.app(.body))
            }
            if BuildFeatures.current.cliLauncher {
                Divider()
                CLILauncherMenuItems(
                    detector: cliDetector,
                    serverRunning: appState.server.status == .running,
                    openSandboxAgent: { appState.startTerminal(agentId: $0, group: group) },
                    openHostCLI: { appState.startTerminal(hostCLI: $0, group: group) })
            }
        } label: {
            Image(systemName: "plus")
                .font(.app(.headline, weight: .semibold))
                .foregroundStyle(.secondary)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("New chat, or a coding agent in a terminal")
    }

    /// One conversation row, shared by both sections. `ordered` is the panel's
    /// flattened visual order, which shift-click ranges over.
    @ViewBuilder
    private func sessionRow(_ session: ChatSession, ordered: [UUID]) -> some View {
        // Lit rows are the SELECTION, not just the active chat — otherwise a
        // cmd-clicked second row is selected (⌫ deletes it) while looking
        // exactly like an unselected one. A conversation is still only lit while
        // the window is showing conversations: otherwise opening Tasks left the
        // last chat lit alongside the Tasks destination, two "you are here"
        // marks for one window.
        let isSelected = conversationsAreLit && appState.sidebarSelection.contains(session.id)
        // The button IS the row: it carries the padding, the height floor and
        // the contentShape, so every pixel of the fill is clickable. As a
        // sibling sized by an outer frame, the label was CENTRED in the row's
        // height and only its own text band answered a click — the dead strip
        // along the top and bottom of the highlight.
        Button {
            selectRow(session.id, ordered: ordered)
        } label: {
            // An agent thread is named for its AGENT, with the agent's own
            // symbol beside it — the Agents section is a list of who you talk
            // to, so that answer belongs on the first line rather than in a
            // caption under a title derived from whatever you typed first.
            let agent = appState.agents.agent(id: session.agentId)
            let displayTitle = ChatSessionTitle.display(title: session.title, agentName: agent?.name)
            SidebarSessionLabel(
                title: displayTitle == "New Chat" ? L10n.text(displayTitle) : displayTitle,
                subject: ChatSessionTitle.subject(title: session.title, agentName: agent?.name).map { subject in L10n.text(subject) },
                agentSymbol: agent?.symbol,
                isExternalBridge: session.isExternalBridge,
                isSelected: isSelected
            ) {
                if let dot = activity.dot(for: session.id, isSelected: isSelected) {
                    activityDot(for: dot)
                }
            }
            // Room kept for the delete button at ALL times, not only while
            // hovering: reserving it on hover reflows the title under the
            // pointer, right as you are aiming at it.
            .padding(.leading, ChatMetrics.sidebarRowInset)
            .padding(.trailing, ChatMetrics.sidebarRowInset + 18)
            .padding(.vertical, 5)
            // A row is as tall as what is IN it: one line matches a
            // destination row exactly, and only the rows carrying an agent
            // subtitle grow. The floor lives on the LABEL so the button — the
            // thing that answers clicks — is the full height of the fill.
            // `minHeight` is a floor, never a fixed height.
            .frame(maxWidth: .infinity, minHeight: ChatMetrics.sidebarButtonHeight,
                   alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        // Where this row sits, so the numbering can skip whatever has scrolled
        // above the list. Attached ONLY while ⌘ is down: a probe on every row is
        // a preference write per row per scroll frame, and outside this
        // transient mode nothing reads the answer.
        .background(rowSpanProbe(session.id))
        // One meaning for gray in this panel, and one SHAPE: the fill rides the
        // row's own content inside the stack's gutter, exactly as a
        // destination's `.background` does. (It was a `listRowBackground` once,
        // which fills the whole row rect and ignores the insets beside it — a
        // selected chat ran edge to edge under a column of inset destinations.)
        .background(
            RoundedRectangle(cornerRadius: ChatMetrics.sidebarButtonCornerRadius)
                .fill(SidebarRowStyle.fill(selected: isSelected,
                                           hovering: hoveredSessionId == session.id))
        )
        // A real Button laid OVER the row, never a tap gesture around one: an
        // overlay is hit-tested first, so its clicks reach it rather than the
        // row underneath, and the row keeps its whole area clickable.
        //
        // The badge and the delete button share this one reserved slot, and the
        // badge WINS while ⌘ is down: they would otherwise draw on top of each
        // other on the hovered row, which is exactly the row the pointer is on
        // whenever anyone reads a number. ⌘-click is also how a second row
        // joins the selection, so the pointer is regularly here with ⌘ held —
        // and the ✕ is one pixel away from a click meaning "delete this".
        .overlay(alignment: .trailing) {
            if let badge = quickSwitchBadge(for: session.id) {
                badge
            } else if hoveredSessionId == session.id {
                Button {
                    requestDeleteChats([session.id], keyboard: false)
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.app(.body))
                        .symbolRenderingMode(.hierarchical)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .padding(.trailing, ChatMetrics.sidebarRowInset)
                .help("Delete chat")
            }
        }
        .onHover { isHovered in
            hoveredSessionId = isHovered ? session.id : nil
        }
        .contextMenu {
            // Right-clicking INSIDE a multi-selection acts on all of it, and
            // says how many; right-clicking outside one acts on the row.
            let inSelection = appState.sidebarSelection.count > 1
                && appState.sidebarSelection.contains(session.id)
            Button { beginRename(session.id, current: session.title) } label: { Text("Rename…")
                .font(.app(.body)) }
            groupMenu(for: inSelection ? appState.sidebarSelection : [session.id],
                      current: session.groupId)
            if inSelection {
                Button(role: .destructive) {
                    requestDeleteChats(appState.sidebarSelection, keyboard: false)
                } label: { Text(L10n.format("Delete %lld Chats", Int64(appState.sidebarSelection.count)))
                    .font(.app(.body)) }
            } else {
                Button(role: .destructive) {
                    requestDeleteChats([session.id], keyboard: false)
                } label: { Text("Delete")
                    .font(.app(.body)) }
            }
        }
    }

    /// One sandbox terminal row: the same chrome as a conversation row, a
    /// terminal glyph tinted by phase, the workspace's folder as the caption.
    @ViewBuilder
    private func terminalRow(_ t: TerminalSessionList.Session) -> some View {
        let isSelected = appState.chatWorkspace == .terminal(t.id)
        Button {
            KeyboardFocus.resignTextEditor(in: NSApp.keyWindow)
            showTerminal(t.id)
        } label: {
            HStack(spacing: 6) {
                Image(systemName: t.isInOwnWindow ? "macwindow" : "terminal")
                    .font(.app(.subheadline, weight: .medium))
                    .foregroundStyle(terminalTint(t.phase))
                VStack(alignment: .leading, spacing: 2) {
                    Text(L10n.text(t.displayName))
                        .font(.app(.rowTitle))
                        .lineLimit(1)
                        .foregroundStyle(.primary)
                    Text((t.workspace as NSString).lastPathComponent)
                        .font(.app(.caption2))
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.leading, ChatMetrics.sidebarRowInset)
            .padding(.trailing, ChatMetrics.sidebarRowInset + (t.canSuspend ? 44 : 18))
            .padding(.vertical, 5)
            .frame(maxWidth: .infinity, minHeight: ChatMetrics.sidebarButtonHeight,
                   alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(rowSpanProbe(t.id))
        .background(
            RoundedRectangle(cornerRadius: ChatMetrics.sidebarButtonCornerRadius)
                .fill(SidebarRowStyle.fill(selected: isSelected,
                                           hovering: hoveredSessionId == t.id))
        )
        .overlay(alignment: .trailing) {
            if let badge = quickSwitchBadge(for: t.id) {
                badge
            } else if hoveredSessionId == t.id {
                HStack(spacing: 4) {
                    if t.canSuspend {
                        Button {
                            appState.suspendTerminal(t.id)
                        } label: {
                            Image(systemName: "pause.circle.fill")
                                .font(.app(.body))
                                .symbolRenderingMode(.hierarchical)
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("Pause session (stops VM to free memory)")
                    }
                    Button {
                        requestCloseTerminal(t.id)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.app(.body))
                            .symbolRenderingMode(.hierarchical)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help(t.isActive ? "End session" : "Close")
                }
                .padding(.trailing, ChatMetrics.sidebarRowInset)
            }
        }
        .onHover { isHovered in
            hoveredSessionId = isHovered ? t.id : nil
        }
        .contextMenu {
            Button { beginRename(t.id, current: t.displayName) } label: { Text("Rename…")
                .font(.app(.body)) }
            groupMenu(for: [t.id], current: t.groupId)
            if t.isInOwnWindow {
                Button { showTerminal(t.id) } label: { Text("Show Window")
                    .font(.app(.body)) }
            } else {
                Button { moveToNewWindow(t.id) } label: { Text("Move Tab to New Window")
                    .font(.app(.body)) }
            }
            Menu("Theme") {
                Toggle("App Default", isOn: Binding(
                    get: { t.themeId == nil },
                    set: { _ in terminals.setTheme(t.id, themeId: nil) }))
                Divider()
                ForEach(TerminalTheme.all) { theme in
                    Toggle(theme.name, isOn: Binding(
                        get: { t.themeId == theme.id },
                        set: { _ in terminals.setTheme(t.id, themeId: theme.id) }))
                }
            }
            if t.canSuspend {
                Button { appState.suspendTerminal(t.id) } label: { Text("Pause Session")
                    .font(.app(.body)) }
            } else if t.phase == .suspended {
                Button { showTerminal(t.id) } label: { Text("Resume Session")
                    .font(.app(.body)) }
            }
            Button(role: .destructive) {
                requestCloseTerminal(t.id)
            } label: { Text(L10n.text(t.isActive ? "End Session" : "Close"))
                .font(.app(.body)) }
        }
        // Per row, so only the row asked presents; a live session's ✕ is a
        // small target and a misclick must not kill a TUI.
        .confirmationDialog(
            "End the \(t.displayName) session?",
            isPresented: Binding(get: { appState.pendingTerminalClose == t.id },
                                 set: { if !$0 { appState.pendingTerminalClose = nil } })
        ) {
            if t.canSuspend {
                Button { appState.suspendTerminal(t.id) } label: { Text("Pause & Free Memory")
                    .font(.app(.body)) }
            }
            Button(role: .destructive) { appState.closeTerminal(t.id) } label: { Text("End & Remove")
                .font(.app(.body)) }
                .keyboardShortcut(.defaultAction)
            Button(role: .cancel) { appState.pendingTerminalClose = nil } label: { Text("Cancel")
                .font(.app(.body)) }
        } message: {
            Text(L10n.text("Pause stops the VM to free memory while keeping this row to resume later. End removes the row; files written in the workspace are kept."))
        }
    }

    /// Drag a row onto another to take its slot. Reorders LIVE as the drag
    /// passes over rows (the `dropEntered` idiom), so the list shows where the
    /// row will land; the drop itself only ends the drag.
    private func reorderable(_ id: UUID, visible: [UUID]) -> SidebarReorder {
        SidebarReorder(id: id, dragging: $draggingRowId) { moved, target in
            appState.moveSidebarRow(moved, onto: target, visible: visible)
        }
    }

    /// Where a row sits, so the numbering can skip whatever has scrolled
    /// above the list. Attached ONLY while ⌘ is down: a probe on every row is
    /// a preference write per row per scroll frame, and outside this
    /// transient mode nothing reads the answer.
    @ViewBuilder
    private func rowSpanProbe(_ id: UUID) -> some View {
        if modifiers.commandHeld {
            GeometryReader { proxy in
                let frame = proxy.frame(in: .named(ChatSidebar.bandSpace))
                Color.clear.preference(
                    key: SidebarRowSpansKey.self,
                    value: [id: SidebarRowSpan(top: frame.minY, bottom: frame.maxY)])
            }
        }
    }

    /// The ⌘-digit badge for a row, nil when it wears none (⌘ up, or the row
    /// has scrolled out of sight). Shared by chat and terminal rows — one panel, one
    /// numbering.
    private func quickSwitchBadge(for id: UUID) -> AnyView? {
        guard modifiers.commandHeld,
              let slot = ChatQuickSwitch.slot(for: id, visible: panelRows.visible,
                                              numbering: numberedRows) else { return nil }
        return AnyView(
            Text("\(slot)")
                .font(.app(.caption2).weight(.semibold).monospacedDigit())
                .foregroundStyle(.secondary)
                .padding(.horizontal, 5)
                .padding(.vertical, 1)
                .background(
                    RoundedRectangle(cornerRadius: 4)
                        .fill(Color.primary.opacity(0.08))
                )
                .padding(.trailing, ChatMetrics.sidebarRowInset)
                // Decoration: it must never eat the click that selects the
                // row it is drawn on.
                .allowsHitTesting(false)
                .transition(AnyTransition.asymmetric(
                    insertion: .opacity.animation(.easeIn(duration: 0.25).delay(0.2)),
                    removal: .opacity.animation(.easeOut(duration: 0.15))
                 ))
                .animation(.easeInOut(duration: 0.25), value: modifiers.commandHeld))
    }

    private func beginRename(_ id: UUID, current: String) {
        renameDraft = ChatSessionTitle.isPlaceholder(current) ? "" : current
        appState.pendingRename = id
    }

    /// The one rename dialog, for chats and terminals alike.
    private var renameDialog: some View {
        Color.clear.frame(width: 0, height: 0)
            .alert("Rename Session",
                   isPresented: Binding(get: { appState.pendingRename != nil },
                                        set: { if !$0 { appState.pendingRename = nil } }),
                   presenting: appState.pendingRename) { id in
                TextField("Name", text: $renameDraft)
                Button {
                    appState.renameSession(id, to: renameDraft)
                    appState.pendingRename = nil
                } label: { Text("Rename")
                    .font(.app(.body)) }
                .keyboardShortcut(.defaultAction)
                Button(role: .cancel) { appState.pendingRename = nil } label: { Text("Cancel")
                    .font(.app(.body)) }
            } message: { _ in
                Text("Leave it empty to go back to the automatic name.").font(.app(.body))
            }
    }

    /// A terminal shows in the detail column, or — once moved out — in its
    /// own window, which a repeat open only raises.
    private func showTerminal(_ id: UUID) {
        if terminals.sessions.session(id)?.isInOwnWindow == true {
            AppActivation.openWindow(id: "terminalWindow", value: id, using: openWindow)
        } else {
            appState.showTerminal(id)
        }
    }

    private func moveToNewWindow(_ id: UUID) {
        if appState.chatWorkspace == .terminal(id) { appState.showConversation() }
        terminals.setInOwnWindow(id, true)
        AppActivation.openWindow(id: "terminalWindow", value: id, using: openWindow)
    }

    private func terminalTint(_ phase: TerminalSessionList.Session.Phase) -> Color {
        switch phase {
        case .preparing: return .orange
        case .live: return .green
        case .suspended: return .secondary
        case .exited: return .secondary
        case .failed: return .red
        }
    }

    /// Instant for exited/failed rows, confirmed while a session is alive.
    private func requestCloseTerminal(_ id: UUID) {
        if terminals.sessions.closeNeedsConfirmation(id) {
            appState.pendingTerminalClose = id
        } else {
            appState.closeTerminal(id)
        }
    }

    /// One destination row. All of them are the same shape by construction —
    /// the mockup's point is that this column reads as ONE list of places, not
    /// as a pile of controls that happen to be stacked.
    private func destinationRow(_ title: String, icon: String, selected: Bool,
                                badge: Int = 0,
                                action: @escaping () -> Void) -> some View {
        DestinationRowButton(selected: selected, action: action) {
            destinationLabel(title, icon: icon, selected: selected, badge: badge)
        }
    }

    @ViewBuilder
    private func destinationLabel(_ title: String, icon: String, selected: Bool,
                                  badge: Int = 0) -> some View {
        HStack(spacing: 7) {
            Image(systemName: icon)
                .font(.app(.rowTitle, weight: .medium))
                .frame(width: 16)
            // `rowTitle`, regular weight like a native sidebar; the selected
            // row is marked by its background, not its weight.
            Text(L10n.text(title))
                .font(.app(.rowTitle))
            Spacer(minLength: 4)
            if badge > 0 {
                Text("\(badge)")
                    .font(.app(.caption2).monospacedDigit())
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(.quaternary, in: Capsule())
            }
        }
        .foregroundStyle(Color.primary)
        // The SAME inner inset a conversation row uses, so a destination's icon
        // and a chat's title start on one line down the column.
        .padding(.horizontal, ChatMetrics.sidebarRowInset)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .contentShape(Rectangle())
    }

    /// The Agents row. A MENU, because "Agents" is two things: the agents you
    /// can start a conversation as, and the editor for them.
    private var agentsRow: some View {
        destinationRow("Agents", icon: "person.2",
                       selected: appState.chatWorkspace.isAgents) {
            appState.chatWorkspace.isAgents ? appState.showConversation() : appState.showAgents()
        }
    }

    private var activeDownloadCount: Int {
        downloads.downloads.values.filter { $0.status == .downloading }.count
    }

}

// MARK: - Chat Detail

struct ChatDetailView: View {
    let sessionId: UUID
    @EnvironmentObject var appState: AppState
    @State private var modelSettings: ModelSettingsRequest?
    /// Observed directly (AppState does not forward download publishes) — the
    /// create banner's "not downloaded" pill and the held-prompt readiness
    /// checks must repaint when the bytes land.
    @EnvironmentObject var downloads: DownloadManager
    @EnvironmentObject var server: ServerManager
    @EnvironmentObject var toolExecutor: ToolExecutor
    @EnvironmentObject var mcpManager: MCPManager
    @EnvironmentObject var chatEngine: ChatTurnEngine
    @Environment(\.openWindow) private var openWindow
    // Settings ▸ Interface, observed HERE because `ChatMetrics` reads these
    // keys straight off UserDefaults with no SwiftUI dependency: without a
    // real observer a size change reaches only rows that happen to re-render,
    // leaving the transcript in two fonts at once. The values feed the `.id`
    // on the row stack, which is what forces the rebuild.
    @AppStorage(InterfacePrefKey.textSize) private var interfaceTextSize = ChatTextSize.medium.rawValue
    @AppStorage(InterfacePrefKey.compactMode) private var interfaceCompact = false
    /// Read only to rebuild the transcript when it changes.
    @AppStorage(InterfacePrefKey.chatColumn) private var interfaceChatColumn = ChatColumnWidth.wide.rawValue
    @State private var inputText = ""
    /// True while the input method holds an unconfirmed composition in the
    /// composer — the binding stays blind to it, so this reports it.
    @State private var composerHasMarkedText = false
    @State private var composer = ComposerHandle()
    /// The chat whose draft the composer holds; nil while it is off screen.
    @State private var draftChat: UUID?
    /// The chat the microphone was started in.
    @State private var recordingChat: UUID?
    /// Where ↑/↓ have walked back to in this chat's own history. Per-tab state
    /// like everything else here — `ChatDetailView` is REUSED across tabs, so a
    /// walk left running would resume in someone else's conversation. Stale
    /// indexes are harmless by construction (`ComposerHistory` treats one that
    /// no longer names an entry as no walk at all), but resetting on the switch
    /// is what makes the first ↑ in a new tab mean what it says.
    @State private var composerWalk = ComposerHistory.Walk.idle
    // The three toolbar toggles mirror the visible session's persisted state
    // (`ChatSession.enableThinking` / `.mode` / `.useMCP`). They're loaded from
    // the session on appear AND on every `sessionId` change, and written back on
    // toggle — so each chat tab remembers its own Think/Agent/MCP choice instead
    // of leaking the active tab's value into the reused ChatDetailView.
    @State private var enableThinking = false
    @State private var reasoningEffort = ReasoningEffort.low
    @State private var isAgentMode = false
    @State private var mcpMode = false
    @State private var showMCPMarketplace = false
    @State private var executingPlanMessageId: UUID?
    // Follow-the-newest-line. The decision core is pure (`ChatScrollState`,
    // pinned by ChatScrollTests); the model holds it in a class so per-frame
    // scroll geometry doesn't re-evaluate the whole chat body — only the
    // pinned flag is published. `scrollPosition` is the one handle that moves
    // the transcript, so no view needs a `ScrollViewProxy` passed around.
    @StateObject private var scrollModel = ChatScrollModel()
    @State private var scrollPosition = ScrollPosition(idType: Never.self, edge: .bottom)
    @State private var pasteMonitor: Any?
    @State private var pendingImages: [PendingImage] = []
    @State private var pendingDocs: [PendingTextDoc] = []
    @State private var pendingVideos: [ChatVideo] = []
    @State private var pendingAudio: [ChatAudio] = []
    @StateObject private var recorder = AudioRecorder()
    // Plain Bool (not @FocusState): the composer is an NSTextView wrapper, so
    // AppKit first-responder is the source of truth and GrowingTextEditor mirrors
    // it back into this flag. The Cmd+V attach monitor reads it; on-appear and
    // post-generation code set it true to (re)focus the field.
    @State private var inputFocused = false
    /// The detail column's measured width — the panel next to the session
    /// sidebar, not the whole window. Drives `contentWidth` below. Zero until
    /// `body`'s root view reports its first `onGeometryChange`.
    @State private var columnWidth: CGFloat = 0

    /// The reading column (Settings ▸ Interface ▸ Chat Column) every capped
    /// site shares: transcript, composer, empty-state greeting.
    private var contentWidth: CGFloat {
        ChatMetrics.proseWidth(panelWidth: columnWidth)
    }
    @State private var composerHeight: CGFloat = 36
    // The composer's "create mode" (the chip rewired the composer into a
    // generator) is GONE: a media chip navigates to the Create pane, exactly
    // like the Tools menu. In-chat media generation is the agent tools' job
    // (`generate_image` & co.) — one way to drive a generator from a chat,
    // not two.
    // Pre-send intent nudge: when a message looks agentic / MCP-bound but the
    // matching mode is off, confirm before sending. `intentSuppress` remembers a
    // per-session "Send anyway" so we stop nagging that chat (keyed by session
    // id — the view is reused across tabs).
    @State private var pendingIntentPrompt: IntentPrompt?
    @State private var intentSuppress = SessionIntentSuppression()
    // Issue #227: built once per messages change, not per body pass. Rebuilding
    // inside the ForEach handed SwiftUI a fresh array on every layout pass and
    // the LazyVStack could spin forever.
    @State private var rows: [ChatRow] = []
    @State private var foldStore = FoldStore()
    /// The transcript lays out `rows[firstVisibleRow...]`; see `TranscriptWindow`.
    @State private var firstVisibleRow = 0
    /// Which conversation the cut belongs to. The messages observer cuts on
    /// first appearance (it is the one with `initial: true`); the session
    /// observer cuts on every switch, with its own copy of the rows, so
    /// neither depends on the other having run.
    @State private var windowSession: UUID?
    @State private var isRevealingEarlier = false


    private var session: ChatSession? {
        appState.chatSessions.first { $0.id == sessionId }
    }

    /// Generation state for THIS chat. The engine runs one turn at a time, so a
    /// chat that doesn't own the active turn must show Send (idle), not the Stop
    /// button — and its Send is disabled while another chat is mid-turn.
    // MARK: - "/" skill menu

    /// Highlighted row; Escape hides the menu without clearing what was typed.
    @State private var slashSelection: Int = 0
    @State private var slashDismissed: Bool = false
    /// What turning Voice on was missing (the mic, the speech model): its alert offers the fix.
    @State private var voiceSetupIssue: VoicePreflight.Issue?

    /// Skills answering the half-typed command, or none when the menu is
    /// closed. Guarded by `SlashCommands.query` FIRST: the skills folder is
    /// stat-ed on read, and this property is evaluated on every body pass
    /// (including ~10 Hz while a reply streams).
    private var slashMatches: [SkillSummary] {
        guard !slashDismissed, let q = SlashCommands.query(in: inputText) else { return [] }
        return SlashCommands.matches(query: q, in: AgentPrompt.skillManager.summaries)
    }

    /// Up/Down/Return/Tab/Escape while the menu is open. Returns false when
    /// it is closed, so the composer keeps every key it owns today.
    private func handleSlashKey(_ command: ComposerKeyCommand) -> Bool {
        let matches = slashMatches
        guard !matches.isEmpty else { return false }
        switch command {
        case .up:
            slashSelection = (slashSelection - 1 + matches.count) % matches.count
        case .down:
            slashSelection = (slashSelection + 1) % matches.count
        case .accept:
            pickSlashSkill(matches[min(slashSelection, matches.count - 1)])
        case .cancel:
            slashDismissed = true
        }
        return true
    }

    private func pickSlashSkill(_ skill: SkillSummary) {
        inputText = SlashCommands.accept(skill.name, in: inputText)
        slashSelection = 0
        inputFocused = true
    }

    private var composerState: ChatTurnEngine.ComposerState {
        chatEngine.composerState(for: sessionId)
    }

    /// Pull the toolbar toggles from the visible session into local @State.
    /// Called on appear and on every `sessionId` change — the view is reused
    /// across tabs, so without this the toggles would show the previous tab's
    /// values. Telegram sessions read the shared config instead (see
    /// `toolbarToggles`), so they don't sync here.
    private func syncTogglesFromSession() {
        guard !isExternalBridgeSession else { return }
        isAgentMode = session?.mode == .agent
        enableThinking = session?.enableThinking ?? false
        reasoningEffort = session?.reasoningEffort ?? .low
        mcpMode = session?.useMCP ?? false
    }

    /// True when the visible session mirrors a Telegram conversation. The
    /// think/agent/MCP toolbar toggles then read & write the shared
    /// `serverOptions.telegram` config (kept in sync with Settings, read live by
    /// the bridge) instead of the in-app per-session / app-level state.
    private var isExternalBridgeSession: Bool { session?.isExternalBridge == true }

    /// Resolved on/off state for the three mode toggles in the toolbar — sourced
    /// from `serverOptions.telegram` for a Telegram session, else the in-app
    /// state, and overridden by the tab's agent for whatever it decides.
    private var toolbarToggles: ChatModeToggles {
        let tg = appState.serverOptions.telegram
        return ChatModeToggles.resolve(
            isExternalBridge: isExternalBridgeSession,
            telegramThinking: tg.enableThinking, telegramAgent: tg.agentMode, telegramMCP: tg.useMCP,
            inAppThinking: enableThinking, inAppAgent: isAgentMode, inAppMCP: mcpMode,
            agentLock: agentModeLock)
    }

    /// What this tab's agent decided about Think / Tools / MCP, nil with no agent.
    private var agentModeLock: AgentModeLock? {
        guard let agent = activeAgent else { return nil }
        let resolved = appState.resolvedAgentSettings(
            agentId: agent.id,
            toolsEnabled: isAgentMode,
            mcpEnabled: mcpMode,
            thinkingEnabled: enableThinking,
            workingDirectory: session?.workingDirectory,
            disabledTools: ChatSession.disabledToolKinds(session?.disabledTools ?? []))
        return AgentModeLock(name: agent.name,
                             // The only one an agent may leave to the chat.
                             thinking: agent.enableThinking,
                             tools: resolved.toolsEnabled,
                             mcp: resolved.mcpEnabled)
    }

    // MARK: Mode controls (Think / Tools / MCP)

    @ViewBuilder private var serverStartControl: some View {
        let control = ChatServerStartControl.resolve(
            status: server.status,
            hasStartableModel: !appState.selectedModelPath.isEmpty || server.lanChatModelId != nil
        )
        if control != .hidden {
            Button {
                // The one button-start path; a second `server.start` call site
                // here is how the start paths would drift.
                appState.startServer(loadingSelection: true)
            } label: {
                HStack(spacing: 4) {
                    if control == .starting {
                        ProgressView().controlSize(.small).scaleEffect(0.6).frame(width: 10, height: 10)
                    } else {
                        Image(systemName: "play.fill").font(.app(.caption2, weight: .bold))
                    }
                    Text(L10n.text(control.title))
                        .font(.app(.caption).weight(.semibold))
                }
                .foregroundStyle(control.isRed ? Color.white : Color.secondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(control.isRed ? Color.red : Color.secondary.opacity(0.15), in: Capsule())
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .disabled(!control.isEnabled)
            .help(control == .starting
                  ? "Loading the model — this can take a while for a large one."
                  : "The server isn't running, so nothing can answer. Click to start it.")
        }
    }

    // The per-tab agent PICKER used to sit here, between the paperclip and the
    // mode discs. Starting a chat as an agent lives in the sidebar's Agents
    // destination now:

    /// The agent this tab is talking to (nil = none).
    private var activeAgent: Agent? { appState.agents.agent(id: session?.agentId) }

    /// Images/videos/PDFs/audio for this message, or a folder to ask questions
    /// about. Its own property (rather than inline in `composerControls`) so
    /// it carries a hover card like every other glyph in the row.
    private var attachmentMenu: some View {
        Menu {
            Button {
                pickAttachment()
            } label: {
                Label(L10n.text(attachmentMenuLabel), systemImage: "photo.on.rectangle")
            }
            Button {
                pickDocumentFolder()
            } label: {
                Label("Attach Folder for Q&A…", systemImage: "folder.badge.questionmark")
            }
        } label: {
            Image(systemName: "paperclip")
                .font(.app(.body, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: ChatMetrics.composerIconSize, height: ChatMetrics.composerIconSize)
                .background(Color.secondary.opacity(0.15))
                .clipShape(Circle())
        }
        // .plain button style (not .borderlessButton menu style) — the latter
        // substitutes its own chrome on macOS, dropping the circle background
        // and mis-baselining the glyph.
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .frame(width: ChatMetrics.composerControlSize, height: ChatMetrics.composerControlSize)
        .composerTip(.attachments(audioSupported: audioSupported, videoSupported: videoSupported))
    }

    private var attachmentMenuLabel: String {
        switch (videoSupported, audioSupported) {
        case (true, true): return "Attach Image, Video, PDF, or Audio…"
        case (true, false): return "Attach Image, Video, or PDF…"
        case (false, true): return "Attach Image, PDF, or Audio…"
        case (false, false): return "Attach Image or PDF…"
        }
    }

    /// Shared look for the composer's icon-only mode controls.
    private func modeIcon(_ icon: String, isOn: Bool, onColor: Color,
                          lockedBy: String? = nil) -> some View {
        Image(systemName: icon)
            .font(.app(.body, weight: .medium))
            .foregroundStyle(isOn ? onColor : Color.secondary)
            .frame(width: ChatMetrics.composerIconSize, height: ChatMetrics.composerIconSize)
            .background(isOn ? onColor.opacity(0.20) : Color.secondary.opacity(0.15))
            .clipShape(Circle())
            .overlay {
                if lockedBy != nil {
                    Circle()
                        .inset(by: 1)
                        .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [2, 2]))
                        .foregroundStyle((isOn ? onColor : Color.secondary).opacity(0.65))
                        .frame(width: ChatMetrics.composerIconSize,
                               height: ChatMetrics.composerIconSize)
                }
            }
            .frame(width: ChatMetrics.composerControlSize, height: ChatMetrics.composerControlSize)
            // A .plain Button without an explicit content shape only hit-tests
            // the drawn glyph pixels, not the disc.
            .contentShape(Circle())
    }

    /// What a locked disc offers instead of its own controls: who decided it, and
    /// the way to the place where that decision lives. A locked control that does
    /// nothing at all on click is the dead-control class — this is the same shape
    /// as the tool menu's "not in <agent>'s capabilities" rows.
    @ViewBuilder
    private func lockedModeMenu(_ agentName: String) -> some View {
        Text(L10n.format("Set by %@", agentName))
        Button {
            // ON that agent — the window otherwise opens on whoever sorts
            // first, which is the wrong one every time you got here from a
            // card that just named a different name.
            guard let id = activeAgent?.id else { return }
            appState.openAgentSettings(id, using: openWindow)
        } label: { Text("Edit Agent…")
            .font(.app(.body)) }
    }

    /// One brain: CLICK flips thinking, secondary-click picks the reasoning
    /// effort — same idiom as the wrench.
    private var thinkToggle: some View {
        Group {
            if let owner = toolbarToggles.thinkingLockedBy {
                Menu {
                    lockedModeMenu(owner)
                } label: {
                    modeIcon("brain", isOn: toolbarToggles.thinking, onColor: .blue, lockedBy: owner)
                }
            } else if isExternalBridgeSession {
                // Telegram session: write the shared config so the toggle stays
                // in sync with Settings and the bridge reads it live. No effort
                // menu — the bridge sends the plain boolean.
                Button {
                    appState.serverOptions.telegram.enableThinking.toggle()
                } label: {
                    modeIcon("brain", isOn: toolbarToggles.thinking, onColor: .blue)
                }
            } else {
                Menu {
                    reasoningEffortMenu
                } label: {
                    modeIcon("brain", isOn: toolbarToggles.thinking, onColor: .blue)
                } primaryAction: {
                    enableThinking.toggle()
                }
                .contextMenu { reasoningEffortMenu }
            }
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .composerTip(.thinking(isOn: toolbarToggles.thinking,
                               lockedBy: toolbarToggles.thinkingLockedBy))
    }

    /// The brain disc's secondary-click menu: how hard the model thinks while
    /// the toggle is on (`reasoning_effort`).
    @ViewBuilder private var reasoningEffortMenu: some View {
        Picker("Reasoning", selection: $reasoningEffort) {
            ForEach(ReasoningEffort.allCases) { effort in
                Text(L10n.text(effort.label)).font(.app(.body)).tag(effort)
            }
        }
        .pickerStyle(.inline).font(.app(.body))
    }

    /// One wrench: CLICK flips the tool loop, secondary-click opens the per-tool
    /// switches and the workspace.
    private var agentToggle: some View {
        Group {
            if let owner = toolbarToggles.toolsLockedBy {
                Menu {
                    lockedModeMenu(owner)
                } label: {
                    modeIcon("wrench", isOn: toolbarToggles.agent, onColor: .orange, lockedBy: owner)
                }
            } else {
                Menu {
                    toolMenuContent
                } label: {
                    modeIcon("wrench", isOn: toolbarToggles.agent, onColor: .orange)
                } primaryAction: {
                    setToolsEnabled(!toolbarToggles.agent)
                }
                .contextMenu { toolMenuContent }
            }
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .composerTip(.tools(isOn: toolbarToggles.agent,
                            workspace: session?.workingDirectory,
                            lockedBy: toolbarToggles.toolsLockedBy))
    }

    /// Flip the tool loop for this chat. Shared by the wrench click and the
    /// pre-send intent nudge, so the approval re-arm can't apply on one path
    /// and not the other.
    private func setToolsEnabled(_ on: Bool) {
        // The agent decides this one — the disc offers no primary action while
        // locked, but the pre-send nudge calls in here too.
        guard toolbarToggles.toolsLockedBy == nil else { return }
        if isExternalBridgeSession {
            // Telegram session: flip the shared config (in sync with Settings);
            // no per-session approval state applies here.
            appState.serverOptions.telegram.agentMode = on
            return
        }
        isAgentMode = on
        // Re-arm the approval gate every time the user re-enters Agent mode.
        // "Always allow this session" decays here — for THIS tab only; other
        // tabs keep their decision.
        if !on { chatEngine.revokeTools(sessionId: sessionId) }
    }

    // MARK: Per-chat tool switches
    //
    // Subtractive by construction: the menu writes to the SESSION's disabled
    // set, which `AgentResolution` removes from whatever the agent (or the app
    // defaults) already allowed. A chat tab can therefore never hand an agent a
    // capability its own settings forbid — those rows render disabled instead of
    // offering a switch that the resolver would ignore.

    /// What the tab's agent permits at all; everything when there's no agent.
    private var agentAllowedTools: Set<AgentToolKind> {
        activeAgent.map { $0.capabilities.resolvedTools() } ?? Set(AgentToolKind.allCases)
    }

    private var disabledToolSet: Set<AgentToolKind> {
        ChatSession.disabledToolKinds(session?.disabledTools ?? [])
    }

    private func isToolEnabled(_ tool: AgentToolKind) -> Bool {
        agentAllowedTools.contains(tool) && !disabledToolSet.contains(tool)
    }

    private func setTool(_ tool: AgentToolKind, enabled: Bool) {
        guard let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
        var disabled = disabledToolSet
        if enabled { disabled.remove(tool) } else { disabled.insert(tool) }
        appState.chatSessions[idx].disabledTools = disabled.map(\.rawValue).sorted()
        appState.saveChatHistory()
    }

    /// Per-tool switches + the workspace they apply to. No on/off row: that is
    /// what a click on the wrench does, and one boolean with two controls is how
    /// the two end up disagreeing. No bulk "all" rows either — they duplicated
    /// the switches sitting directly beneath them, and read as a second way to
    /// turn the loop off.
    @ViewBuilder
    private var toolMenuContent: some View {
        ForEach(AgentToolGroup.allCases, id: \.self) { group in
            let tools = group.tools
            if !tools.isEmpty {
            Section(L10n.text(group.title)) {
                ForEach(tools, id: \.self) { tool in
                    let allowed = agentAllowedTools.contains(tool)
                    Button {
                        setTool(tool, enabled: !isToolEnabled(tool))
                    } label: {
                        if isToolEnabled(tool) {
                            Label(L10n.text(tool.displayName), systemImage: "checkmark")
                        } else if allowed {
                            Text(L10n.text(tool.displayName))
                        } else {
                            // The agent forbids it — say so rather than showing
                            // an off switch the user can't turn on.
                            Text("\(tool.displayName) — not in \(activeAgent?.name ?? "agent")'s capabilities")
                        }
                    }
                    .font(.app(.callout))
                    .disabled(!allowed || isExternalBridgeSession)
                }
            }
            }
        }

        Divider()
        Button {
            if let picked = WorkspacePicker.pickDirectory() {
                workingDirectoryBinding.wrappedValue = picked
            }
        } label: { Text("Workspace…")
            .font(.app(.body)) }
        .disabled(isExternalBridgeSession)
        Text(L10n.text(session?.workingDirectory ?? "No workspace set")).font(.app(.body))
    }

    /// Flip MCP for this chat — the Telegram bridge writes the shared config it
    /// reads live, everyone else the app-level state.
    private func setMCPEnabled(_ on: Bool) {
        guard toolbarToggles.mcpLockedBy == nil else { return }
        if isExternalBridgeSession {
            appState.serverOptions.telegram.useMCP = on
        } else {
            mcpMode = on
        }
    }

    /// Same shape as `agentToggle`: click toggles, secondary-click opens the
    /// Marketplace the gear half used to hold.
    private var mcpToggle: some View {
        Group {
            if let owner = toolbarToggles.mcpLockedBy {
                Menu {
                    lockedModeMenu(owner)
                } label: {
                    modeIcon("puzzlepiece.extension", isOn: toolbarToggles.mcp,
                             onColor: .purple, lockedBy: owner)
                }
            } else {
                Menu {
                    mcpMenuContent
                } label: {
                    modeIcon("puzzlepiece.extension", isOn: toolbarToggles.mcp, onColor: .purple)
                } primaryAction: {
                    setMCPEnabled(!toolbarToggles.mcp)
                }
                .contextMenu { mcpMenuContent }
            }
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .composerTip(.mcp(isOn: toolbarToggles.mcp, lockedBy: toolbarToggles.mcpLockedBy))
    }

    @ViewBuilder
    private var mcpMenuContent: some View {
        Button { showMCPMarketplace = true } label: { Text("MCP Marketplace…")
            .font(.app(.body)) }
    }

    /// A conversation with nothing in it yet. Rendered instead of an empty
    /// scroll view so the composer sits under a greeting in the middle of the
    /// window rather than pinned to the bottom of a blank page.
    private var isEmptyConversation: Bool {
        (session?.messages.isEmpty ?? true) && composerState != .generatingHere
    }

    /// Which reply Cmd+R / the footer's Regenerate button targets — the
    /// last assistant message, so the button only ever shows on that one.
    private var lastAssistantMessageId: UUID? {
        session?.messages.last { $0.role == .assistant }?.id
    }

    private static let wordmark: NSImage? = {
        let image = BundledAsset.image("mlx-serve-wordmark.png")
        image?.isTemplate = true
        return image
    }()

    /// The wordmark, anchored just under the toolbar on an empty plain chat:
    /// a TEMPLATE image (alpha only), tinted with the label colour so it reads
    /// in both modes — the source art is white on black and would vanish in
    /// light mode.
    @ViewBuilder
    private var wordmarkHeader: some View {
        if activeAgent == nil, let mark = Self.wordmark {
            Image(nsImage: mark)
                .renderingMode(.template)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(width: 240)
                .foregroundStyle(.primary)
                .padding(.top, 24)
                .accessibilityLabel("MLX-Serve")
        }
    }

    /// Greeting + discovery chips, one fixed-height block. The vertical slack
    /// lives OUTSIDE this view (two sibling Spacers in the body) — a Spacer
    /// nested in here shares space unevenly with the body's own trailing one,
    /// which is what pinned the whole group to the bottom of the window.
    private var emptyState: some View {
        VStack(spacing: 8) {
            // Plain SF Pro, one solid colour. It was `design: .rounded` under a
            // top-to-bottom LinearGradient — a different typeface from the rest
            // of the app, wearing a fade that reads as a rendering artefact at
            // this size rather than as depth.
            // The agent's NAME, not the word "Agent" with the name as its
            // caption — the name is the thing, the category isn't (same
            // inversion the sidebar rows had). Under it, what the agent is
            // FOR, which is what tells you what to ask it.
            Text(ChatGreeting.heading(agentName: activeAgent?.name))
                .font(.app(.largeTitle, weight: .semibold))
                .foregroundStyle(.primary)
            if let subtitle = ChatGreeting.subtitle(agentBrief: activeAgent?.brief,
                                                    serverRunning: canAnswer) {
                Text(L10n.text(subtitle))
                    .font(.app(.callout))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            // Discovery chips: the features that otherwise live only in the
            // menu-bar tray (media generation, Model Browser, Tasks, the CLI
            // launcher). Under the greeting, gone once the conversation starts
            // — and absent entirely on an agent thread, where they advertise
            // the app to somebody who has already picked who to talk to.
            if ChatGreeting.showsDiscoveryChips(hasAgent: activeAgent != nil,
                                                isExternalBridge: session?.isExternalBridge == true) {
                // A media chip navigates to the Create pane, exactly like the
                // Tools menu — the composer never becomes a generator.
                EmptyStateChipRow()
                    .padding(.top, 18)
            }
        }
        // Same column as the transcript and the composer below it, so the
        // greeting sits over the field rather than spanning the window.
        .frame(maxWidth: contentWidth)
        .frame(maxWidth: .infinity)
        .padding(.horizontal, ChatMetrics.gutter)
        .padding(.bottom, 22)
    }

    private func messageBubbleRow(_ m: ChatMessage) -> some View {
        let isLast = m.id == session?.messages.last?.id
        // Your message goes alone. A reply takes the model's turn above it
        // with it, and only where the transcript can be cut.
        let onDelete: (() -> Void)? = m.role == .user
            ? { deleteKeepingPlace { appState.deleteMessage(in: sessionId, messageId: m.id) } }
            : ChatTurn.footerDeletes(m, isLast: isLast)
                ? { deleteTurn(endingAt: m.id) }
                : nil
        // Both roles are editable, and they mean different things. Editing
        // YOUR message is a re-ask: the turns after it answered something you
        // no longer said, so they go and it resubmits. Editing the MODEL's is
        // putting words in its mouth — that turn already happened, and the
        // point is to steer what comes next (Continue, or the following turn),
        // so nothing is dropped and nothing re-runs.
        let onEdit: ((String) -> Void)? = session?.isExternalBridge == true ? nil : { newText in
            if m.role == .user {
                editAndResend(messageId: m.id, newText: newText)
            } else {
                appState.editAssistantMessage(in: sessionId, messageId: m.id, newText: newText)
            }
        }
        let onRegenerate: (() -> Void)? = (m.role == .assistant && m.id == lastAssistantMessageId)
            ? { regenerateLastResponse() }
            : nil
        // Only the last message: a continuation streams into the END of the
        // transcript, so offering it on an earlier reply would append the text
        // to a different bubble.
        let onContinue: (() -> Void)? = (isLast && canContinue)
            ? { continueReply() }
            : nil
        // Branch here. Offered on both roles and at any depth — unlike
        // Continue and Regenerate, which act on the END of the transcript, a
        // fork is a statement about this message. A task run or a bridge
        // mirror can be branched INTO an ordinary chat, so no read-only gate:
        // nothing about the source is changed.
        let onFork: (() -> Void)? = ChatFork.isForkable(session?.messages ?? [], at: m.id)
            ? { appState.forkSession(sessionId, from: m.id) }
            : nil
        return MessageBubble(
            message: m,
            sources: sourcesFor(m),
            liveTokens: m.isStreaming ? chatEngine.liveCompletionTokens(for: sessionId) : 0,
            onIncreaseContext: {
                let path = appState.selectedModelPath
                let has = ModelSettingsFile.load().override(for: path)?.hasSettings ?? false
                switch ContextIncreaseTarget.resolve(hasOverride: has) {
                case .modelSettings:
                    modelSettings = ModelSettingsRequest(path: path, title: ModelDisplayName.pretty((path as NSString).lastPathComponent))
                case .appSettings:
                    appState.showSettings()
                }
            },
            onDelete: onDelete,
            onEdit: onEdit,
            onRegenerate: onRegenerate,
            onContinue: onContinue,
            onSelectRevision: { index in
                appState.selectRevision(in: sessionId, messageId: m.id, index: index)
            },
            onFork: onFork,
            onWillResize: { applyScroll(.rowWillResize) },
            onDidResize: { applyScroll(.rowDidResize) },
            foldStore: foldStore)
        .equatable()
        .id(m.id)
    }

    private var transcriptScrollView: some View {
        ScrollView {
            // Not lazy: a lazy stack ESTIMATES its height from the rows
            // it has built, and every scroll decision below aims at
            // that number (story: docs/gotchas/app.md).
            VStack(spacing: ChatMetrics.transcriptSpacing) {
                if firstVisibleRow > 0 {
                    showEarlierButton
                }
                ForEach(rows[firstVisibleRow...]) { row in
                    switch row {
                    case .message(let m):
                        messageBubbleRow(m)
                    case .toolCall(let call, let results, let calls, let owned):
                        ToolCallRow(call: call, results: results, calls: calls,
                                    ownedHandles: owned,
                                    sessionId: sessionId).id(call.id)
                    }
                }
                // A property of the transcript's END, not of a row: the
                // turn stopped on something that carries no footer.
                if let last = session?.messages.last,
                   ChatTurn.needsEndFooter(session?.messages ?? [],
                                           turnInFlight: composerState == .generatingHere) {
                    TurnEndFooter(
                        endedAt: last.timestamp,
                        onRegenerate: canRegenerate ? { regenerateLastResponse() } : nil,
                        onDelete: { deleteTurn(endingAt: last.id) })
                }
                // Live media generation, under the tool-call row that
                // started it. These block chat decode on the one GPU for
                // anything from seconds to minutes, so the alternative is
                // a window that looks frozen. Only in the chat whose turn
                // ASKED for it — with concurrent turns, ownership rides
                // `mediaProgressSessionId`, not just "is generating".
                if composerState == .generatingHere,
                   chatEngine.mediaProgressSessionId == sessionId,
                   let progress = chatEngine.mediaProgress {
                    MediaProgressCard(progress: progress)
                        .id("mediaProgress")
                }
            }
            // The reading measure. The window is free to be as wide as
            // the user wants; the prose is not (`ChatMetrics`).
            .frame(maxWidth: contentWidth)
            .frame(maxWidth: .infinity)
            .padding(.horizontal, ChatMetrics.gutter)
            .padding(.vertical, 20)
        }
        .sheet(item: $modelSettings) { ModelSettingsSheet(request: $0).environmentObject(appState).environmentObject(server).environmentObject(appState.downloads) }
        // Transcript text used to run straight into the floating model
        // picker. The toolbar band's own full-width background stays
        // hidden (the cluster carries its own material — that's what
        // keeps content from bleeding THROUGH the controls); this is
        // the other half, frosting the content as it passes UNDER them,
        // drawn by the scroll view itself so nothing new can intercept
        // a click.
        .scrollEdgeEffectStyle(.soft, for: .top)
        // The empty toolbar band gives that effect nothing to frost, so
        // unclipped rows would run under it to the window's top edge.
        .clipped()
        .contentShape(Rectangle())
        // A chat opens at its newest line by LAYOUT, with the real
        // heights in hand, not by a jump aimed at an estimate of them.
        .defaultScrollAnchor(.bottom, for: .initialOffset)
        // The transcript is moved from exactly one place — `applyScroll`
        // — and only ever by a decision `ChatScrollState` made.
        .scrollPosition($scrollPosition)
        // While following, the scroll view keeps its own bottom edge
        // glued as the content grows, so a streamed token costs NOTHING:
        .defaultScrollAnchor(scrollModel.isPinnedToBottom ? .bottom : nil,
                             for: .sizeChanges)
        // The scroll view's OWN geometry says how far the end sits below
        // the fold. This replaces a preference key published by a 1pt
        // anchor view, which raced the layout it was measuring and could
        // not see the viewport at all without a second preference key.
        .onScrollGeometryChange(for: CGFloat.self) {
            ChatScrollState.distanceFromBottom($0)
        } action: { _, distance in
            applyScroll(.geometryChanged(distanceFromBottom: distance))
        }
        // The two numbers a fold's correction is made of.
        .onScrollGeometryChange(for: CGPoint.self) {
            CGPoint(x: $0.contentOffset.y, y: $0.contentSize.height)
        } action: { _, g in
            applyScroll(.contentGeometry(offsetY: g.x, contentHeight: g.y))
        }
        // Who is moving it. The predecessor was an app-global NSEvent
        // scroll-wheel monitor: it fired for every other window in the
        // app, disengaged on a single upward notch (including the
        // rubber-band settle after flinging TO the bottom, which is why
        // auto-follow so often refused to come back), and was blind to
        // scroller drags, keyboard scrolling and window resizes.
        .onScrollPhaseChange { _, phase in
            applyScroll(.driverChanged(ChatScrollDriver(phase)))
        }
        .overlay(alignment: .bottom) {
            // The old affordance was a 4pt accent strip with hit-testing
            // off: it reported the state and offered no way out of it.
            Group {
                if !scrollModel.isPinnedToBottom {
                    jumpToLatestButton
                        .transition(.opacity.combined(with: .scale(scale: 0.85)))
                }
            }
            .animation(.easeInOut(duration: 0.18), value: scrollModel.isPinnedToBottom)
        }
        // A new conversation is a new scroll view, laid out from its
        // initial anchor instead of inheriting an offset measured in
        // the transcript it replaces. A metrics change rebuilds every
        // row anyway (they read `ChatMetrics` at build time).
        .id("transcript-\(sessionId)-\(interfaceTextSize)-\(interfaceCompact)-\(interfaceChatColumn)")
    }

    var body: some View {
        VStack(spacing: 0) {
            if isEmptyConversation {
                wordmarkHeader
                // Two SIBLING spacers (this one + the trailing one below the
                // composer) split the slack evenly, so greeting + chips +
                // composer sit as one group in the middle of the window.
                Spacer(minLength: 0)
                emptyState
            } else {
                // Messages
                transcriptScrollView
                // The divider belongs to the transcript — against the empty
                // state's greeting it would draw a line across mid-window.
                Divider()
            }   // end else (non-empty conversation)

            // Input area — iMessage style
            VStack(spacing: 4) {
              if session?.isExternalBridge == true {
                // Telegram bridge sessions mirror a phone conversation and are
                // read-only on the Mac: a Telegram bot can only post as itself,
                // so there's no coherent way to inject a Mac-typed user turn.
                // Reply from the phone; the mirror updates live here.
                HStack(spacing: 8) {
                    Image(systemName: "paperplane.fill")
                        .foregroundStyle(.secondary)
                    Text("Telegram conversation — view only. Reply from your phone.")
                        .font(.app(.caption))
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
              } else {
                // Pending attachment thumbnails (images + PDFs + videos + audio)
                if !pendingImages.isEmpty || !pendingDocs.isEmpty || !pendingVideos.isEmpty || !pendingAudio.isEmpty {
                    AttachmentPreviewRow(images: $pendingImages, docs: $pendingDocs, videos: $pendingVideos, audio: $pendingAudio)
                }

                // Attached document folder (mini RAG) — indexing progress / ready chip
                if let docIndex = appState.documentIndexes[sessionId] {
                    DocumentFolderChip(index: docIndex) {
                        docIndex.cancel()
                        appState.documentIndexes.removeValue(forKey: sessionId)
                        // Detach is a user decision — drop the persisted pick
                        // too, or the folder would re-attach on next launch.
                        if let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) {
                            appState.chatSessions[idx].attachedFolderPath = nil
                        }
                        SecurityScopedBookmark.clear(
                            name: SecurityScopedBookmark.attachedFolderName(sessionId))
                    }
                }

                // Voice mode lives INLINE: a talking orb just above the input,
                // not a sheet over the transcript (the sheet hid the
                // conversation and duplicated the composer's own toggles).
                // Renders nothing while voice is off.
                VoiceOrbView(controller: appState.chatVoice, sessionId: sessionId)

                // The note waiting for the agent's next step, where the user
                // is looking during a long run.
                if let note = steeringNote {
                    SteeringNoteRow(note: note, onPause: { pauseSteeringNote() })
                }
                if let note = chatEngine.steering.restoringNote(for: sessionId) {
                    SteeringNoteRow(note: note, isPaused: true, onPause: { restoreSteeringNote() })
                }

                // The chat model loading: what it is doing and how long is left.
                ModelLoadProgressRow(chatTargetOnly: true)

                // One rounded container, two rows: the input on top with the
                // full width of the column, its controls beneath — inside the
                // same border, so they read as belonging to it.
                VStack(alignment: .leading, spacing: 6) {
                    composerField
                    composerControls
                }
                .padding(8)
                .background(Color(nsColor: .textBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 18))
                .overlay(
                    RoundedRectangle(cornerRadius: 18)
                        .stroke(Color.secondary.opacity(0.25), lineWidth: 0.5)
                )
                // "/" skill menu, past the clip so it can hang above the container.
                .slashSkillMenu(matches: slashMatches,
                                selection: min(slashSelection, max(0, slashMatches.count - 1)),
                                onPick: { pickSlashSkill($0) })
                // Hover cards for the row's bare glyphs. Drawn HERE, past the
                // clip: an overlay on the control itself is cut off at the
                // container's rounded edge and lands over the text field.
                .composerTipOverlay()
              }   // end else (non-Telegram composer)
            }
            .frame(maxWidth: contentWidth)
            .frame(maxWidth: .infinity)
            .padding(.horizontal, ChatMetrics.gutter)
            .padding(.vertical, 10)
            // Once the transcript exists, the composer is the window's bottom
            // BAR and reads as one: a material band under a full-width divider
            // (the divider belongs to the transcript, above). In the empty
            // state it is a floating field under the greeting, so no band —
            // a bar across the middle of a blank window is a seam.
            .background(isEmptyConversation ? AnyShapeStyle(.clear) : AnyShapeStyle(.bar))
            // The top spacer's sibling — see the empty-state branch above.
            if isEmptyConversation { Spacer(minLength: 0) }
        }
        // Cmd+R — regenerate the last reply. A zero-size hidden button rather
        // than a window-level `.commands` entry: it needs THIS tab's session
        // and toolbar state, and disabling it here (rather than graying out a
        // menu item elsewhere) is what keeps it from firing mid-stream or on
        // an empty chat.
        .background(
            Button(action: regenerateLastResponse) { EmptyView() }
                .keyboardShortcut("r", modifiers: .command)
                .disabled(!canRegenerate)
                .frame(width: 0, height: 0)
                .opacity(0)
                // A shortcut keeps the action it was last enabled with, and
                // this view is reused across chats.
                .id(sessionId)
        )
        .onDrop(of: [.image, .pdf, .audio, .movie, .fileURL], isTargeted: nil) { providers in
            for provider in providers {
                // A text or source file, told by its name: a `.zig` has no system type, and a `.ts` has a video one.
                if TextAttachment.isTextFile(ext: ((provider.suggestedName ?? "") as NSString).pathExtension)
                    || provider.registeredTypeIdentifiers.contains(where: { UTType($0).map(TextAttachment.isTextType) ?? false }) {
                    _ = provider.loadObject(ofClass: URL.self) { url, _ in
                        guard let url, TextAttachment.isTextFile(ext: url.pathExtension) else { return }
                        DispatchQueue.main.async { addTextAttachment(url) }
                    }
                } else if provider.hasItemConformingToTypeIdentifier(UTType.pdf.identifier) {
                    provider.loadFileRepresentation(forTypeIdentifier: UTType.pdf.identifier) { url, _ in
                        guard let url = url else { return }
                        let name = url.lastPathComponent
                        if let text = Self.extractPDFText(from: url) {
                            DispatchQueue.main.async {
                                attach(ComposerDraft(docs: [PendingTextDoc(name: name, text: text, kind: .pdf)]), to: sessionId)
                            }
                        } else {
                            DispatchQueue.main.async { showPDFError(name) }
                        }
                    }
                } else if audioSupported, provider.hasItemConformingToTypeIdentifier(UTType.audio.identifier) {
                    // Decode inside the closure — the temp URL is only valid here.
                    provider.loadFileRepresentation(forTypeIdentifier: UTType.audio.identifier) { url, _ in
                        guard let url = url else { return }
                        let name = url.lastPathComponent
                        let pcm = AudioPreprocessor.preprocess(url: url)
                        DispatchQueue.main.async {
                            if let pcm, pcm.count >= 4 {
                                attach(ComposerDraft(audio: [ChatAudio(name: name, pcm: pcm)]), to: sessionId)
                            } else {
                                showAudioError(name)
                            }
                        }
                    }
                } else if videoSupported, provider.hasItemConformingToTypeIdentifier(UTType.movie.identifier) {
                    // The temp URL is only valid inside the closure and frame
                    // extraction is async, so decode from a copy we own.
                    provider.loadFileRepresentation(forTypeIdentifier: UTType.movie.identifier) { url, _ in
                        guard let url = url else { return }
                        let copy = FileManager.default.temporaryDirectory
                            .appendingPathComponent("\(UUID().uuidString)-\(url.lastPathComponent)")
                        guard (try? FileManager.default.copyItem(at: url, to: copy)) != nil else {
                            DispatchQueue.main.async { showVideoError(url.lastPathComponent) }
                            return
                        }
                        DispatchQueue.main.async {
                            addVideoAttachment(copy, name: url.lastPathComponent, removeAfter: true)
                        }
                    }
                } else if let imageType = provider.registeredTypeIdentifiers.first(where: {
                    UTType($0)?.conforms(to: .image) == true
                }) {
                    // The image's OWN bytes, asked for by the type the provider
                    // actually REGISTERED — a Finder drag of a PNG registers
                    // `public.png`, not `public.image`, so a request for the
                    // umbrella type fails. `loadItem` hands back the file URL
                    // (Finder) or the data, and either way the encoding survives:
                    // `loadObject(ofClass: NSImage.self)` decodes to an NSImage
                    // and throws the bytes away, so a dropped PNG used to be
                    // stored as a re-encoded JPEG.
                    //
                    // The name comes from the URL when there is one and from
                    // `suggestedName` otherwise (`droppedName`); an extension
                    // neither supplies comes from the bytes themselves
                    // (`AttachmentStore.payload`).
                    //
                    // The fallback is for a provider that only offers the decoded
                    // object. It is not what makes a browser drag work: a drag
                    // out of a page registers `public.jpeg` with NO loader block
                    // behind it (measured, Brave), so nothing loads by any route
                    // and the drop does nothing — as it did before this change.
                    let suggested = provider.suggestedName
                    provider.loadItem(forTypeIdentifier: imageType) { item, _ in
                        let url = item as? URL
                        let bytes: Data? = (item as? Data) ?? url.flatMap { try? Data(contentsOf: $0) }
                        if let bytes, let image = NSImage(data: bytes) {
                            let name = AttachmentStore.droppedName(url: url, suggested: suggested)
                            DispatchQueue.main.async {
                                attach(ComposerDraft(images: [PendingImage(image: image, original: bytes, filename: name)]), to: sessionId)
                            }
                            return
                        }
                        provider.loadObject(ofClass: NSImage.self) { image, _ in
                            guard let image = image as? NSImage else { return }
                            DispatchQueue.main.async {
                                attach(ComposerDraft(images: [PendingImage(image: image)]), to: sessionId)
                            }
                        }
                    }
                }
            }
            return true
        }
        // No toolbar: everything that lived in it has a better home. The model
        // picker, the mode discs and the server control are in the COMPOSER row
        // (they configure the message, or report the thing you discover by
        // typing); Settings is a sidebar destination and still ⌘, from the menu
        // bar. What was left was an empty band across the top of the window,
        // so its MATERIAL is hidden — by `standardSplitView`, which hosts every
        // mode of this window, not here (on this view it covered only
        // conversation mode and the chrome flipped as you switched panes).
        //
        // What the material was FOR: it frosted content scrolling under the
        // floating toolbar cluster, and `scrollEdgeEffectStyle` needs a bar to
        // attach to (text clipped mid-line under the model picker, live
        // 2026-07-30). Both were about the CLUSTER, and the cluster is gone —
        // nothing floats over the transcript any more. What still passes under
        // something is the sidebar's pinned destinations, so that block carries
        // its own backdrop rather than relying on an effect with nothing to
        // attach to.
        //
        // Hiding the bar ITSELF (`.toolbar(.hidden)`) is the thing that must
        // not come back: the traffic lights and the sidebar-collapse button are
        // its residents, and it took them with it (live 2026-08-09).
        .sheet(isPresented: $showMCPMarketplace) {
            MCPMarketplaceView()
                .environmentObject(mcpManager)
        }
        .onAppear {
            inputFocused = true
            syncTogglesFromSession()
            restoreAttachedFolderIfNeeded()
            restoreDraft()
            recoverSteeringNoteIfIdle()
            applyScroll(.transcriptShown)
            watchPaste()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            stashDraft()
        }
        .onDisappear {
            stashDraft()
            // A closed window keeps this view alive; what it holds is stale from here on.
            draftChat = nil
            // Generation lives on the app-level engine now — closing the chat
            // window must NOT cancel an in-flight turn (the voice assistant may
            // be driving it with no window open). Only tear down this view's
            // paste monitor.
            if let monitor = pasteMonitor {
                NSEvent.removeMonitor(monitor)
                pasteMonitor = nil
            }
        }
        // Pre-send nudge to enable Agent / MCP mode when the message looks like
        // it needs it. "Send Anyway" suppresses the suggestion for this chat.
        .confirmationDialog(
            pendingIntentPrompt == .mcp ? "Enable MCP first?" : "Turn Tools on first?",
            isPresented: Binding(get: { pendingIntentPrompt != nil },
                                 set: { if !$0 { pendingIntentPrompt = nil } }),
            titleVisibility: .visible,
            presenting: pendingIntentPrompt
        ) { prompt in
            Button(prompt == .mcp ? "Enable MCP & Send" : "Turn Tools On & Send") {
                enableForPrompt(prompt)
                pendingIntentPrompt = nil
                proceedSend()
            }
            // The nudge exists to recommend this one, so it is what Return
            // takes. "Send Anyway" stays a deliberate click — it also
            // suppresses the suggestion for the rest of the chat, which is
            // not something to hand to a reflex.
            .keyboardShortcut(.defaultAction)
            Button {
                intentSuppress.suppress(prompt, for: sessionId)
                pendingIntentPrompt = nil
                proceedSend()
            } label: { Text("Send Anyway")
                .font(.app(.body)) }
            Button(role: .cancel) { pendingIntentPrompt = nil } label: { Text("Cancel")
                .font(.app(.body)) }
        } message: { prompt in
            Text(prompt == .mcp
                 ? "This looks like it needs one of your MCP servers, but MCP mode is off. Enable it so those tools are available?"
                 : "This looks like a task for the agent (creating files, running commands, browsing the web…), but Tools is off. Turn it on so the model can use them?").font(.app(.body))
        }
        // Persist the toolbar toggles back onto the visible session so each tab
        // remembers its own Think/Agent/MCP choice. Telegram sessions write the
        // shared config in their button handlers instead, so skip them here.
        .onChange(of: isAgentMode) { _, newValue in
            guard !isExternalBridgeSession,
                  let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
            appState.chatSessions[idx].mode = newValue ? .agent : .chat
        }
        .onChange(of: enableThinking) { _, newValue in
            guard !isExternalBridgeSession,
                  let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
            appState.chatSessions[idx].enableThinking = newValue
        }
        .onChange(of: reasoningEffort) { _, newValue in
            guard !isExternalBridgeSession,
                  let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
            appState.chatSessions[idx].reasoningEffort = newValue
        }
        .onChange(of: mcpMode) { _, newValue in
            guard !isExternalBridgeSession,
                  let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
            appState.chatSessions[idx].useMCP = newValue
        }
        // Ahead of the handlers below, which put a steering note into the field:
        // it must land on the incoming chat's draft, not the outgoing one's.
        .onChange(of: sessionId) { _, _ in
            pendingIntentPrompt = nil
            guard draftChat != nil else { return }   // closed: `onAppear` loads it
            stashDraft()
            restoreDraft()
        }
        .onChange(of: composerState) { _, state in
            if state == .idle {
                // A turn that ended without reaching a step (Stop, an error)
                // leaves its note nowhere to go: back into the composer.
                pauseSteeringNote()
                inputFocused = true
            }
        }
        .onChange(of: composerHasMarkedText) { _, marked in
            if !marked { restoreSteeringNote() }
        }
        .onChange(of: chatEngine.steering.restoringNote(for: sessionId)) { _, _ in
            restoreSteeringNote()
        }
        // The keyboard arriving in the composer collapses the sidebar selection
        // to this chat. Keyed on the focus MIRROR rather than on the click, so
        // it covers every way the field ends up holding the keyboard — and the
        // rule is what keeps ⌘⌫ from raising a delete dialog mid-message with
        // several chats still lit behind the field.
        .onChange(of: inputFocused) { _, focused in
            guard focused,
                  let collapsed = SidebarMultiSelect.focusingComposer(
                      in: sessionId, selection: appState.sidebarSelection)
            else { return }
            appState.sidebarSelection = collapsed
        }
        .onChange(of: session?.messages, initial: true) { _, msgs in
            rows = ChatRowBuilder.rows(from: msgs ?? [])
            if windowSession != sessionId {
                cutTranscriptWindow()
            } else {
                firstVisibleRow = TranscriptWindow.clamp(first: firstVisibleRow, total: rows.count)
            }
        }
        .onChange(of: sessionId) { _, _ in
            // The view is reused across tabs, so reload the toolbar toggles from
            // the newly-visible session.
            syncTogglesFromSession()
            restoreAttachedFolderIfNeeded()
            recoverSteeringNoteIfIdle()
            watchPaste()
            // Scroll state is per-view, and the view is reused across tabs — so
            // without this, leaving one chat scrolled up opened the next one
            // unpinned at whatever offset the previous conversation's content
            // happened to leave behind.
            applyScroll(.transcriptShown)
            // The binding outlives the scroll view too: a point a fold set in
            // the old conversation would be what the new one attaches to,
            // instead of its initial anchor.
            scrollPosition = ScrollPosition(idType: Never.self, edge: .bottom)
            // Rebuilt here as well so the cut does not depend on whether the
            // messages observer ran first (it runs only when the messages
            // differ, which a fork's do not).
            rows = ChatRowBuilder.rows(from: session?.messages ?? [])
            cutTranscriptWindow()
            // A history walk belongs to ONE conversation. Stale indexes are
            // harmless (ComposerHistory reads a mismatched draft as no walk),
            // but the first ↑ in the newly-visible tab has to mean "the last
            // thing I said HERE".
            composerWalk = .idle
            // Unfolding a long turn belongs to the visit, not to the message:
            // nothing about it is written to disk, so carrying it across
            // conversations would remember it until the next launch and no
            // further, which the reader can rely on in neither direction.
            foldStore.clear()
        }
        .onGeometryChange(for: CGFloat.self) { proxy in
            proxy.size.width
        } action: { columnWidth = $0 }
    }

    /// The input field. No background or border of its own — the composer
    /// container draws those around both rows. NSTextView-backed so a big paste
    /// stays smooth and the mouse wheel scrolls once it grows past the cap.
    /// While this chat answers, the field takes a steering note: Return hands
    /// it to the agent at its next step instead of sending a second turn.
    private var composerPlaceholder: String {
        composerState == .generatingHere ? "Type a note; Return sends it at the next step" : "Ask me anything…"
    }

    private var composerField: some View {
        GrowingTextEditor(text: $inputText,
                          isFocused: $inputFocused,
                          measuredHeight: $composerHeight,
                          isIdle: composerState == .idle,
                          canSteer: true,
                          handle: composer,
                          onMarkedTextChanged: { composerHasMarkedText = $0 },
                          onSend: { sendMessage() },
                          // Escape stops the reply being written. Handled here
                          // rather than as a hidden `.cancelAction` button so
                          // the edit bubble and the approval sheet keep the key
                          // while they are up (ComposerKey.onEscape).
                          onCancel: {
                              switch ComposerKey.onEscape(isGenerating: composerState == .generatingHere) {
                              case .stop: stopGeneration(); return true
                              case .pass: return false
                              }
                          },
                          onArrow: { direction, caretAtStart, caretAtEnd in
                              recallHistory(direction, caretAtStart: caretAtStart, caretAtEnd: caretAtEnd)
                          },
                          onKeyCommand: { handleSlashKey($0) })
            .frame(height: max(ChatMetrics.composerMinHeight, composerHeight))
            .padding(.horizontal, ComposerTextMetrics.fieldHorizontalPadding)
            .disabled(!canAnswer)
            // The placeholder stands in for the first character you type, so it
            // has to sit exactly where that character lands — which is three
            // insets in, not one (`ComposerTextMetrics`). It was a literal 9
            // against a real 14, so the caret overlapped its own placeholder.
            // Escape closes the menu for the text as it stands; the next
            // keystroke is a new query, so it opens again.
            .onChange(of: inputText) { _, _ in
                if slashDismissed { slashDismissed = false }
                slashSelection = 0
            }
            .overlay(alignment: .topLeading) {
                if ComposerKey.showsPlaceholder(inputText, hasMarkedText: composerHasMarkedText) {
                    Text(L10n.text(composerPlaceholder))
                        .font(.app(.body))
                        .foregroundStyle(.secondary)
                        .padding(.leading, ComposerTextMetrics.placeholderLeading)
                        .padding(.top, ComposerTextMetrics.placeholderTop)
                        .allowsHitTesting(false)
                }
            }
    }

    /// What this turn will run with on the left; what it will cost, and Send,
    /// on the right. Its own property because the composer container otherwise
    /// blows the type-checker's budget.
    @ViewBuilder
    private var composerControls: some View {
        HStack(spacing: 6) {
        attachmentMenu

        // Mic — only on models that actually understand audio
        // (Gemma 4 12B). Tap to record, tap again to attach.
        if audioSupported {
            MicButton(recorder: recorder) { toggleRecording() }
                .disabled(server.status != .running || composerState == .generatingHere)
        }

        // Think / Tools / MCP. Icon-only, and here rather than in the window
        // toolbar: they configure the MESSAGE being written, not the window,
        // and their captions were most of the toolbar cluster's width budget.
        thinkToggle
        agentToggle
        mcpToggle

        // The model answering, right of the discs and left of the gauge. It
        // belongs to the MESSAGE — which model writes the reply — the same
        // reason Think/Tools/MCP moved down here, and it has room for the
        // download affordances the toolbar never did.
        ChatModelPill(compact: true)
        // The recovery goes where the problem is DISCOVERED: the pill's dot
        // going grey is the only thing that says the server is down, so the fix
        // sits next to it. Transient by construction (`ChatServerStartControl`
        // resolves to `.hidden` the moment it is up), which is what earns it a
        // slot in a row that is already at its width budget.
        serverStartControl

        Spacer(minLength: 8)

        // Context gauge, immediately left of Send — the control the
        // reading is about. Bounded width (a percentage plus a ring)
        // so it can't push the row around as it changes.
        if showsContextPill {
            ContextPill(stats: contextStats,
                        modelName: server.chatModelInfo?.name,
                        decodeSpeed: lastDecodeSpeed,
                        isLive: composerState == .generatingHere)
                .frame(height: ChatMetrics.composerControlSize)
        }

        // Voice mode, between the context gauge and Send. A toggle: on starts
        // hands-free with this chat's toggles/agent, off ends it. Its own
        // observing view (see `VoiceComposerToggle`) so the tint follows the
        // app-level controller when voice starts from the tray.
        voiceToggle

        Button {
            if composerState == .generatingHere {
                stopGeneration()
            } else {
                sendMessage()
            }
        } label: {
            Image(systemName: composerState == .generatingHere ? "stop.circle.fill" : "arrow.up.circle.fill")
                .font(.system(size: ChatMetrics.composerIconSize))
                .foregroundStyle(composerState == .generatingHere ? .red : .accentColor)
                .frame(width: ChatMetrics.composerControlSize, height: ChatMetrics.composerControlSize)
        }
        .buttonStyle(.plain)
        // Stop is always tappable for the owning chat. Otherwise: Send,
        // disabled when the server is down or when this chat has nothing to
        // send. Another chat's turn blocks nothing — the engine is multi-turn.
        .disabled(!canAnswer
                  || (composerState == .idle
                      && inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                      && pendingImages.isEmpty && pendingDocs.isEmpty && pendingVideos.isEmpty && pendingAudio.isEmpty))
        }
    }

    /// Composer-row voice toggle — see `VoiceComposerToggle` for why it's an
    /// observing child view rather than a Button reading `appState.voice` here.
    /// The chat window's voice button: purple when the model hears you itself (LFM3 Audio, Omni).
    private var voiceToggle: some View {
        VoiceComposerToggle(controller: appState.chatVoice, sessionId: sessionId,
                            disabled: server.status != .running,
                            hears: server.chatModelInfo?.speaks == true) { startVoiceMode() }
        .alert(L10n.text(voiceSetupIssue.map { VoicePreflight.shortMessage(for: $0) } ?? ""),
               isPresented: Binding(get: { voiceSetupIssue != nil }, set: { if !$0 { voiceSetupIssue = nil } }),
               presenting: voiceSetupIssue) { issue in
            Button(L10n.text(VoicePreflight.actionLabel(for: issue))) { appState.fixVoiceSetup(issue) }
                .keyboardShortcut(.defaultAction)
            Button(L10n.text("Cancel"), role: .cancel) {}
        } message: { issue in
            Text(VoicePreflight.detail(for: issue))
        }
    }

    // MARK: - Document Folder (mini RAG)

    /// Pick a folder of mixed documents to index in-memory for this session.
    private func pickDocumentFolder() {
        let panel = OpenPanel.make()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.message = "Choose a folder of documents to ask questions about (txt, md, pdf, json, yaml, csv …)"
        panel.prompt = "Attach"
        AppActivation.beginPanel(panel) { response in
            guard response == .OK, let url = panel.url else { return }
            DispatchQueue.main.async { attachDocumentFolder(url) }
        }
    }

    /// Index a folder for mini-RAG. Shared by the folder picker and paste/drop so
    /// every entry point behaves identically. Embeds on the local server's GPU;
    /// auto-downloads the default encoder model (35 MB, one-time) when none is
    /// available. Server down → lexical-only retrieval. Must run on the main actor.
    private func attachDocumentFolder(_ url: URL) {
        SecurityScopedBookmark.store(url, name: SecurityScopedBookmark.attachedFolderName(sessionId))
        if let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) {
            appState.chatSessions[idx].attachedFolderPath = url.path
        }
        appState.documentIndexes[sessionId]?.cancel()
        let index = DocumentIndex(folderURL: url,
                                  embedderProvider: ServerEmbedding.autoProvider(port: server.port))
        appState.documentIndexes[sessionId] = index
        index.startIndexing()
    }

    /// Rebuild a persisted attached folder's index after a relaunch. The view is
    /// reused across tabs, so this runs on appear AND on every session change;
    /// a session with a live index (or none attached) is a no-op.
    private func restoreAttachedFolderIfNeeded() {
        guard !isExternalBridgeSession,
              appState.documentIndexes[sessionId] == nil,
              let path = session?.attachedFolderPath else { return }
        // Resolve the bookmark first (starts the sandbox grant). A missing or
        // dead bookmark (DMG build, folder relocated) falls back to the raw
        // path — outside the sandbox it is directly accessible anyway.
        let url = SecurityScopedBookmark.startAccessOnce(
            name: SecurityScopedBookmark.attachedFolderName(sessionId))
            ?? URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let index = DocumentIndex(folderURL: url,
                                  embedderProvider: ServerEmbedding.autoProvider(port: server.port))
        appState.documentIndexes[sessionId] = index
        index.startIndexing()
    }

    // MARK: - Paste-to-attach

    /// Cmd+V into the focused chat input: if the clipboard holds an image, PDF,
    /// or folder, attach it and swallow the paste; plain text still pastes. The
    /// monitor keeps the chat it was registered for, so a switch registers anew.
    private func watchPaste() {
        if let pasteMonitor { NSEvent.removeMonitor(pasteMonitor) }
        pasteMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            guard inputFocused,
                  event.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
                  event.charactersIgnoringModifiers == "v"
            else { return event }
            return pasteAttachmentsFromClipboard() ? nil : event
        }
    }

    /// Route the current clipboard to the same pending-attachment lists as the
    /// attach button (image / PDF / audio) and the folder picker (mini-RAG).
    /// Returns true when something was attached, so the caller can swallow the
    /// Cmd+V instead of letting it fall through to the text field.
    private func pasteAttachmentsFromClipboard() -> Bool {
        let pb = NSPasteboard.general
        var handled = false
        // Finder copies (folder / PDF / image file / audio file) arrive as real
        // file URLs — read them directly (NOT loadFileRepresentation) so a pasted
        // folder is indexed in place rather than as a sandboxed temp copy.
        if let urls = pb.readObjects(forClasses: [NSURL.self],
                                     options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            for url in urls where attachFileURL(url) { handled = true }
        }
        if handled { return true }
        // Raw image data (screenshots, copy-image-from-a-browser) — no file URL.
        //
        // Take the pasteboard's PNG when it has one, so a copied PNG is stored
        // byte for byte. What it usually has is TIFF, which is UNCOMPRESSED: a
        // 3000x2000 screenshot is ~24 MB of it, so those bytes are deliberately
        // NOT kept and `AttachmentStore` encodes the image to PNG instead.
        if let image = NSImage(pasteboard: pb) {
            let png = pb.data(forType: .png)
            pendingImages.append(PendingImage(image: image, original: png))
            return true
        }
        return false
    }

    /// Dispatch one file URL to the matching attachment path. Returns false for
    /// unsupported types so the caller leaves the paste alone.
    private func attachFileURL(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else { return false }
        switch PasteFileKind.classify(ext: url.pathExtension, isDirectory: isDir.boolValue, audioSupported: audioSupported, videoSupported: videoSupported) {
        case .folder:
            attachDocumentFolder(url)
        case .pdf:
            if let text = Self.extractPDFText(from: url) {
                pendingDocs.append(PendingTextDoc(name: url.lastPathComponent, text: text, kind: .pdf))
            } else {
                showPDFError(url.lastPathComponent)
            }
        case .text:
            addTextAttachment(url)
        case .audio:
            addAudioAttachment(url)
        case .video:
            addVideoAttachment(url)
        case .image:
            guard let bytes = try? Data(contentsOf: url),
                  let image = NSImage(data: bytes) else { return false }
            pendingImages.append(PendingImage(image: image, original: bytes,
                                              filename: url.lastPathComponent))
        case .unhandled:
            return false
        }
        return true
    }

    // MARK: - Image Helpers

    private func pickAttachment() {
        let panel = OpenPanel.make()
        // Only offer audio/video on models that can use them.
        var types: [UTType] = [.image, .pdf] + TextAttachment.contentTypes
        if videoSupported { types.append(.movie) }
        if audioSupported { types.append(.audio) }
        panel.allowedContentTypes = types
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        AppActivation.beginPanel(panel) { response in
            guard response == .OK else { return }
            for url in panel.urls {
                if url.pathExtension.lowercased() == "pdf" {
                    if let text = Self.extractPDFText(from: url) {
                        attach(ComposerDraft(docs: [PendingTextDoc(name: url.lastPathComponent, text: text, kind: .pdf)]), to: sessionId)
                    } else {
                        showPDFError(url.lastPathComponent)
                    }
                } else if TextAttachment.isTextFile(ext: url.pathExtension) {
                    addTextAttachment(url)
                } else if let utType = UTType(filenameExtension: url.pathExtension), utType.conforms(to: .audio) {
                    addAudioAttachment(url)
                } else if videoSupported, let utType = UTType(filenameExtension: url.pathExtension), utType.conforms(to: .movie) {
                    addVideoAttachment(url)
                } else if let bytes = try? Data(contentsOf: url),
                          let image = NSImage(data: bytes) {
                    attach(ComposerDraft(images: [PendingImage(image: image, original: bytes,
                                                               filename: url.lastPathComponent)]), to: sessionId)
                }
            }
        }
    }

    /// Decode an audio file to 16 kHz mono float32 PCM (off the main thread —
    /// AVFoundation decode can be slow) and add it as a pending attachment.
    private func addAudioAttachment(_ url: URL) {
        let name = url.lastPathComponent
        DispatchQueue.global(qos: .userInitiated).async {
            let pcm = AudioPreprocessor.preprocess(url: url)
            DispatchQueue.main.async {
                if let pcm, pcm.count >= 4 {
                    attach(ComposerDraft(audio: [ChatAudio(name: name, pcm: pcm)]), to: sessionId)
                } else {
                    showAudioError(name)
                }
            }
        }
    }

    private func showAudioError(_ name: String) {
        let alert = NSAlert()
        alert.messageText = L10n.text("Couldn't read audio")
        alert.informativeText = L10n.format("%@ couldn't be decoded. Supported: wav, mp3, m4a, aiff, caf, flac.", name)
        alert.alertStyle = .warning
        alert.runModal()
    }

    /// Extract frames from a video file (off the main thread — AVFoundation
    /// decode can be slow) and add it as a pending attachment.
    private func addVideoAttachment(_ url: URL, name: String? = nil, removeAfter: Bool = false) {
        let name = name ?? url.lastPathComponent
        Task.detached(priority: .userInitiated) {
            let frames = await VideoPreprocessor.extractFrames(url: url)
            if removeAfter { try? FileManager.default.removeItem(at: url) }
            await MainActor.run {
                if let frames, !frames.isEmpty {
                    attach(ComposerDraft(videos: [ChatVideo(name: name, frames: frames)]), to: sessionId)
                } else {
                    showVideoError(name)
                }
            }
        }
    }

    private func showVideoError(_ name: String) {
        let alert = NSAlert()
        alert.messageText = L10n.text("Couldn't read video")
        alert.informativeText = L10n.format("%@ couldn't be decoded.", name)
        alert.alertStyle = .warning
        alert.runModal()
    }

    /// Convert pending audio clips to a ChatAudio array, clearing the list.
    /// Written on SEND like the pictures (`AudioClipFile.stored`).
    private func consumePendingAudio() -> [ChatAudio]? {
        guard !pendingAudio.isEmpty else { return nil }
        let clips = pendingAudio.map { AudioClipFile.stored($0) }
        pendingAudio = []
        return clips
    }

    /// Whether the active model understands audio (Gemma 4 12B unified). Gates
    /// the mic button and audio-file attachment so they only appear where audio
    /// actually does something.
    private var audioSupported: Bool { server.chatModelInfo?.supportsAudio ?? false }

    /// Whether the active model understands video (Qwen3-VL-family checkpoints
    /// declaring `video_token_id`). Gates the video-attach option so it only
    /// appears where the server can actually read it.
    private var videoSupported: Bool { server.chatModelInfo?.supportsVideo ?? false }

    /// Convert pending videos to a ChatVideo array, clearing the list.
    /// Written on SEND like the pictures (`AttachmentStore.storedVideo`).
    private func consumePendingVideos() -> [ChatVideo]? {
        guard !pendingVideos.isEmpty else { return nil }
        let videos = pendingVideos.map { AttachmentStore.storedVideo($0) }
        pendingVideos = []
        return videos
    }

    /// Mic tap handler: start recording (after a permission check), or stop and
    /// turn the captured PCM into a pending audio attachment.
    private func toggleRecording() {
        if recorder.isRecording {
            if let pcm = recorder.stop(), pcm.count >= 4 {
                // The chips print the duration themselves; a name carrying it too read
                // "Recording · 4s · 3.8s" and would land in the filename.
                attach(ComposerDraft(audio: [ChatAudio(name: "Recording", pcm: pcm)]), to: recordingChat ?? sessionId)
            }
            return
        }
        Task {
            let granted = await AudioRecorder.requestPermission()
            guard granted else { showMicPermissionError(); return }
            do {
                recordingChat = sessionId
                try recorder.start()
            } catch {
                showAudioError("the microphone")
            }
        }
    }

    private func showMicPermissionError() {
        let alert = NSAlert()
        alert.messageText = L10n.text("Microphone access needed")
        alert.informativeText = L10n.text("Enable microphone access for MLX-Serve in System Settings → Privacy & Security → Microphone, then try again.")
        alert.alertStyle = .warning
        alert.runModal()
    }

    /// Returns nil if the PDF is unreadable, encrypted, or contains no extractable text
    /// (e.g. scanned-image-only PDFs without an OCR layer).
    static func extractPDFText(from url: URL) -> String? {
        guard let pdf = PDFDocument(url: url),
              let text = pdf.string,
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        return text
    }

    private func showPDFError(_ name: String) {
        let alert = NSAlert()
        alert.messageText = L10n.text("Couldn't read PDF")
        alert.informativeText = L10n.format("%@ is empty, encrypted, or contains only scanned images (no extractable text).", name)
        alert.alertStyle = .warning
        alert.runModal()
    }

    /// The preamble that carries the pending PDFs and text files, clearing the list. "" when nothing is pending.
    private func consumePendingDocsAsText() -> String {
        defer { pendingDocs = [] }
        return PendingTextDoc.preamble(pendingDocs)
    }

    /// Attach a text or source file, or say why it cannot be read as one.
    private func addTextAttachment(_ url: URL) {
        let name = url.lastPathComponent
        if let text = TextAttachment.read(url) {
            attach(ComposerDraft(docs: [PendingTextDoc(name: name, text: text, kind: .text)]), to: sessionId)
            return
        }
        let alert = NSAlert()
        alert.messageText = L10n.text("Couldn't read text file")
        alert.informativeText = L10n.format("%@ is empty, binary, or larger than %@.", name,
                                            ByteCountFormatter.string(fromByteCount: Int64(TextAttachment.maxBytes), countStyle: .file))
        alert.alertStyle = .warning
        alert.runModal()
    }

    /// Write the pending attachments out and hand back the messages' images,
    /// clearing the pending list.
    ///
    /// Written on SEND, not on attach: the preview row lets an attachment be
    /// removed again, and a file per abandoned pick is how a folder fills up
    /// with things no conversation names.
    ///
    /// A failed write is not fatal to the turn. The `ChatImage` keeps its bytes,
    /// so the model still sees the picture and the transcript still draws it —
    /// only the next launch finds no file, and says so.
    private func consumePendingImages() -> [ChatImage]? {
        guard !pendingImages.isEmpty else { return nil }
        let chatImages = pendingImages.compactMap { pending -> ChatImage? in
            var image = ChatImage(data: Data())
            guard let payload = AttachmentStore.payload(for: pending, id: image.id) else { return nil }
            image.data = payload.data
            image.path = AttachmentStore.write(payload.data, named: payload.name)
            return image
        }
        pendingImages = []
        return chatImages.isEmpty ? nil : chatImages
    }

    // MARK: - Helpers

    /// Route one event through the decision core and carry out whatever it asks
    /// for. The ONLY place in this view that moves the transcript.
    private func applyScroll(_ event: ChatScrollEvent) {
        switch scrollModel.apply(event) {
        case .none:
            break
        case .toBottom(let animated):
            if case .geometryChanged = event {
                // `onScrollGeometryChange` delivers its action INSIDE the
                // window's layout flush, and `scrollPosition` is @State —
                // writing it there re-enters layout while AppKit is mid-flush.
                // Under a streaming re-layout storm (code block re-highlights,
                // then markdown re-measures) that loop is the #136 beachball,
                // and the write that lands at the wrong point in the flush is
                // the uncaught NSException crash (live crash log 2026-08-09:
                // StoredLocationBase.beginUpdate → setNeedsUpdateConstraints →
                // _crashOnException). One runloop turn later is outside the
                // flush, and coalesces the storm to one correction per turn.
                DispatchQueue.main.async { performScroll(animated: animated) }
            } else {
                // Button taps and sends run from event handling, not layout —
                // they stay synchronous so the jump lands with the click.
                performScroll(animated: animated)
            }
        case .toOffset(let y):
            // From a geometry callback, so out of the layout flush (#136).
            DispatchQueue.main.async {
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) { scrollPosition.scrollTo(y: y) }
            }
        }
    }

    private func performScroll(animated: Bool) {
        if animated {
            // A discrete jump the user asked for (their own message, the
            // button) — the movement is the feedback that it landed.
            withAnimation(.easeOut(duration: 0.2)) {
                scrollPosition.scrollTo(edge: .bottom)
            }
        } else {
            // Following the stream is a direct offset set, explicitly
            // unanimated: this used to run a 0.15s `withAnimation` per
            // STREAMED TOKEN, so dozens of animations a second each started
            // over the top of the one still running. That is the stutter,
            // and it got worse the longer the transcript grew.
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                scrollPosition.scrollTo(edge: .bottom)
            }
        }
    }

    /// Above the first laid-out row of a long conversation.
    private var showEarlierButton: some View {
        Button {
            revealEarlierRows()
        } label: {
            Group {
                if isRevealingEarlier {
                    ProgressView().controlSize(.mini)
                } else {
                    Text("Show earlier messages")
                }
            }
            .font(.app(.caption).weight(.medium))
            .foregroundStyle(.secondary)
            .frame(height: 22)
            .padding(.horizontal, 12)
            .background(Color.secondary.opacity(0.15), in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .frame(maxWidth: .infinity)
        .padding(.bottom, 4)
    }

    /// A delete shortens the transcript at or above the control that asked for
    /// it, so it rides the resize bracket a fold uses.
    private func deleteKeepingPlace(_ change: @escaping () -> Void) {
        applyScroll(.rowWillResize)
        change()
        DispatchQueue.main.async { DispatchQueue.main.async { applyScroll(.rowDidResize) } }
    }

    private func deleteTurn(endingAt id: UUID) {
        deleteKeepingPlace { appState.deleteTurn(in: sessionId, endingAt: id) }
    }

    private func cutTranscriptWindow() {
        windowSession = sessionId
        firstVisibleRow = TranscriptWindow.firstRow(total: rows.count)
    }

    /// The rows appear ABOVE what the reader is looking at, so the transcript
    /// holds their place through it (the same bracket a fold uses), and the
    /// button answers the click before the layout that makes it slow starts.
    private func revealEarlierRows() {
        isRevealingEarlier = true
        applyScroll(.rowWillResize)
        DispatchQueue.main.async {
            firstVisibleRow = 0
            DispatchQueue.main.async {
                DispatchQueue.main.async {
                    applyScroll(.rowDidResize)
                    isRevealingEarlier = false
                }
            }
        }
    }

    /// Shown only while auto-follow is off — its absence is how the transcript
    /// says it is already following.
    private var jumpToLatestButton: some View {
        Button { applyScroll(.jumpTapped) } label: {
            Image(systemName: "arrow.down")
                .font(.app(.callout, weight: .semibold))
                .foregroundStyle(.primary)
                .frame(width: 28, height: 28)
                .glassEffect(.regular.interactive(), in: .circle)
        }
        .buttonStyle(.plain)
        .help("Jump to the latest message")
        .padding(.bottom, 12)
    }


    /// Latest context usage from the most recent assistant message with token
    /// data — the prompt size + the reply's length of the last completed turn.
    private var contextUsage: (promptTokens: Int, completionTokens: Int, contextLength: Int)? {
        guard let messages = session?.messages else { return nil }
        if let last = messages.last(where: { $0.promptTokens != nil && $0.promptTokens! > 0 }) {
            let ctxLen = AgentEngine.effectiveContextLength(
                appContextSize: appState.contextSize,
                modelContextLength: server.chatModelInfo?.contextLength
            )
            return (promptTokens: last.promptTokens!, completionTokens: last.completionTokens ?? 0, contextLength: ctxLen)
        }
        return nil
    }

    /// Pages a web search backed this reply with. Only computed for a finished
    /// assistant reply — tool-call summaries and user turns have no provenance
    /// to show, and the walk is bounded by the previous user message so this
    /// stays cheap per row.
    private func sourcesFor(_ message: ChatMessage) -> [WebSource] {
        guard message.role == .assistant, !message.isAgentSummary, !message.isStreaming,
              let messages = session?.messages else { return [] }
        return WebSourceExtractor.sources(forMessageId: message.id, in: messages)
    }

    /// The context-overflow notice from the turn that just ended, if that's how
    /// it ended. Scoped to the LAST message on purpose: an overflow the user has
    /// since worked around (shorter prompt, tools off) must stop colouring the
    /// pill red, or the gauge keeps reporting a failure that no longer applies.
    private var lastOverflowNotice: ChatErrorNotice? {
        guard let notice = session?.messages.last?.errorNotice,
              notice.kind == .contextOverflow else { return nil }
        return notice
    }

    /// Reading behind the composer's context pill.
    private var contextStats: ContextWindowStats {
        let usage = contextUsage
        return ContextWindowStats.make(
            promptTokens: usage?.promptTokens ?? 0,
            completionTokens: usage?.completionTokens ?? 0,
            liveTokens: composerState == .generatingHere ? chatEngine.liveCompletionTokens(for: sessionId) : 0,
            contextLength: usage?.contextLength
                ?? AgentEngine.effectiveContextLength(appContextSize: appState.contextSize,
                                                      modelContextLength: server.chatModelInfo?.contextLength),
            overflow: lastOverflowNotice)
    }

    /// Decode speed of the most recent reply that was actually timed.
    private var lastDecodeSpeed: Double? {
        session?.messages.last { ($0.tokensPerSecond ?? 0) > 0 }?.tokensPerSecond
    }

    /// Hidden until there's something true to report — a pill reading 0.0%
    /// before the first reply is noise, not information.
    private var showsContextPill: Bool {
        contextUsage != nil || composerState == .generatingHere || lastOverflowNotice != nil
    }

    private var workingDirectoryBinding: Binding<String?> {
        Binding(
            get: { appState.chatSessions.first { $0.id == sessionId }?.workingDirectory },
            set: { newValue in
                if let idx = appState.chatSessions.firstIndex(where: { $0.id == sessionId }) {
                    appState.chatSessions[idx].workingDirectory = newValue
                    // Persist the panel's grant: without a security-scoped
                    // bookmark, a folder outside the container is unreachable
                    // after relaunch under the App Sandbox. Resolved at the
                    // agent-turn seam (ChatTurnEngine.runAgentTurn).
                    let slot = SecurityScopedBookmark.workingFolderName(sessionId)
                    if let dir = newValue {
                        appState.agentMemory.recordDirectory(dir)
                        SecurityScopedBookmark.store(URL(fileURLWithPath: dir), name: slot)
                    } else {
                        SecurityScopedBookmark.clear(name: slot)
                    }
                    // No eager remount: /workspace stays the Settings default
                    // (pi/hermes live there). This chat's folder is hot-mounted
                    // at /projects/<slug> the first time a tool runs — no VM
                    // reboot, so live CLI sessions are never torn down. Only a
                    // Settings default change remounts /workspace.
                }
            }
        )
    }

    // MARK: - Voice Mode

    /// Start hands-free voice from the composer toggle. The controller is
    /// app-level; the toggle already ended any voice running elsewhere (the
    /// "move it here" click), so by the time this runs the mic is free. The
    /// orb renders inline in the BOUND session's tab — nothing to "present".
    private func startVoiceMode() {
        let voice = appState.chatVoice
        guard !voice.isActive else { return }
        // Talk in this tab: each turn takes its toggles and agent then (the tray's pick stays the tray's).
        Task {
            // A missing prerequisite (the mic, the speech model) asks for its fix here, where Voice was turned on.
            if !(await voice.begin(session: sessionId)) { voiceSetupIssue = voice.setupIssue }
        }
    }

    // MARK: - Send Message

    /// Thin wrapper: build the turn config from the toolbar @State, consume the
    /// input draft + attachments (View-owned UI state), and hand the turn to the
    /// shared `ChatTurnEngine`. The engine routes to plain chat or the agent loop
    /// based on `config.agentMode || config.mcpMode` — there is no separate
    /// agent send path here anymore. Voice turns go straight through the
    /// controller and never touch this method.
    private func sendMessage() {
        // Telegram bridge sessions are read-only mirrors on the Mac — never inject
        // a Mac-typed turn (the composer is already replaced by a view-only bar;
        // this is belt-and-suspenders for any other trigger path).
        if session?.isExternalBridge == true { return }

        // A busy chat takes the text as a steering note for the agent's next
        // step (`SteeringNotes`); the row above the composer shows it until
        // it fires.
        if composerState == .generatingHere {
            queueSteeringNote()
            return
        }

        // Pre-send nudge: if the message looks like it needs a mode that's off,
        // confirm first (unless this chat already declined that suggestion). The
        // dialog's buttons call proceedSend(); nothing is consumed until then.
        let trimmed = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        if canAnswer, !trimmed.isEmpty,
           let prompt = detectIntentPrompt(for: trimmed) {
            pendingIntentPrompt = prompt
            return
        }
        // Sending ends any history walk: the composer is about to empty for a
        // different reason, and a live walk would make the next ↑ resume from
        // wherever the last one left off rather than from what was just sent.
        composerWalk = .idle
        proceedSend()
    }

    // MARK: - Drafts

    private func stashDraft() {
        guard let id = draftChat else { return }
        // Ahead of the guard: a composition left live would commit into the next draft.
        let text = composer.commitComposition() ?? inputText
        inputText = text
        // A chat that was just deleted takes its draft with it.
        guard appState.chatSessions.contains(where: { $0.id == id }) else { return }
        appState.composerDrafts.stash(ComposerDraft(text: text, images: pendingImages, docs: pendingDocs,
                                                    videos: pendingVideos, audio: pendingAudio), for: id)
    }

    private func restoreDraft() {
        draftChat = sessionId
        // Bindings, not `self`: this outlives the view, and holding its recorder would leave the microphone on.
        appState.composerDrafts.onScreen = { [draftChat = $draftChat, images = $pendingImages, docs = $pendingDocs,
                                              videos = $pendingVideos, audio = $pendingAudio] items, chat in
            guard chat == draftChat.wrappedValue else { return false }
            images.wrappedValue += items.images
            docs.wrappedValue += items.docs
            videos.wrappedValue += items.videos
            audio.wrappedValue += items.audio
            return true
        }
        let draft = appState.composerDrafts.draft(for: sessionId)
        inputText = draft.text
        composer.swapDraft(to: draft.text)
        pendingImages = draft.images
        pendingDocs = draft.docs
        pendingVideos = draft.videos
        pendingAudio = draft.audio
    }

    /// For anything that finishes loading later: the chat on screen may have changed by then.
    private func attach(_ items: ComposerDraft, to chat: UUID) {
        guard appState.chatSessions.contains(where: { $0.id == chat }) else { return }
        appState.composerDrafts.attach(items, to: chat)
    }

    // MARK: - Steering notes

    private var steeringNote: String? { chatEngine.steering.note(for: sessionId) }

    private func queueSteeringNote() {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        chatEngine.setSteeringNote(text, for: sessionId)
        inputText = ""
        stashDraft()
        composerWalk = .idle
    }

    /// Pausing takes the note back into the composer, ahead of whatever is
    /// typed there, so nothing fires while it is being rewritten; Return
    /// queues it again.
    private func pauseSteeringNote() {
        chatEngine.pauseSteeringNote(for: sessionId)
        restoreSteeringNote()
        inputFocused = true
    }

    private func restoreSteeringNote() {
        // Off screen it waits in the engine: coming back reloads the draft over this field.
        guard draftChat == sessionId else { return }
        guard let draft = chatEngine.restoreSteeringNote(
            for: sessionId, into: inputText, hasMarkedText: composerHasMarkedText) else { return }
        inputText = draft
    }

    /// A note whose turn ended while this chat was in another tab: nobody
    /// watched the state flip, so it is recovered on the way in.
    private func recoverSteeringNoteIfIdle() {
        if composerState == .idle { pauseSteeringNote() }
        else { restoreSteeringNote() }
    }

    /// Names of MCP servers the user currently has enabled (disabled != true).
    private func enabledMCPServerNames() -> [String] {
        var out: [String] = []
        for (id, entry) in mcpManager.config.mcpServers where entry.disabled != true {
            out.append(id)
        }
        return out
    }

    /// Decide whether to nudge before sending. The RULE is pure
    /// (`ComposerIntent.nudge` — MCP over Agent, never a mode that is on, locked
    /// by the tab's agent, or already declined here, and nothing at all when the
    /// user has set tools to opt-in); this only gathers what it reads.
    private func detectIntentPrompt(for text: String) -> IntentPrompt? {
        let toggles = toolbarToggles
        return ComposerIntent.nudge(
            for: text,
            onlyToolsWhenAsked: appState.serverOptions.toolsOnlyWhenAsked,
            toolsOn: isAgentMode, toolsLocked: toggles.toolsLockedBy != nil,
            mcpOn: mcpMode, mcpLocked: toggles.mcpLockedBy != nil,
            enabledServers: enabledMCPServerNames(),
            suppressed: intentSuppress, sessionId: sessionId)
    }

    /// Enable the mode the nudge suggested.
    private func enableForPrompt(_ prompt: IntentPrompt) {
        switch prompt {
        case .agent:
            isAgentMode = true
        case .mcp:
            mcpMode = true
        }
    }

    private func proceedSend() {
        var text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachedImages = consumePendingImages()
        let attachedVideos = consumePendingVideos()
        let attachedAudio = consumePendingAudio()
        let pdfText = consumePendingDocsAsText()
        guard !text.isEmpty || attachedImages != nil || attachedVideos != nil || attachedAudio != nil || !pdfText.isEmpty,
              composerState != .generatingHere, canAnswer else { return }
        // What this message goes out with is what the next new chat starts
        // with. An agent's chat sets its own switches, so it is not recorded.
        if session?.agentId == nil {
            NewChatToggles(tools: isAgentMode, thinking: enableThinking,
                           reasoningEffort: reasoningEffort, mcp: mcpMode).record()
        }
        inputText = ""
        appState.composerDrafts.forget([sessionId])
        if !pdfText.isEmpty {
            text = text.isEmpty ? pdfText : pdfText + "\n\n" + text
        }

        chatEngine.runTurn(sessionId: sessionId, userText: text,
                           images: attachedImages, videos: attachedVideos, audio: attachedAudio,
                           config: buildTurnConfig(),
                           approval: chatEngine.approvals.gate(for: sessionId))
        // Your own message always wins: sending from halfway up the history used
        // to leave you exactly there, because auto-follow was off and nothing
        // else scrolled.
        applyScroll(.userSentMessage)
    }

    /// The toolbar toggles are this surface's DEFAULTS; the tab's agent (if
    /// any) overrides what it declared. One builder, so no field is read from
    /// a global here — see ChatTurnEngine.TurnConfig. Shared by send, Cmd+R
    /// regenerate, and edit-and-resend so all three run under identical
    /// settings.
    private func buildTurnConfig() -> ChatTurnEngine.TurnConfig {
        let resolved = appState.resolvedAgentSettings(
            agentId: session?.agentId,
            toolsEnabled: isAgentMode,
            mcpEnabled: mcpMode,
            thinkingEnabled: enableThinking,
            autoApprove: false,
            workingDirectory: session?.workingDirectory,
            disabledTools: ChatSession.disabledToolKinds(session?.disabledTools ?? []),
            reasoningEffort: reasoningEffort)
        return ChatTurnEngine.TurnConfig.from(
            resolved, documentIndex: appState.documentIndexes[sessionId])
    }

    /// Whether this chat can answer at all — every composer gate asks this.
    private var canAnswer: Bool { server.status == .running }

    /// Cmd+R — regenerate the last reply. Mirrors the footer's Regenerate
    /// button; both funnel through `ChatTurnEngine.regenerate`, which drops
    /// the last user turn and resubmits it fresh.
    private var canRegenerate: Bool {
        canAnswer && composerState != .generatingHere
            && session?.isExternalBridge != true
            && (session?.messages.contains { $0.role == .user } ?? false)
    }

    /// Whether the reply at the end of this transcript can be finished off.
    private var canContinue: Bool {
        ContinueReply.isEligible(session?.messages ?? [],
                                 serverRunning: server.status == .running,
                                 busy: composerState != .idle)
    }

    /// Hand the last reply back to the model to finish. Same turn config as a
    /// send, so the continuation runs under the settings that produced it.
    private func continueReply() {
        guard canContinue else { return }
        chatEngine.continueReply(sessionId: sessionId, config: buildTurnConfig())
        // The text lands at the END of a reply already on screen, so follow it
        // down the same way a fresh send does.
        applyScroll(.userSentMessage)
    }

    /// ↑ / ↓ in the composer: bring back an earlier message of your own.
    ///
    /// The rule is `ComposerHistory`, which decides from the draft, the caret
    /// position and where the walk currently sits — everything here does is
    /// feed it this chat's history and write the answer back. Returning false
    /// hands the key to AppKit, which is what makes the arrows still move the
    /// caret inside a draft.
    private func recallHistory(_ direction: ComposerHistory.Direction,
                               caretAtStart: Bool, caretAtEnd: Bool) -> Bool {
        // A waiting steering note is the newest thing said and not yet sent:
        // ↑ on an empty draft takes it back first, exactly as Pause does.
        if direction == .up, chatEngine.steering.composerNote(for: sessionId) != nil,
           inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            pauseSteeringNote()
            return true
        }
        let entries = ComposerHistory.entries(session?.messages ?? [])
        let action = direction == .up
            ? ComposerHistory.up(draft: inputText, caretAtStart: caretAtStart,
                                 walk: composerWalk, entries: entries)
            : ComposerHistory.down(draft: inputText, caretAtEnd: caretAtEnd,
                                   walk: composerWalk, entries: entries)
        switch action {
        case .pass:
            return false
        case .recall(let text, let walk):
            inputText = text
            composerWalk = walk
            return true
        }
    }

    /// Stop this chat's turn. The ONE call both the composer's stop disc and
    /// Escape make — per-session, because other tabs may be generating and
    /// neither control may reach across.
    private func stopGeneration() {
        chatEngine.stop(sessionId: sessionId)
    }

    private func regenerateLastResponse() {
        guard canRegenerate else { return }
        chatEngine.regenerate(sessionId: sessionId, config: buildTurnConfig(),
                               approval: chatEngine.approvals.gate(for: sessionId))
        // Same rule as a fresh send: the reply you just asked for is the thing
        // to be looking at, wherever in the history the request came from.
        applyScroll(.userSentMessage)
    }

    /// Edit a past user message in place, then resend it: everything from
    /// that message onward (its old reply, any tool chain) is dropped and the
    /// edited text runs as a brand-new turn — the standard "edit and resend"
    /// behaviour rather than silently rewriting history the model already
    /// answered.
    private func editAndResend(messageId: UUID, newText: String) {
        let trimmed = newText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let msgs = session?.messages,
              let idx = msgs.firstIndex(where: { $0.id == messageId })
        else { return }
        let images = msgs[idx].images
        let videos = msgs[idx].videos
        let audio = msgs[idx].audio
        appState.truncateMessages(in: sessionId, keepingFirst: idx)
        chatEngine.runTurn(sessionId: sessionId, userText: trimmed,
                           images: images, videos: videos, audio: audio,
                           config: buildTurnConfig(),
                           approval: chatEngine.approvals.gate(for: sessionId))
        // An edit is started from wherever that message sits, which is by
        // definition not the bottom — follow the resend down to it.
        applyScroll(.userSentMessage)
    }
}

// MARK: - Context Monitor

/// What the chat considers "occupied context".
enum ContextMonitor {
    /// Total context occupied right now: the last completed turn (prompt + its
    /// reply) plus the in-flight reply's running count. Pure → ContextMonitorTests.
    static func usedTokens(promptTokens: Int, completionTokens: Int, liveTokens: Int) -> Int {
        promptTokens + completionTokens + liveTokens
    }
}

// MARK: - Generating Indicator

/// Animated indicator shown while the model is generating, with live GPU and memory stats.
struct GeneratingIndicator: View {
    @State private var gpuPercent: Int = 0
    @State private var memPercent: Int = 0
    @State private var whimsy: String = Self.randomWhimsy()
    @State private var timer: Timer?
    @State private var startDate = Date()

    var body: some View {
        // The rings spin in Core Animation, not a per-frame SwiftUI timeline:
        // a timeline re-renders this window's whole hosting view every frame.
        HStack(spacing: 8) {
            ActivityRings(outer: max(0.1, Double(gpuPercent) / 100.0),
                          inner: max(0.1, Double(memPercent) / 100.0),
                          outerColor: gpuNSColor, innerColor: memNSColor)
                .frame(width: 20, height: 20)

            // Stats + whimsy
            Text(L10n.format("GPU %lld%%", gpuPercent))
                .foregroundStyle(gpuColor)
            Text("·")
                .foregroundStyle(.tertiary)
            Text(L10n.format("Mem %lld%%", memPercent))
                .foregroundStyle(memColor)
            Text("·")
                .foregroundStyle(.tertiary)
            Text(L10n.text(whimsy))
                .foregroundStyle(.secondary)
                .transition(.opacity)
            Text("·")
                .foregroundStyle(.tertiary)
            TimelineView(.periodic(from: startDate, by: 1)) { context in
                Text(Self.formatElapsed(context.date.timeIntervalSince(startDate)))
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }
        }
        .font(.app(.caption2, weight: .medium, design: .monospaced))
        .onAppear {
            startDate = Date()
            pollMetrics()
            timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in
                pollMetrics()
            }
        }
        .onDisappear {
            timer?.invalidate()
            timer = nil
        }
    }

    private var gpuColor: Color { Color(nsColor: gpuNSColor) }
    private var memColor: Color { Color(nsColor: memNSColor) }

    private var gpuNSColor: NSColor {
        if gpuPercent > 80 { return .systemOrange }
        if gpuPercent > 50 { return .systemGreen }
        return .systemBlue
    }

    private var memNSColor: NSColor {
        if memPercent > 85 { return .systemRed }
        if memPercent > 70 { return .systemOrange }
        return .secondaryLabelColor
    }

    private func pollMetrics() {
        gpuPercent = Int(SystemMetrics.gpuUtilization())
        memPercent = Int(SystemMetrics.memoryPressure())
        // Rotate whimsy every ~3 seconds
        if Int(Date().timeIntervalSince(startDate)) % 3 == 0 {
            withAnimation(.easeInOut(duration: 0.3)) {
                whimsy = Self.randomWhimsy()
            }
        }
    }

    /// The "Thinking…" line's word, looked up at the render site. Internal so
    /// the coverage test can hold every one of them to a catalog entry.
    static let whimsies = [
        "marinating", "boondoggling", "razzle-dazzling", "percolating",
        "simmering", "noodling", "cogitating", "ruminating",
        "brainstorming", "daydreaming", "scheming", "concocting",
        "fermenting", "hatching", "brewing", "stewing",
        "tinkering", "finagling", "wrangling", "bamboozling",
        "gallivanting", "meandering", "pondering", "mulling",
        "churning", "synthesizing", "vibing", "manifesting",
        "jazz-handing", "shimmer-thinking", "pixel-wrangling",
        "quantum-leaping", "brain-tickling", "thought-juggling",
    ]

    private static func randomWhimsy() -> String {
        whimsies.randomElement() ?? "thinking"
    }

    /// Compact elapsed-time format: "0s", "9s", "59s", "1m04s", "12m08s",
    /// "1h02m". Designed to read at 10pt monospaced without ever changing
    /// width by more than one glyph as the timer ticks.
    private static func formatElapsed(_ seconds: Double) -> String {
        let total = max(0, Int(seconds))
        if total < 60 { return "\(total)s" }
        if total < 3600 {
            let m = total / 60, s = total % 60
            return String(format: "%dm%02ds", m, s)
        }
        let h = total / 3600, m = (total % 3600) / 60
        return String(format: "%dh%02dm", h, m)
    }
}

/// Two counter-rotating arcs and a pulsing dot, animated by the render server.
private struct ActivityRings: NSViewRepresentable {
    let outer: Double
    let inner: Double
    let outerColor: NSColor
    let innerColor: NSColor

    func makeNSView(context: Context) -> RingsView { RingsView() }

    func updateNSView(_ view: RingsView, context: Context) {
        view.set(outer: outer, inner: inner, outerColor: outerColor, innerColor: innerColor)
    }

    final class RingsView: NSView {
        private let outerRing = CAShapeLayer()
        private let innerRing = CAShapeLayer()
        private let dot = CALayer()

        override init(frame: NSRect) {
            super.init(frame: frame)
            wantsLayer = true
            for ring in [outerRing, innerRing] {
                ring.fillColor = nil
                ring.lineWidth = 2
                ring.lineCap = .round
                layer?.addSublayer(ring)
            }
            dot.cornerRadius = 1.5
            layer?.addSublayer(dot)
        }

        required init?(coder: NSCoder) { fatalError("not used") }

        func set(outer: Double, inner: Double, outerColor: NSColor, innerColor: NSColor) {
            effectiveAppearance.performAsCurrentDrawingAppearance {
                outerRing.strokeColor = outerColor.cgColor
                innerRing.strokeColor = innerColor.cgColor
                dot.backgroundColor = outerColor.cgColor
            }
            outerRing.strokeEnd = outer
            innerRing.strokeEnd = inner
        }

        override func layout() {
            super.layout()
            place(outerRing, diameter: 18)
            place(innerRing, diameter: 10)
            dot.bounds = CGRect(x: 0, y: 0, width: 3, height: 3)
            dot.position = CGPoint(x: bounds.midX, y: bounds.midY)
        }

        private func place(_ ring: CAShapeLayer, diameter: CGFloat) {
            ring.bounds = CGRect(x: 0, y: 0, width: diameter, height: diameter)
            ring.position = CGPoint(x: bounds.midX, y: bounds.midY)
            ring.path = CGPath(ellipseIn: ring.bounds, transform: nil)
        }

        /// A layer drops its animations when it leaves a window.
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            guard window != nil else { return }
            spin(outerRing, degreesPerSecond: -120)
            spin(innerRing, degreesPerSecond: 168)
            let pulse = CABasicAnimation(keyPath: "transform.scale")
            pulse.fromValue = 0.7
            pulse.toValue = 1.3
            pulse.duration = 0.8
            pulse.autoreverses = true
            pulse.repeatCount = .infinity
            dot.add(pulse, forKey: "pulse")
        }

        private func spin(_ ring: CALayer, degreesPerSecond: Double) {
            let spin = CABasicAnimation(keyPath: "transform.rotation.z")
            spin.fromValue = 0
            spin.toValue = 2 * Double.pi * (degreesPerSecond < 0 ? -1 : 1)
            spin.duration = 360 / abs(degreesPerSecond)
            spin.repeatCount = .infinity
            ring.add(spin, forKey: "spin")
        }
    }
}

// `SystemMetrics` (GPU utilization, memory pressure, and the libproc/Mach
// replacements for lsof/ps/vm_stat) lives in Services/SystemMetrics.swift.

// MARK: - Message Bubble

/// Attaches double-click-to-edit, or attaches NOTHING at all.
///
/// A `nil` action must leave the view untouched rather than install a gesture
/// that does nothing: this one is `highPriorityGesture`, so merely EXISTING is
/// enough to beat `textSelection`'s own double-click-to-select-word. A
/// no-op-inside-the-closure version therefore reads as "double-click stopped
/// selecting words" on exactly the messages nobody can edit.
private struct DoubleClickToEdit: ViewModifier {
    let action: (() -> Void)?

    @ViewBuilder
    func body(content: Content) -> some View {
        if let action {
            content.highPriorityGesture(TapGesture(count: 2).onEnded { _ in action() })
        } else {
            content
        }
    }
}

/// A growing text as its lines, so a view per line leaves all but the last
/// untouched by a streamed batch. A blank line keeps its height as a space.
enum StreamingLines {
    static func split(_ text: String) -> [String] {
        text.split(separator: "\n", omittingEmptySubsequences: false)
            .map { $0.isEmpty ? " " : String($0) }
    }
}

/// A streamed batch rebuilds the transcript; a row whose inputs did not change
/// skips its body. The callbacks are compared by PRESENCE: each one only
/// routes to the session by id, and which ones a row carries is what changes
/// what it draws.
extension MessageBubble: Equatable {
    static func == (a: MessageBubble, b: MessageBubble) -> Bool {
        a.message == b.message && a.sources == b.sources && a.liveTokens == b.liveTokens
            && (a.onDelete == nil) == (b.onDelete == nil)
            && (a.onEdit == nil) == (b.onEdit == nil)
            && (a.onRegenerate == nil) == (b.onRegenerate == nil)
            && (a.onContinue == nil) == (b.onContinue == nil)
            && (a.onSelectRevision == nil) == (b.onSelectRevision == nil)
            && (a.onFork == nil) == (b.onFork == nil)
    }
}

struct MessageBubble: View {
    let message: ChatMessage
    /// Pages a web search backed this reply with. Empty for every reply that
    /// didn't search, which is the normal case — the chip only exists when
    /// there is provenance to show.
    var sources: [WebSource] = []
    /// Tokens this reply has streamed so far; 0 once it is finished.
    var liveTokens: Int = 0
    /// Opens Settings at the context control, for the overflow card's button.
    /// Defaults to a no-op so surfaces that only DISPLAY a transcript (the task
    /// run viewer) don't have to route an action they have no window for.
    var onIncreaseContext: () -> Void = {}
    /// Removes this message from the conversation. nil on read-only surfaces —
    /// a task run's transcript is a record, so it has no delete affordance
    /// rather than one that silently does nothing.
    var onDelete: (() -> Void)?
    /// Edit this (user) message's text and resend it, dropping everything
    /// that followed. nil for assistant messages and read-only surfaces —
    /// same reasoning as `onDelete`.
    var onEdit: ((String) -> Void)?
    /// Regenerate this reply. Only ever set on the LAST assistant message —
    /// the caller decides that, so the bubble itself doesn't need to know its
    /// position in the transcript.
    var onRegenerate: (() -> Void)?
    /// Hand this reply back to the model to finish. Present only on the last
    /// message, and only when it is continuable (`ContinueReply.isEligible`).
    var onContinue: (() -> Void)?
    /// Show a different generated version of this reply.
    var onSelectRevision: ((Int) -> Void)?
    /// Branch the conversation here: everything up to this message becomes a
    /// new chat and this one is left alone. nil when there would be nothing to
    /// fork (`ChatFork.isForkable`) or on a read-only surface.
    var onFork: (() -> Void)?
    /// Bracket a change that makes this row shorter (a fold, a thinking block
    /// closing, an edit field replacing the bubble), so the transcript can
    /// hold the reader's place through it. nil where there is no scroll view.
    var onWillResize: (() -> Void)?
    var onDidResize: (() -> Void)?
    /// Survives a transcript rebuild; see `FoldStore`.
    var foldStore: FoldStore?
    /// Hover over the whole row reveals the user turn's action row; the
    /// buttons themselves start invisible.
    @State private var isHovered = false
    /// Explicit so the accordion HEADER can drive it, not just the chevron.
    @State private var thinkingExpanded = false
    /// Unfolding a long turn is an act of reading, and it belongs to the row
    /// for the same reason the accordion above does: writing it into the
    /// transcript's own state re-evaluates every row in the conversation, and
    /// a fold has to feel like a click, not like a page load.
    @State private var longTurnExpanded = false
    /// Between the click and the layout it asks for. Laying out a long `Text`
    /// takes this thread for up to hundreds of milliseconds, so the control
    /// answers the click before that starts.
    @State private var isFolding = false
    @State private var isEditing = false
    @State private var editDraft = ""
    /// The edit field is the composer's field (`GrowingTextEditor`), so it
    /// needs the composer's two bindings: where the caret is, and how tall the
    /// text has grown.
    @State private var editFocused = false
    @State private var editHeight: CGFloat = 0

    var body: some View {
        // A failure notice is not model output: it renders as its own card
        // across the column, never inside an assistant bubble.
        if let notice = message.errorNotice {
            ChatErrorCard(notice: notice, onIncreaseContext: onIncreaseContext)
        } else {
            messageBody
        }
    }

    private var isThinkingNow: Bool {
        message.isStreaming && message.content.isEmpty
    }

    /// Hand-built, not a `DisclosureGroup`: that pins its chevron to the
    /// leading edge and hit-tests only the chevron.
    @ViewBuilder
    private var thinkingBlock: some View {
        if let reasoning = message.reasoningContent, !reasoning.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Button {
                    if thinkingExpanded {
                        resize { thinkingExpanded = false }
                    } else {
                        withAnimation(.easeInOut(duration: 0.15)) { thinkingExpanded = true }
                    }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "brain")
                            .symbolEffect(.pulse, isActive: isThinkingNow)
                        Text(verbatim: isThinkingNow
                             ? ThinkingDuration.liveLabel(tokens: liveTokens)
                             : L10n.text(ThinkingDuration.label(seconds: message.thinkingSeconds)))
                            .monospacedDigit()
                        Spacer(minLength: 8)
                        Image(systemName: "chevron.right")
                            .rotationEffect(.degrees(thinkingExpanded ? 90 : 0))
                    }
                    .font(.app(.caption2).weight(.medium))
                    .foregroundStyle(.secondary)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                if thinkingExpanded {
                    // Model text is never localized. While the thought grows it
                    // is one Text per LINE: a single Text is re-measured whole,
                    // several times per streamed batch, by the window's size
                    // pass. Selection waits until it has stopped growing.
                    Group {
                        if isThinkingNow {
                            VStack(alignment: .leading, spacing: 0) {
                                ForEach(Array(StreamingLines.split(reasoning).enumerated()),
                                        id: \.offset) { _, line in
                                    Text(verbatim: line)
                                }
                            }
                        } else {
                            Text(verbatim: reasoning).textSelection(.enabled)
                        }
                    }
                    .font(.app(.caption))
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            // Collapsed = one line of type at the column edge, no container.
            .padding(.horizontal, thinkingExpanded ? ChatMetrics.bubblePaddingH : 0)
            .padding(.vertical, thinkingExpanded ? ChatMetrics.bubblePaddingV : 0)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(thinkingExpanded ? AnyShapeStyle(.quaternary.opacity(0.5))
                                         : AnyShapeStyle(Color.clear))
            .clipShape(RoundedRectangle(cornerRadius: 8))
        }
    }

    private var messageBody: some View {
        HStack(alignment: .top, spacing: 10) {
            if message.role == .user { Spacer(minLength: 60) }

            VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 4) {
                thinkingBlock

                // Attached images. Double-click opens the full image in Preview.
                //
                // A message carrying an image REF draws from its file instead
                // (ChatMediaAttachmentView). Generated images stopped shipping
                // bytes, but a history written before that still has both, and
                // drawing both would show the same picture twice. The ref wins:
                // it is the original the generator wrote, not a re-encode.
                if let images = message.images, !images.isEmpty,
                   message.media?.contains(where: { $0.kind == .image }) != true {
                    AttachmentFlowLayout(spacing: ChatMetrics.attachmentSpacing) {
                        ForEach(images) { img in
                            // No bytes: the file under `attachments/` is gone,
                            // or this message predates attachments on disk and
                            // its base64 is no longer read. Say so rather than
                            // leave a hole where a picture was.
                            if img.data.isEmpty {
                                Label("attachment no longer on disk", systemImage: "questionmark.folder")
                                    .font(.app(.caption))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 8)
                                    .background(.quaternary.opacity(0.4))
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                            } else {
                                AttachmentImageCell(image: img)
                            }
                        }
                    }
                    // The whole column, not the bubble's reading measure.
                    .frame(maxWidth: .infinity, alignment: .trailing)
                }

                // Generated tracks / clips, attached by path (see ChatMediaRef).
                if let media = message.media, !media.isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(media) { ref in
                            ChatMediaAttachmentView(ref: ref)
                        }
                    }
                }

                // Attached audio clips. A clip whose file is gone says so, the
                // way a picture does: it was not sent, and a silent chip would
                // claim otherwise.
                if let clips = message.audio, !clips.isEmpty {
                    ForEach(clips) { clip in
                        if clip.pcm.isEmpty {
                            Label("\(clip.name) · file no longer on disk", systemImage: "questionmark.folder")
                                .font(.app(.caption))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .background(.quaternary.opacity(0.4))
                                .clipShape(RoundedRectangle(cornerRadius: 8))
                        } else {
                            Label(String(format: "%@ · %.1fs", clip.name, clip.durationSeconds), systemImage: "waveform")
                                .font(.app(.caption).weight(.medium))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(Color.purple.opacity(0.18))
                                .clipShape(Capsule())
                        }
                    }
                }

                // Content.
                if isEditing, onEdit != nil {
                    editingContent
                } else if !message.content.isEmpty || message.isStreaming {
                    // Only the USER gets a bubble (`isBare` below). An assistant
                    // reply is the page's main content — long, formatted, full
                    // of code blocks and tables — and boxing it wastes the
                    // column's width and fights every block that wants the full
                    // measure. A tool-call summary keeps its card so it still
                    // reads as machinery, not prose.
                    VStack(alignment: .leading, spacing: 4) {
                        if message.isAgentSummary {
                            Label(message.contextCheckpoint == nil ? "Tool Call" : "Context summary",
                                  systemImage: message.contextCheckpoint == nil ? "wrench.and.screwdriver" : "text.badge.checkmark")
                                .font(.app(.caption2).weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                        if message.role == .assistant {
                            MarkdownText(message.content.isEmpty && message.isStreaming ? " " : message.content,
                                         streaming: message.isStreaming)
                                .textSelection(.enabled)
                                .environment(\.codeBlockRow, CodeBlockRow(
                                    resize: { resize(animated: false, $0) },
                                    isExpanded: { [foldStore, id = message.id] in foldStore?.isExpanded(id, block: $0) ?? false },
                                    setExpanded: { [foldStore, id = message.id] in foldStore?.set(id, block: $0, expanded: $1) }))
                        } else {
                            // The user's own turn is plain text (no markdown
                            // render), so it needs the transcript size stated —
                            // otherwise your message and the reply to it are
                            // two different sizes in the same column.
                            Text(message.content)
                                .font(.system(size: ChatMetrics.transcriptFontSize))
                                // Same leading as the reply's renderer, or the
                                // two roles read at two densities.
                                .lineSpacing(ChatMetrics.userLineSpacing)
                                .textSelection(.enabled)
                                .lineLimit(isFolded ? LongUserTurn.collapsedLineLimit : nil)
                                // A folded `Text` reports the width of the
                                // lines it shows, so a bubble that hugged it
                                // would change width on unfold and re-lay the
                                // whole turn out at the new one. A turn this
                                // long is a full-width block either way.
                                .frame(maxWidth: foldsLongTurn ? .infinity : nil, alignment: .leading)
                                .overlay(alignment: .bottom) { foldFade }
                            if foldsLongTurn {
                                Group {
                                    if isFolding {
                                        // The spinner ignores `tint`; it draws
                                        // white in the dark scheme.
                                        ProgressView()
                                            .controlSize(.mini)
                                            .colorScheme(.dark)
                                    } else {
                                        Button { toggleLongTurn() } label: { Text(L10n.text(isFolded ? "Show more" : "Show less"))
                                            .font(.app(.body)) }
                                            .buttonStyle(.plain)
                                            .font(.app(.caption).weight(.medium))
                                            .foregroundStyle(.white.opacity(0.8))
                                    }
                                }
                                .padding(.top, ChatMetrics.foldToggleTopPadding)
                            }
                        }
                        if message.isStreaming {
                            GeneratingIndicator()
                        }
                    }
                    // `.highPriorityGesture`, not `.onTapGesture` — the `Text`
                    // above has `.textSelection(.enabled)`, which installs its
                    // OWN double-click-to-select-word handling. A plain
                    // `.onTapGesture(count: 2)` sits behind that in the
                    // gesture hierarchy and never sees the second click, so
                    // double-click silently did nothing. `highPriorityGesture`
                    // makes this the one that wins.
                    //
                    // Which is exactly why the `onEdit` test is on the MODIFIER
                    // and not inside the closure: a message with no edit action
                    // (every assistant reply, every read-only surface) would
                    // otherwise still install a winning gesture that beats
                    // text selection and then does nothing — killing
                    // double-click-to-select-a-word on the replies, which is
                    // most of what anyone selects.
                    // …and why the model's replies are excluded even though they
                    // ARE editable now: the gesture wins over text selection,
                    // and an assistant reply is prose people select words in.
                    // Its edit is reached from the context menu instead.
                    .modifier(DoubleClickToEdit(
                        action: (onEdit == nil || message.role != .user) ? nil : { startEditing() }))
                    .padding(.horizontal, isBare ? 0 : ChatMetrics.bubblePaddingH)
                    .padding(.vertical, isBare ? 0 : ChatMetrics.bubblePaddingV)
                    .background(bubbleBackground)
                    .foregroundStyle(message.role == .user ? .white : .primary)
                    .clipShape(RoundedRectangle(cornerRadius: isBare ? 0 : ChatMetrics.bubbleCornerRadius))
                    // Cap on the bubble, not the text: a frame on the text
                    // stretches a one-line question across the width.
                    .frame(maxWidth: message.role == .user ? ChatMetrics.userBubbleMaxWidth : .infinity,
                           alignment: isBare ? .leading : .trailing)
                }

                // A cut reply's notice: DATA on the message, drawn as a footnote
                // under the bubble — never appended into content, which rides
                // back to the model as history.
                if let notice = message.truncationNotice, !message.isStreaming {
                    Text(L10n.text(notice.text))
                        .font(.app(.callout))
                        .italic()
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .padding(.leading, isBare ? 0 : ChatMetrics.statsIndent)
                        .padding(.top, 2)
                }

                // Where the answer came from, above the footer — the provenance
                // belongs with the reply, not with its timings.
                if message.role == .assistant, !message.isStreaming, !sources.isEmpty {
                    WebSourcesChip(sources: sources)
                        .padding(.leading, isBare ? 0 : ChatMetrics.statsIndent)
                }

                if showsFooter { footer }
                if showsUserActions { userActions }
            }
            // Turn gap keyed on the footer, not the role: an assistant turn is
            // several rows (thinking-only message, tool card, reply).
            .padding(.bottom, message.role == .user
                     ? ChatMetrics.userBubbleBottomPadding
                     : (showsFooter ? ChatMetrics.assistantTurnBottomPadding : 0))
            .frame(maxWidth: .infinity,
                   alignment: message.role == .user ? .trailing : .leading)
        }
        .onAppear { longTurnExpanded = foldStore?.isExpanded(message.id) ?? false }
        // Hover must cover the transparent action row too, or it vanishes as
        // the pointer approaches it.
        .contentShape(Rectangle())
        .onHover { isHovered = $0 }
        .contextMenu {
            if !message.content.isEmpty {
                Button { copyMessage() } label: { Text("Copy Message")
                    .font(.app(.body)) }
            }
            if onEdit != nil, !message.content.isEmpty {
                // Named for what it DOES: editing your own message re-asks the
                // question, editing the model's rewrites what it said.
                Button(message.role == .user ? "Edit & Resend" : "Edit Reply") { startEditing() }
            }
            if onRegenerate != nil {
                Button { onRegenerate?() } label: { Text("Regenerate")
                    .font(.app(.body)) }
            }
            if let onFork {
                // Between the two destructive answers and Delete: a fork keeps
                // BOTH branches, so it belongs next to the ones that don't.
                Divider()
                Button(action: onFork, label: { Text("Branch Chat From Here")
                    .font(.app(.body)) })
            }
            if onDelete != nil {
                // A reply takes the model's whole turn with it (`ChatTurn`).
                Button(message.role == .user ? "Delete Message" : "Delete Turn", role: .destructive) { onDelete?() }
            }
        }
    }

    /// Replaces the static bubble while editing: a growing multi-line field
    /// pre-filled with the message's current text, Cancel / Save beneath it.
    /// Save hands the new text to `onEdit`, which drops this message and
    /// everything after it and resubmits — same shape as a fresh send.
    ///
    /// It is the COMPOSER's field, not a `TextEditor`. Editing a message is a
    /// send, so it answers the keyboard like one: Return submits, Shift+Return
    /// breaks the line — `ComposerKey.onReturn` decides for both, and
    /// `editCanSubmit` is the same gate that dims Save, so the key and the
    /// button can never disagree about whether this draft can go.
    private var editingContent: some View {
        VStack(alignment: .trailing, spacing: 8) {
            GrowingTextEditor(text: $editDraft,
                              isFocused: $editFocused,
                              measuredHeight: $editHeight,
                              maxLines: 12,
                              isIdle: ComposerKey.editCanSubmit(editDraft),
                              onSend: { commitEdit() },
                              // Belt and braces: the Cancel button's key
                              // equivalent claims Escape first while this is up.
                              onCancel: { cancelEdit(); return true })
                .frame(height: max(ChatMetrics.composerMinHeight, editHeight))
                .padding(8)
                .background(Color(nsColor: .controlBackgroundColor)) // Distinct surface fill
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(Color.accentColor.opacity(0.6), lineWidth: 1.5) // Glowing outline
                )
                .shadow(color: Color.black.opacity(0.25), radius: 6, x: 0, y: 3) // Depth

            HStack(spacing: 8) {
                Button { cancelEdit() } label: { Text("Cancel")
                    .font(.app(.body)) }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .keyboardShortcut(.cancelAction)

                Button { commitEdit() } label: { Text("Save")
                    .font(.app(.body)) }
                    .buttonStyle(.borderedProminent)
                    .disabled(!ComposerKey.editCanSubmit(editDraft))
            }
            .font(.app(.caption))
        }
        .padding(4)
        .frame(maxWidth: .infinity, alignment: .trailing)
    }

    private func startEditing() {
        editDraft = message.content
        // The field is capped in height where the bubble was not, so on a long
        // turn it would otherwise open above the top of the window.
        resize(animated: false) {
            isEditing = true
            // Put the caret in the field the edit just opened — otherwise
            // Return is typed at whatever still holds focus (the composer
            // below), which sends a NEW message instead of the edit.
            editFocused = true
        }
    }

    private func cancelEdit() {
        isEditing = false
        editFocused = false
        editDraft = ""
    }

    private func commitEdit() {
        guard ComposerKey.editCanSubmit(editDraft) else { return }
        let text = editDraft
        isEditing = false
        editFocused = false
        onEdit?(text)
    }

    // MARK: - Bubble vs bare

    /// Assistant prose renders bare; user turns and tool-call summaries keep a
    /// bubble.
    private var isBare: Bool { message.role == .assistant && !message.isAgentSummary }

    // MARK: - Folding a long user turn

    private var userTurnCharsPerLine: Int {
        LongUserTurn.charsPerLine(
            textWidth: ChatMetrics.userBubbleMaxWidth - 2 * ChatMetrics.bubblePaddingH,
            fontSize: ChatMetrics.transcriptFontSize)
    }

    private var foldsLongTurn: Bool {
        guard message.role == .user, !message.isStreaming else { return false }
        return LongUserTurn.isCollapsible(message.content, charsPerLine: userTurnCharsPerLine)
    }

    private var isFolded: Bool { foldsLongTurn && !longTurnExpanded }

    /// Fades the last two kept lines into the bubble instead of ending them on
    /// an ellipsis, so a folded turn reads as continuing rather than as a
    /// sentence that stops.
    ///
    /// An overlay in the bubble's own colour, not a `mask`: a mask renders what
    /// it covers into an offscreen layer, and an unfolded turn is a layer
    /// thousands of points tall — which is hundreds of milliseconds per fold.
    @ViewBuilder
    private var foldFade: some View {
        if isFolded {
            // Stops short of covering the last line: a line faded to nothing
            // reads as the end of the message, one still faintly there reads as
            // more of it below.
            LinearGradient(colors: [bubbleBackground.opacity(0), bubbleBackground.opacity(0.85)],
                           startPoint: .top, endPoint: .bottom)
                .frame(height: (ChatMetrics.transcriptFontSize + ChatMetrics.userLineSpacing) * 2)
                .allowsHitTesting(false)
        }
    }

    private func toggleLongTurn() {
        let expanding = !longTurnExpanded
        foldStore?.set(message.id, expanded: expanding)
        isFolding = true
        // One turn later, so the indicator is drawn before the layout that
        // makes this click slow takes the thread.
        DispatchQueue.main.async {
            if expanding {
                withAnimation(.easeInOut(duration: 0.15)) {
                    longTurnExpanded = true
                } completion: {
                    isFolding = false
                }
            } else {
                resize({ longTurnExpanded = false }, done: { isFolding = false })
            }
        }
    }

    /// Brackets a change that makes this row shorter. The end is reported one
    /// turn after the change has landed, so the geometry of its last frame is
    /// seen inside the bracket.
    private func resize(animated: Bool = true, _ change: @escaping () -> Void,
                        done: (() -> Void)? = nil) {
        onWillResize?()
        let finish = { onDidResize?(); done?() }
        if animated {
            withAnimation(.easeInOut(duration: 0.15)) { change() } completion: {
                DispatchQueue.main.async(execute: finish)
            }
        } else {
            change()
            DispatchQueue.main.async { DispatchQueue.main.async(execute: finish) }
        }
    }

    private var bubbleBackground: Color {
        if isBare { return .clear }
        return message.role == .user ? Color.accentColor : Color(.controlBackgroundColor)
    }

    // MARK: - Footer (timestamp · actions · stats)

    /// One predicate with the transcript's end footer, which is its negation.
    private var showsFooter: Bool { ChatTurn.hasOwnFooter(message) }

    /// Left-aligned strip under a reply: time, actions, speed. Always visible,
    /// unlike the user turn's row: Regenerate and Continue have no other home.
    private var footer: some View {
        HStack(spacing: 6) {
            StatPill(text: message.timestamp.formatted(date: .omitted, time: .shortened),
                     expanded: message.timestamp.formatted(date: .numeric, time: .shortened))

            // Which version of this reply you are reading. Left of the actions
            // because it is a statement about the text above it, not another
            // thing to do to it — and it only exists once there is a choice.
            if MessageRevisions.isPagerVisible(message.revisions) {
                HStack(spacing: 1) {
                    footerButton("chevron.left", help: "Previous version of this reply") {
                        onSelectRevision?(MessageRevisions.step(index: message.activeRevision,
                                                                by: -1,
                                                                count: message.revisions.count))
                    }
                    .disabled(!MessageRevisions.canGoBack(index: message.activeRevision))
                    Text(
                                                MessageRevisions.label(index: message.activeRevision,
                                                count: message.revisions.count)
)
                        .font(.app(.caption2).monospacedDigit())
                        .foregroundStyle(.tertiary)
                    footerButton("chevron.right", help: "Next version of this reply") {
                        onSelectRevision?(MessageRevisions.step(index: message.activeRevision,
                                                                by: 1,
                                                                count: message.revisions.count))
                    }
                    .disabled(!MessageRevisions.canGoForward(index: message.activeRevision,
                                                             count: message.revisions.count))
                }
            }

            HStack(spacing: 2) {
                // A generated picture has a footer and no text to copy or edit.
                if !message.content.isEmpty {
                    footerButton("square.on.square", help: "Copy this reply") { copyMessage() }
                }
                // The model's replies are editable but have no double-click
                // route into it (that gesture belongs to selecting a word), so
                // without this the only way in is a context menu nobody thinks
                // to open on a paragraph.
                if onEdit != nil, message.role == .assistant, !message.content.isEmpty {
                    footerButton("pencil", help: "Edit this reply — then Continue to carry on from it") {
                        startEditing()
                    }
                }
                // Continue sits BEFORE regenerate: they are the two answers to
                // "this reply isn't what I need", and the non-destructive one
                // goes first — regenerate throws the reply away.
                if let onContinue {
                    footerButton("text.append",
                                 help: message.truncationNotice != nil
                                     ? "Finish this reply — it was cut short"
                                     : "Keep writing from where this left off",
                                 action: onContinue)
                }
                if let onRegenerate {
                    footerButton("arrow.clockwise", help: "Regenerate this reply (⌘R)",
                                 action: onRegenerate)
                }
                if let onDelete {
                    footerButton("trash", help: "Delete this turn from the conversation",
                                 action: onDelete)
                }
            }

            if let tps = message.tokensPerSecond, tps > 0 {
                // The format moves to the producer: `StatPill` renders its
                // strings verbatim, so a lookup of an already-built `"42 tok/sec"`
                // could never match a `%lld` key. Same shape as `ComposerTip`.
                let speed = L10n.format("%lld tok/sec", Int(tps))
                StatPill(text: speed,
                         expanded: message.completionTokens.map {
                             L10n.format("%lld tok/sec (%lld tokens)", Int(tps), $0)
                         } ?? speed)
            }

            Spacer(minLength: 0)
        }
        .padding(.leading, isBare ? 0 : ChatMetrics.statsIndent)
        .padding(.top, ChatMetrics.compactMode ? 2 : 8)
    }

    /// Not drawn at all in compact: an invisible row still holds its height.
    /// The context menu keeps the same actions.
    private var showsUserActions: Bool {
        message.role == .user && !message.isStreaming && !ChatMetrics.compactMode
    }

    private var userActions: some View {
        HStack(spacing: 2) {
            footerButton("square.on.square", help: "Copy this message") { copyMessage() }
            if onEdit != nil {
                footerButton("pencil", help: "Edit this message and send it again") { startEditing() }
            }
            if let onFork {
                // Flipped: this branches back from a message above you.
                footerButton("arrow.trianglehead.branch",
                             help: "Start a new chat from this message",
                             flipped: true, action: onFork)
            }
            if let onDelete {
                footerButton("trash", help: "Delete this message from the conversation",
                             action: onDelete)
            }
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
        .padding(.top, 2)
        .opacity(isHovered ? 1 : 0)
        .animation(.easeInOut(duration: 0.15), value: isHovered)
        .allowsHitTesting(isHovered)
    }

    private func footerButton(_ icon: String, help: String, flipped: Bool = false,
                              action: @escaping () -> Void) -> some View {
        FooterIconButton(icon: icon, help: help, flipped: flipped, action: action)
    }

    private func copyMessage() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(message.content, forType: .string)
    }
}

/// One glyph of a footer's action row.
private struct FooterIconButton: View {
    let icon: String
    let help: String
    var flipped = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.app(.subheadline))
                .scaleEffect(y: flipped ? -1 : 1)
                .foregroundStyle(.secondary)
                .frame(width: 20, height: 18)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(L10n.text(help))
    }
}

/// The footer of a turn that ended without a reply to hang one on: cut while
/// thinking, stopped after a tool result, an error card. Time of the last
/// thing that happened, and the two ways out — try again, or take the turn
/// away. It is what the transcript draws after its last row.
private struct TurnEndFooter: View {
    let endedAt: Date
    var onRegenerate: (() -> Void)?
    let onDelete: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            StatPill(text: endedAt.formatted(date: .omitted, time: .shortened),
                     expanded: endedAt.formatted(date: .numeric, time: .shortened))
            HStack(spacing: 2) {
                if let onRegenerate {
                    FooterIconButton(icon: "arrow.clockwise", help: "Regenerate this reply (⌘R)",
                                     action: onRegenerate)
                }
                FooterIconButton(icon: "trash", help: "Delete this turn from the conversation",
                                 action: onDelete)
            }
            Spacer(minLength: 0)
        }
        .padding(.top, ChatMetrics.compactMode ? 2 : 8)
    }
}

/// Short at rest, full value floating over the pointer on hover.
private struct StatPill: View {
    let text: String
    let expanded: String

    var body: some View {
        label(text)
            .hoverReveal {
                label(expanded)
                    .background(Color(nsColor: .textBackgroundColor), in: Capsule())
                    .shadow(color: .black.opacity(0.18), radius: 3, y: 1)
                    .fixedSize()
            }
    }

    private func label(_ string: String) -> some View {
        // Verbatim: both callers hand in finished text — timestamps already
        // formatted by Foundation, and the tok/sec sentence localized by the
        // producer — so a catalog lookup here would re-key the result.
        Text(string)
            .font(.app(.caption2).monospacedDigit())
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Color.secondary.opacity(0.1), in: Capsule())
    }
}

// MARK: - Tool-call grouping (collapse call + result into one collapsible row)

/// A renderable transcript row: a normal message, or a tool call paired with its
/// result(s) so they show as a single collapsible row instead of two bubbles.
enum ChatRow: Identifiable, Equatable {
    case message(ChatMessage)
    /// `calls`: the structured record from the assistant message that made the
    /// call (one message before the summary); empty on older histories.
    /// `ownedHandles`: background handles this row may still speak for.
    case toolCall(call: ChatMessage, results: [ChatMessage], calls: [SerializedToolCall],
                  ownedHandles: [String])
    var id: UUID {
        switch self {
        case .message(let m): return m.id
        case .toolCall(let c, _, _, _): return c.id
        }
    }
}

/// Folds the agent's separate "tool call" and "tool result" summary messages
/// Which on/off state the chat toolbar's Think / Agent / MCP toggles show.
/// Telegram bridge sessions mirror the shared `serverOptions.telegram` config —
/// so the toolbar stays in lockstep with Settings (one source of truth, read
/// live by the bridge); normal sessions use the per-session / app-level state.
/// Pure → unit-tested in ChatModeTogglesTests.
struct ChatModeToggles: Equatable {
    var thinking: Bool
    var agent: Bool
    var mcp: Bool
    /// Who decided each control, when it isn't the chat itself — the agent's
    /// name, for the lock ring and the hover card. nil = the chat's own toggle.
    var thinkingLockedBy: String? = nil
    var toolsLockedBy: String? = nil
    var mcpLockedBy: String? = nil

    var isLocked: Bool { thinkingLockedBy != nil || toolsLockedBy != nil || mcpLockedBy != nil }

    static func resolve(isExternalBridge: Bool,
                        telegramThinking: Bool, telegramAgent: Bool, telegramMCP: Bool,
                        inAppThinking: Bool, inAppAgent: Bool, inAppMCP: Bool,
                        agentLock: AgentModeLock? = nil) -> ChatModeToggles {
        let base = isExternalBridge
            ? ChatModeToggles(thinking: telegramThinking, agent: telegramAgent, mcp: telegramMCP)
            : ChatModeToggles(thinking: inAppThinking, agent: inAppAgent, mcp: inAppMCP)
        guard let lock = agentLock else { return base }
        return ChatModeToggles(
            // Thinking is the one an agent may leave unset, and `AgentResolution`
            // falls back to the surface's own value there — so locking it anyway
            // would take away a control nobody is deciding for you.
            thinking: lock.thinking ?? base.thinking,
            agent: lock.tools,
            mcp: lock.mcp,
            thinkingLockedBy: lock.thinking == nil ? nil : lock.name,
            toolsLockedBy: lock.name,
            mcpLockedBy: lock.name)
    }
}

/// What the chat's agent decided about Think / Tools / MCP.
struct AgentModeLock: Equatable {
    var name: String
    /// nil = the agent left thinking unset; the chat's own toggle stands.
    var thinking: Bool?
    var tools: Bool
    var mcp: Bool
}

/// (both `isAgentSummary`) into one row: a `name(args)` header with the result(s)
/// behind an expander. Pure → unit-tested in ChatRowBuilderTests.
enum ChatRowBuilder {
    /// A tool-RESULT summary is `**name** → output`; a tool-CALL summary is
    /// `**name**(args)`. The `** → ` right after the bolded name discriminates
    /// them (and also matches the "→ denied by user" result form).
    static func isResultSummary(_ m: ChatMessage) -> Bool {
        m.isAgentSummary && m.contextCheckpoint == nil && m.content.contains("** → ")
    }
    static func isCallSummary(_ m: ChatMessage) -> Bool {
        m.isAgentSummary && m.contextCheckpoint == nil && !m.content.contains("** → ")
    }

    static func rows(from messages: [ChatMessage]) -> [ChatRow] {
        // Same visibility rule as before: the raw tool-result messages
        // (role .system carrying a toolCallId) stay hidden from the transcript.
        let visible = messages.filter { $0.toolCallId == nil }
        var rows: [ChatRow] = []
        var i = 0
        var pendingCalls: [SerializedToolCall] = []
        // Handle names are reused across launches: the last announcer owns it.
        let owned = ProcessCardControls.handleOwnership(
            visible.map { ($0.id, $0.processHandles ?? []) })
        while i < visible.count {
            let m = visible[i]
            if let calls = m.toolCalls, !calls.isEmpty { pendingCalls = calls }
            if isCallSummary(m) {
                var results: [ChatMessage] = []
                var j = i + 1
                while j < visible.count, isResultSummary(visible[j]) {
                    results.append(visible[j]); j += 1
                }
                rows.append(.toolCall(call: m, results: results, calls: pendingCalls,
                                      ownedHandles: owned[m.id] ?? []))
                pendingCalls = []
                i = j
            } else {
                rows.append(.message(m))
                i += 1
            }
        }
        return rows
    }
}

/// One collapsible tool-call row: a `name(args)` header (tap to expand) with the
/// tool result(s) revealed below. Replaces the old two-bubble call+result layout.
private struct ToolCallRow: View {
    let call: ChatMessage
    let results: [ChatMessage]
    /// See `ChatRow.toolCall`.
    var calls: [SerializedToolCall] = []
    var ownedHandles: [String] = []
    /// A handle is only an identity inside one chat
    /// (`ProcessRegistry.isAlive(handle:sessionId:)`).
    var sessionId: UUID?
    @State private var expanded = false
    @EnvironmentObject var processRegistry: ProcessRegistry

    private var isRunning: Bool { call.isStreaming }

    private var title: String {
        ToolCallDisplay.title(calls: calls, summary: call.content)
    }

    /// Flat across the round; only the header's headline (first call) reads it.
    private var argumentRows: [ToolCallDisplay.Argument] {
        calls.flatMap { ToolCallDisplay.arguments(fromJSON: $0.arguments) }
    }

    /// One call with its arguments and result. Results pair with calls by
    /// index: the engine runs them in order and result messages carry no id.
    private struct CallGroup: Identifiable {
        let id: String
        let name: String
        /// Shown as part of the name (`browse:click`).
        let variant: String?
        let arguments: [ToolCallDisplay.Argument]
        let result: String?
        /// Read out of the result text, the only place the association exists.
        let handle: String?
    }

    private var groups: [CallGroup] {
        let bodies = results.map { ToolCallDisplay.resultBody($0.content) }
        // Older history without structured calls: one group per result.
        guard !calls.isEmpty else {
            return bodies.enumerated().map { i, body in
                CallGroup(id: "legacy-\(i)", name: title, variant: nil, arguments: [], result: body,
                          handle: ToolCallDisplay.backgroundHandle(inResult: body))
            }
        }
        return calls.enumerated().map { i, call in
            let body = i < bodies.count ? bodies[i] : nil
            let args = ToolCallDisplay.arguments(fromJSON: call.arguments)
            return CallGroup(
                id: call.id.isEmpty ? "call-\(i)" : call.id,
                name: call.name,
                variant: ToolCallDisplay.variant(toolName: call.name, arguments: args),
                arguments: args,
                result: body,
                handle: body.flatMap { ToolCallDisplay.backgroundHandle(inResult: $0) })
        }
    }

    /// Handles no call claimed keep their button in the header.
    private var unclaimedHandles: [String] {
        ProcessCardControls.split(live: killableHandles,
                                  claimedBy: groups.map(\.handle)).unclaimed
    }

    /// Handles whose pill sits beside their call inside the panel.
    private var claimedHandles: [String] {
        ProcessCardControls.split(live: killableHandles,
                                  claimedBy: groups.map(\.handle)).claimed
    }

    /// Live handles this card owns. Independent of `call.isStreaming`, so the
    /// stop button outlives the tool result and vanishes when the process dies.
    private var killableHandles: [String] {
        ProcessCardControls.killable(handles: ownedHandles) {
            processRegistry.isAlive(handle: $0, sessionId: sessionId)
        }
    }

    /// Built like `thinkingBlock`, for the same reasons.
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            headerRow
            if expanded { expandedBody }
        }
        .padding(.horizontal, expanded ? ChatMetrics.bubblePaddingH : 0)
        .padding(.vertical, expanded ? ChatMetrics.bubblePaddingV : 0)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(expanded ? AnyShapeStyle(.quaternary.opacity(0.5)) : AnyShapeStyle(Color.clear))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    // Broken out into separately type-checked pieces — a single deeply nested
    // body (expander button + per-handle kill buttons + results) pushed the
    // SwiftUI type-checker into pathological (effectively non-terminating)
    // compile times.
    @ViewBuilder private var headerRow: some View {
        Button {
            withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() }
        } label: {
            headerLabel
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder private var headerLabel: some View {
        HStack(spacing: 6) {
            Image(systemName: "wrench.and.screwdriver")
                .symbolEffect(.pulse, isActive: isRunning)
                .font(.app(.caption2).weight(.medium))
                .foregroundStyle(Color.accentColor.opacity(0.7))
            if calls.count > 1 {
                multiToolTitle
            } else {
                singleToolTitle
            }
            Spacer(minLength: 8)
            ForEach(headerHandles, id: \.self) { handle in
                ProcessPill(handle: handle) { processRegistry.kill(handle: $0) }
            }
            // Several calls: one stop button here could not say which process
            // it stops, so the shut card only says that something is running.
            if !expanded, groups.count > 1, !claimedHandles.isEmpty {
                RunningIndicator()
            }
            Image(systemName: "chevron.right")
                .rotationEffect(.degrees(expanded ? 90 : 0))
                .font(.app(.caption2).weight(.medium))
                .foregroundStyle(Color.accentColor.opacity(0.7))
        }
        .contentShape(Rectangle())
    }

    /// One call: every live handle. Several: only the unclaimed ones; the rest
    /// sit beside their call inside the panel.
    private var headerHandles: [String] {
        groups.count > 1 ? unclaimedHandles : killableHandles
    }

    /// The one place a tool's name is drawn, so `server__tool` reads as a path
    /// everywhere. `variant` is the behaviour-choosing argument (`browse:click`).
    @ViewBuilder private func toolLabel(name: String, variant: String?) -> some View {
        Text(L10n.text(ToolCallDisplay.displayName(name)))
            .font(.app(.caption).monospaced())
            .foregroundStyle(Color.accentColor.opacity(0.7))
        if let variant {
            Text(":" + variant)
                .font(.app(.caption))
                .foregroundStyle(.secondary)
                .padding(.leading, -4)
        }
    }

    @ViewBuilder private var singleToolTitle: some View {
        toolLabel(name: title,
                  variant: calls.first.map {
                      ToolCallDisplay.variant(toolName: $0.name, arguments: argumentRows)
                  } ?? nil)
        if let headline {
            Text("· " + headline)
                .font(.app(.caption))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                // Keep a path's filename.
                .truncationMode(.middle)
        }
        if let resultHeadline {
            Text("· " + resultHeadline)
                .font(.app(.caption))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .layoutPriority(1)
        }
    }

    /// Names only, no arguments (one query in the header would look like the
    /// only one); past three the tail becomes a count.
    @ViewBuilder private var multiToolTitle: some View {
        let shown = groups.count > 3 ? Array(groups.prefix(2)) : groups
        let hidden = groups.count - shown.count

        ForEach(Array(shown.enumerated()), id: \.offset) { index, group in
            if index > 0 { middot }
            toolLabel(name: group.name, variant: group.variant)
        }
        if hidden > 0 {
            middot
            Text(L10n.format(hidden == 1 ? "+%lld other tool" : "+%lld other tools", Int64(hidden)))
                .font(.app(.caption))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
    }

    private var middot: some View {
        Text("·")
            .font(.app(.caption))
            .foregroundStyle(.secondary)
    }

    private var headline: String? {
        guard let name = calls.first?.name else { return nil }
        return ToolCallDisplay.headline(toolName: name, arguments: argumentRows)
    }

    private var resultHeadline: String? {
        guard let name = calls.first?.name, let first = results.first else { return nil }
        return ToolCallDisplay.resultHeadline(toolName: name,
                                              result: ToolCallDisplay.resultBody(first.content))
    }

    @ViewBuilder private var expandedBody: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(Array(groups.enumerated()), id: \.element.id) { index, group in
                if groups.count > 1 {
                    HStack(spacing: 0) {
                        toolLabel(name: group.name, variant: group.variant)
                        Spacer(minLength: 8)
                        if let handle = group.handle, killableHandles.contains(handle) {
                            ProcessPill(handle: handle) { processRegistry.kill(handle: $0) }
                        }
                    }
                    .padding(.top, index == 0 ? 0 : 4)
                }
                callGrid(group)
            }
        }
    }

    @ViewBuilder private func callGrid(_ group: CallGroup) -> some View {
        Grid(alignment: .topLeading, horizontalSpacing: 10, verticalSpacing: 6) {
            ForEach(group.arguments) { arg in
                gridRow(name: arg.name, value: arg.value)
            }

            if let result = group.result {
                if !group.arguments.isEmpty {
                    GridRow { Divider().gridCellColumns(2) }
                }
                GridRow {
                    Text("result")
                        .font(.app(.caption).monospaced())
                        .foregroundStyle(.secondary)
                        .gridColumnAlignment(.leading)
                        .fixedSize(horizontal: true, vertical: false)
                    Text(verbatim: result)
                        .font(.app(.caption))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    @ViewBuilder private func gridRow(name: String, value: String) -> some View {
        GridRow {
            Text(name)
                .font(.app(.caption).monospaced())
                .foregroundStyle(.secondary)
                .gridColumnAlignment(.leading)
                .fixedSize(horizontal: true, vertical: false)
            Text(value)
                .font(.app(.caption))
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// "running" badge without a button; the stop control is `StopProcessButton`.
private struct RunningIndicator: View {
    @Environment(\.colorScheme) private var scheme
    @State private var pulsing = false

    private var ink: Color {
        scheme == .dark ? Color(red: 0.44, green: 0.82, blue: 0.50)
                        : Color(red: 0.05, green: 0.42, blue: 0.16)
    }

    var body: some View {
        HStack(spacing: 5) {
            // By hand: `.symbolEffect(.scale)` has nothing to move on
            // `circle.fill`.
            Image(systemName: "circle.fill")
                .font(.system(size: 7))
                .foregroundStyle(ink)
                .scaleEffect(pulsing ? 0.55 : 1)
                .opacity(pulsing ? 0.45 : 1)
                .animation(.easeInOut(duration: 0.75).repeatForever(autoreverses: true),
                           value: pulsing)
                .onAppear { pulsing = true }
                .accessibilityHidden(true)

            Text("running")
                .font(.app(.caption).weight(.bold))
                .foregroundStyle(ink)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Color.green.opacity(0.2), in: Capsule())
    }
}

private struct StopProcessButton: View {
    let handle: String
    let onKill: (String) -> Void

    var body: some View {
        Button { onKill(handle) } label: {
            // Sized off the pill beside it.
            Image(systemName: "xmark.circle.fill")
                .resizable()
                .symbolRenderingMode(.palette)
                .foregroundStyle(.white, .red)
                .aspectRatio(contentMode: .fit)
                .frame(maxHeight: .infinity)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(L10n.format("Stop background process %@", handle))
        .accessibilityLabel(L10n.format("Stop background process %@", handle))
    }
}

private struct ProcessPill: View {
    let handle: String
    let onKill: (String) -> Void

    var body: some View {
        HStack(spacing: 5) {
            RunningIndicator()
            StopProcessButton(handle: handle, onKill: onKill)
        }
        .fixedSize(horizontal: true, vertical: false)
    }
}

// MARK: - Markdown Rendering
//
// Rendering goes through a single NSTextView (via SelectableMarkdownNSText) so the
// user can drag-select across the *entire* assistant message — paragraphs, lists,
// code blocks, tables, the lot. Stacking individual SwiftUI Text views inside a
// VStack used to break selection at every block boundary because each Text is its
// own NSTextStorage island; a single NSTextView is the only reliable way to get
// macOS-native cross-block selection. Block parsing still happens here in Swift —
// each Block becomes a styled fragment of the assembled NSAttributedString.
struct MarkdownText: View {
    let source: String
    @Environment(\.colorScheme) private var colorScheme

    /// Tags emitted by models (thinking, planning, etc.) — rendered as XML blocks.
    /// Standard HTML tags (head, div, meta, etc.) are NOT included — they render as text.
    private static let modelTags: Set<String> = [
        "pad", "plan", "thinking", "thought", "reflection", "output",
        "step", "result", "answer", "reasoning", "tool_call", "tool_response",
    ]

    /// Tags whose content should be hidden from the chat entirely (consumed but
    /// not rendered). Real tool calls show in the dedicated tool-call UI; raw
    /// `<tool_call>` text in the assistant bubble is either a parser fallback or
    /// a malformed/truncated leak — neither is useful to display.
    private static let hiddenTags: Set<String> = [
        "tool_call", "tool_response",
    ]

    /// The reply is still coming, so a block with an open fence is being written.
    let streaming: Bool

    init(_ source: String, streaming: Bool = false) {
        self.source = source
        self.streaming = streaming
    }

    private var latexTheme: LaTeXTheme {
        colorScheme == .dark ? .dark : .light
    }

    var body: some View {
        // Fenced code renders as its own view (colors, copy button);
        // everything between fences — including tables, rendered as an
        // `NSTextTable` inside the shared attributed string — stays in ONE
        // text view per run so drag-selection still crosses paragraphs,
        // lists, and tables. See `MarkdownSegmenter` for why the split is at
        // fences, not at blocks.
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(MarkdownSegmenter.segments(source).enumerated()), id: \.offset) { index, segment in
                switch segment {
                case .prose(let text):
                    ForEach(Array(Self.latexBlocks(in: text).enumerated()), id: \.offset) { _, block in
                        switch block {
                        case .prose(let prose):
                            SelectableMarkdownNSText(
                                attributed: Self.attributedString(for: prose, theme: latexTheme)
                            )
                        case .display(let latex, let raw):
                            DisplayLaTeXView(latex: latex, raw: raw, theme: latexTheme)
                        }
                    }
                case .code(let language, let code, let closed):
                    CodeBlockView(language: language, code: code,
                                  status: .of(closed: closed, replyStreaming: streaming), index: index)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .contextMenu {
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(source, forType: .string)
            } label: { Text("Copy All")
                .font(.app(.body)) }
        }
    }

    private enum LaTeXBlock {
        case prose(String)
        case display(latex: String, raw: String)
    }

    /// Display formulas own a horizontally scrollable view. Text and inline
    /// formulas remain one prose run so NSTextView can preserve native
    /// selection across paragraphs, lists, and inline equations.
    private static func latexBlocks(in source: String) -> [LaTeXBlock] {
        var blocks: [LaTeXBlock] = []
        var prose = ""

        func flushProse() {
            guard !prose.isEmpty else { return }
            blocks.append(.prose(prose))
            prose = ""
        }

        for segment in LaTeXSegmenter.segments(source) {
            switch segment {
            case .text(let text):
                prose += text
            case .inline(_, let raw):
                prose += raw
            case .display(let latex, let raw):
                flushProse()
                blocks.append(.display(latex: latex, raw: raw))
            }
        }
        flushProse()
        if blocks.isEmpty { blocks.append(.prose(source)) }
        return blocks
    }

    fileprivate enum Block {
        case paragraph(String)
        case heading(Int, String)              // level, text
        case code(String, String)              // language, content
        case listItem(String, String, Int)     // marker (`•`, `1.`, `☐`), text, depth
        case thematicBreak                     // `---` between sections
        case quote(String)                     // `>` lines, already merged
        case xmlBlock(String)                  // raw XML/tag content
        case table([String], [[String]], [TableAlignment])  // headers, rows, alignments
    }

    /// Anchored: at most nine digits (CommonMark) then `.` or `)` and a space.
    fileprivate static func listItem(in line: String) -> (marker: String, text: String, indent: Int)? {
        let indent = leadingIndent(of: line)
        let body = line.drop { $0 == " " || $0 == "\t" }
        if body.hasPrefix("- ") || body.hasPrefix("* ") {
            let text = String(body.dropFirst(2))
            if let box = taskBox(in: text) { return (box.marker, box.text, indent) }
            return ("•", text, indent)
        }
        guard let match = body.range(of: "^[0-9]{1,9}[.)] ", options: .regularExpression) else {
            return nil
        }
        return (String(body[match]).trimmingCharacters(in: .whitespaces),
                String(body[match.upperBound...]), indent)
    }

    /// Spaces before the first mark on the line; a tab counts as four.
    fileprivate static func leadingIndent(of line: String) -> Int {
        var n = 0
        for c in line {
            if c == " " { n += 1 } else if c == "\t" { n += 4 } else { break }
        }
        return n
    }

    /// A break INSIDE a paragraph. TextKit starts a new paragraph at every
    /// `\n`, and a new paragraph takes the first-line indent (the margin) and a
    /// paragraph's worth of air — so an item's own second line would leave the
    /// list it belongs to.
    fileprivate static let softBreak = "\u{2028}"

    /// A checklist's boxes, which read at the weight of the text rather than a
    /// bullet's: they are the item's state, not its punctuation.
    fileprivate static let taskBoxes: Set<String> = ["\u{25A1}", "\u{2611}"]

    /// `[ ]` or `[x]` right after the marker is a checkbox, not text.
    private static func taskBox(in text: String) -> (marker: String, text: String)? {
        guard text.count >= 4, text.hasPrefix("["), text.dropFirst(2).hasPrefix("] ") else { return nil }
        switch text[text.index(text.startIndex, offsetBy: 1)] {
        case " ": return ("\u{25A1}", String(text.dropFirst(4)))
        case "x", "X": return ("\u{2611}", String(text.dropFirst(4)))
        default: return nil
        }
    }

    /// Three or more of one mark, alone on the line.
    fileprivate static func isThematicBreak(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard let mark = trimmed.first, mark == "-" || mark == "*" || mark == "_" else { return false }
        guard trimmed.allSatisfy({ $0 == mark || $0 == " " }) else { return false }
        return trimmed.filter { $0 == mark }.count >= 3
    }

    /// A list's depth comes from the STEPS it takes, not from a count of
    /// spaces: models write two or four for the same one level, and a list
    /// that starts indented is still at its own top.
    fileprivate struct ListDepth {
        /// Past this an outline is deeper than the column can show, so further
        /// levels share an indent rather than walking off the right edge. The
        /// stack still tracks the real structure, so coming back out lands
        /// where it should.
        static let maxLevel = 5

        private var stops: [Int] = []

        mutating func level(forIndent indent: Int) -> Int {
            while let last = stops.last, indent < last { stops.removeLast() }
            if let last = stops.last {
                if indent > last { stops.append(indent) }
            } else {
                stops.append(indent)
            }
            return min(stops.count - 1, Self.maxLevel)
        }

        mutating func reset() { stops.removeAll() }
    }

    /// `>` alone is a blank line inside a quote and keeps the block open.
    fileprivate static func quoteBody(in line: String) -> String? {
        if line.hasPrefix("> ") { return String(line.dropFirst(2)) }
        if line == ">" { return "" }
        return nil
    }

    fileprivate static func parseBlocks(source: String) -> [Block] {
        var blocks: [Block] = []
        let lines = source.components(separatedBy: "\n")
        var i = 0
        var depth = ListDepth()

        while i < lines.count {
            let line = lines[i]

            // XML-like tag block for model-specific tags (<plan>, <pad>, <thinking>, etc.)
            // Only match known model tags — NOT standard HTML tags like <head>, <div>, <meta>.
            if let match = line.range(of: "^<([a-zA-Z_]+)>", options: .regularExpression) {
                let tag = String(line[match]).dropFirst().dropLast() // extract tag name
                guard Self.modelTags.contains(String(tag)) else {
                    // Not a model tag — fall through to normal paragraph handling
                    i += 1
                    let text = line.trimmingCharacters(in: .whitespaces)
                    if !text.isEmpty { blocks.append(.paragraph(text)) }
                    continue
                }
                let closeTag = "</\(tag)>"
                let isHidden = Self.hiddenTags.contains(String(tag))
                if line.contains(closeTag) {
                    // Single-line tag block
                    if !isHidden { blocks.append(.xmlBlock(line)) }
                    i += 1
                    continue
                }
                // Multi-line: collect until closing tag (or EOF for unclosed)
                var xmlLines: [String] = [line]
                i += 1
                while i < lines.count {
                    xmlLines.append(lines[i])
                    if lines[i].contains(closeTag) {
                        i += 1
                        break
                    }
                    i += 1
                }
                if !isHidden {
                    blocks.append(.xmlBlock(xmlLines.joined(separator: "\n")))
                }
                continue
            }

            // Standalone model tags like <pad><pad><pad>
            if line.hasPrefix("<") && line.contains(">") && !line.hasPrefix("<http") {
                let stripped = line.trimmingCharacters(in: .whitespaces)
                if stripped.range(of: "^(<[a-zA-Z_/]+>\\s*)+$", options: .regularExpression) != nil {
                    // Only treat as XML block if ALL tags are model tags
                    let tagNames = stripped.components(separatedBy: ">")
                        .compactMap { $0.components(separatedBy: "<").last?.replacingOccurrences(of: "/", with: "") }
                        .filter { !$0.isEmpty }
                    if tagNames.allSatisfy({ Self.modelTags.contains($0) }) {
                        blocks.append(.xmlBlock(stripped))
                        i += 1
                        continue
                    }
                }
            }

            // Fenced code block
            if line.hasPrefix("```") {
                let lang = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var code: [String] = []
                i += 1
                while i < lines.count && !lines[i].hasPrefix("```") {
                    code.append(lines[i])
                    i += 1
                }
                i += 1 // skip closing ```
                blocks.append(.code(lang, code.joined(separator: "\n")))
                continue
            }

            // Heading
            if line.hasPrefix("#") {
                let level = line.prefix(while: { $0 == "#" }).count
                if level <= 6 {
                    let text = String(line.dropFirst(level)).trimmingCharacters(in: .whitespaces)
                    if !text.isEmpty {
                        blocks.append(.heading(level, text))
                        i += 1
                        continue
                    }
                }
            }

            // Table (GFM pipe table, or the whitespace-aligned pseudo-table
            // smaller models emit without GFM syntax) — checked before
            // list-item/paragraph so a `- ` inside a cell or numbered header
            // doesn't get misread as a list marker.
            if let table = MarkdownTable.parse(lines: lines, start: i) {
                blocks.append(.table(table.headers, table.rows, table.alignments))
                i = table.end
                continue
            }

            // Consecutive `>` lines are one quote (models mark every line).
            if quoteBody(in: line) != nil {
                var quoted: [String] = []
                while i < lines.count, let body = quoteBody(in: lines[i]) {
                    quoted.append(body)
                    i += 1
                }
                blocks.append(.quote(quoted.joined(separator: "\n")))
                continue
            }

            // A rule, before the list check: `- - -` is a break, not an item.
            if isThematicBreak(line) {
                blocks.append(.thematicBreak)
                i += 1
                continue
            }

            // List item, with the lines indented under it: a second line, or a
            // second paragraph, belongs to the item rather than to the margin.
            if let item = listItem(in: line) {
                // Any other block ended the list, so its depth starts again.
                if case .some(.listItem) = blocks.last {} else { depth.reset() }
                var text = item.text
                i += 1
                while i < lines.count {
                    // One blank line may sit inside an item, before its second
                    // paragraph; two end it.
                    let blank = lines[i].trimmingCharacters(in: .whitespaces).isEmpty
                    let at = blank ? i + 1 : i
                    guard at < lines.count else { break }
                    let next = lines[at]
                    let trimmed = next.trimmingCharacters(in: .whitespaces)
                    guard !trimmed.isEmpty,
                          leadingIndent(of: next) > item.indent,
                          listItem(in: next) == nil,
                          !isThematicBreak(next),
                          quoteBody(in: trimmed) == nil,
                          !trimmed.hasPrefix("```"), !trimmed.hasPrefix("#"),
                          !trimmed.hasPrefix("|"), !trimmed.hasPrefix("<")
                    else { break }
                    text += (blank ? softBreak + softBreak : softBreak) + trimmed
                    i = at + 1
                }
                blocks.append(.listItem(item.marker, text, depth.level(forIndent: item.indent)))
                continue
            }

            // Empty line — skip
            if line.trimmingCharacters(in: .whitespaces).isEmpty {
                i += 1
                continue
            }

            // Paragraph — collect consecutive non-empty lines
            var para: [String] = [line]
            i += 1
            while i < lines.count {
                let next = lines[i]
                // A paragraph ends where any block begins: models skip the
                // blank line before a list.
                if next.trimmingCharacters(in: .whitespaces).isEmpty ||
                   next.hasPrefix("#") || next.hasPrefix("```") ||
                   listItem(in: next) != nil ||
                   quoteBody(in: next) != nil ||
                   next.hasPrefix("<") ||
                   next.trimmingCharacters(in: .whitespaces).hasPrefix("|") {
                    break
                }
                para.append(next)
                i += 1
            }
            blocks.append(.paragraph(para.joined(separator: "\n")))
        }

        return blocks
    }

    // MARK: NSAttributedString assembly

    /// Rendered prose runs, keyed by source + appearance because inline math
    /// attachments are rasterized in the resolved label color.
    private static let renderCache: NSCache<NSString, NSAttributedString> = {
        let c = NSCache<NSString, NSAttributedString>()
        c.countLimit = 256
        return c
    }()

    /// Build the NSAttributedString fed to NSTextView. Public-static so the
    /// rendering path can be exercised by tests later if needed.
    static func attributedString(for source: String) -> NSAttributedString {
        attributedString(for: source, theme: .light)
    }

    static func attributedString(for source: String, theme: LaTeXTheme) -> NSAttributedString {
        // Everything baked into the string (fonts, leading) rides the key.
        let key = """
        \(theme.rawValue)\u{0}\(ChatMetrics.transcriptFontSize)\u{0}\
        \(ChatMetrics.compactMode)\u{0}\(source)
        """ as NSString
        if let hit = renderCache.object(forKey: key) { return hit }
        let built = buildAttributedString(for: source, theme: theme)
        renderCache.setObject(built, forKey: key)
        return built
    }

    /// Rendered blocks (paragraphs, headings, list items, tables, quotes, rules, code).
    /// Caching every settled block avoids O(N²) inline markdown + LaTeX re-parsing on each
    /// streaming flush while keeping one `NSTextView` so selections survive streaming.
    private static let blockCache: NSCache<NSString, NSAttributedString> = {
        let c = NSCache<NSString, NSAttributedString>()
        c.countLimit = 1024
        return c
    }()

    private static func buildAttributedString(
        for source: String,
        theme: LaTeXTheme
    ) -> NSAttributedString {
        let result = NSMutableAttributedString()
        let blocks = parseBlocks(source: source)

        func isItem(_ index: Int) -> Bool {
            guard index >= 0, index < blocks.count else { return false }
            if case .listItem = blocks[index] { return true }
            return false
        }

        let fontSize = ChatMetrics.transcriptFontSize
        let codeFontSize = ChatMetrics.transcriptCodeFontSize
        let compact = ChatMetrics.compactMode

        for (idx, block) in blocks.enumerated() {
            // Items are their own blocks and carry their own newline; the
            // spacer only opens and closes the list.
            if idx > 0, !(isItem(idx) && isItem(idx - 1)) { result.append(blockSpacer()) }
            let blockKey: NSString
            switch block {
            case .table, .quote, .thematicBreak:
                // Include `idx`: each text table/quote is its own NSTextTable identity.
                blockKey = "\(idx)\u{0}\(theme.rawValue)\u{0}\(fontSize)\u{0}\(compact)\u{0}\(block)" as NSString
            case .listItem:
                blockKey = "li\u{0}\(isItem(idx + 1))\u{0}\(theme.rawValue)\u{0}\(fontSize)\u{0}\(compact)\u{0}\(block)" as NSString
            case .code:
                blockKey = "cd\u{0}\(theme.rawValue)\u{0}\(codeFontSize)\u{0}\(compact)\u{0}\(block)" as NSString
            case .paragraph, .heading, .xmlBlock:
                blockKey = "bl\u{0}\(theme.rawValue)\u{0}\(fontSize)\u{0}\(compact)\u{0}\(block)" as NSString
            }
            if let hit = blockCache.object(forKey: blockKey) {
                result.append(hit)
                continue
            }
            let start = result.length
            switch block {
            case .paragraph(let text):
                // Leading + a real gap after each paragraph (single-newline
                // "**Label.** text" runs the models love are paragraphs too).
                let p = NSMutableParagraphStyle()
                p.lineHeightMultiple = ChatMetrics.proseLineHeightMultiple
                p.paragraphSpacing = 8
                let para = NSMutableAttributedString(attributedString: renderInline(text, theme: theme))
                para.addAttribute(.paragraphStyle, value: p,
                                  range: NSRange(location: 0, length: para.length))
                result.append(para)

            case .heading(let level, let text):
                // Scaled from the body size, so raising the reading size
                // raises the headings with it instead of flattening them.
                let base = ChatMetrics.transcriptFontSize
                let size: CGFloat = level == 1 ? base + 5 : level == 2 ? base + 3 : base + 1
                let p = NSMutableParagraphStyle()
                p.paragraphSpacingBefore = 10
                p.paragraphSpacing = 2
                p.lineHeightMultiple = ChatMetrics.proseLineHeightMultiple
                let heading = NSMutableAttributedString(
                    attributedString: renderInline(text, theme: theme, fontSize: size)
                )
                let full = NSRange(location: 0, length: heading.length)
                heading.addAttributes([
                    .font: NSFont.systemFont(ofSize: size, weight: .bold),
                    .paragraphStyle: p,
                ], range: full)
                result.append(heading)

            case .code(_, let content):
                let p = NSMutableParagraphStyle()
                p.paragraphSpacingBefore = 4
                p.paragraphSpacing = 4
                // Its own gutter, so the tinted block stands off the text.
                p.firstLineHeadIndent = 8
                p.headIndent = 8
                p.tailIndent = -8
                // Less air than prose — a listing wants rows.
                p.lineHeightMultiple = ChatMetrics.codeLineHeightMultiple
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.monospacedSystemFont(ofSize: ChatMetrics.transcriptCodeFontSize, weight: .regular),
                    .backgroundColor: NSColor.textBackgroundColor.blended(withFraction: 0.85, of: .black) ?? NSColor.darkGray,
                    .foregroundColor: NSColor(white: 0.92, alpha: 1.0),
                    .paragraphStyle: p,
                ]
                let code = NSMutableAttributedString(string: content, attributes: attrs)
                linkifyBareUrls(code)
                result.append(code)

            case .listItem(let marker, let text, let level):
                let bullet = NSAttributedString(string: marker + " ", attributes: [
                    .font: NSFont.systemFont(ofSize: ChatMetrics.transcriptFontSize),
                    .foregroundColor: taskBoxes.contains(marker)
                        ? NSColor.labelColor : NSColor.secondaryLabelColor,
                ])
                let p = NSMutableParagraphStyle()
                // One step per level; the hanging indent hangs off the marker's
                // own width, so wrapped lines and the item's own second line
                // line up under its text.
                let step = CGFloat(level) * ChatMetrics.listIndentStep
                p.firstLineHeadIndent = step
                p.headIndent = step + bullet.size().width.rounded(.up)
                p.lineHeightMultiple = ChatMetrics.proseLineHeightMultiple
                // Tight between items, a paragraph's worth after the last.
                p.paragraphSpacing = isItem(idx + 1) ? 4 : 8
                let inline = renderInline(text, theme: theme)
                let combined = NSMutableAttributedString()
                combined.append(bullet)
                combined.append(inline)
                // No block spacer between items, so the item ends itself.
                if isItem(idx + 1) { combined.append(NSAttributedString(string: "\n")) }
                combined.addAttribute(.paragraphStyle, value: p, range: NSRange(location: 0, length: combined.length))
                result.append(combined)

            case .thematicBreak:
                // A rule is a bordered block for the same reason the quote bar
                // is one: an attributed string has no "line across here".
                let table = NSTextTable()
                table.numberOfColumns = 1
                let cell = NSTextTableBlock(table: table, startingRow: 0, rowSpan: 1,
                                            startingColumn: 0, columnSpan: 1)
                cell.setContentWidth(100, type: .percentageValueType)
                cell.setWidth(1, type: .absoluteValueType, for: .border, edge: .minY)
                cell.setBorderColor(NSColor.separatorColor, for: .minY)
                cell.setWidth(8, type: .absoluteValueType, for: .margin, edge: .minY)
                cell.setWidth(8, type: .absoluteValueType, for: .margin, edge: .maxY)
                let p = NSMutableParagraphStyle()
                p.textBlocks = [cell]
                // The cell needs something to hold; at 1pt the rule is the
                // only thing with height.
                result.append(NSAttributedString(string: "\u{00A0}", attributes: [
                    .font: NSFont.systemFont(ofSize: 1),
                    .paragraphStyle: p,
                ]))

            case .table(let headers, let rows, let alignments):
                result.append(renderTable(headers: headers, rows: rows, alignments: alignments, theme: theme))

            case .quote(let text):
                // The bar is a one-cell `NSTextTable` with a leading border:
                // an attributed string has no "rule beside this paragraph".
                let table = NSTextTable()
                table.numberOfColumns = 1
                let cell = NSTextTableBlock(table: table, startingRow: 0, rowSpan: 1,
                                            startingColumn: 0, columnSpan: 1)
                cell.setContentWidth(100, type: .percentageValueType)
                cell.setWidth(3, type: .absoluteValueType, for: .border, edge: .minX)
                cell.setBorderColor(NSColor.separatorColor, for: .minX)
                // A text block ignores paragraph spacing: air is the cell's
                // margin. Vertical padding is lopsided because the extra
                // leading sits above the letters.
                cell.setWidth(10, type: .absoluteValueType, for: .padding, edge: .minX)
                cell.setWidth(0, type: .absoluteValueType, for: .padding, edge: .minY)
                cell.setWidth(8, type: .absoluteValueType, for: .padding, edge: .maxY)
                cell.setWidth(6, type: .absoluteValueType, for: .margin, edge: .minY)
                cell.setWidth(6, type: .absoluteValueType, for: .margin, edge: .maxY)

                let p = NSMutableParagraphStyle()
                p.textBlocks = [cell]
                p.lineHeightMultiple = ChatMetrics.proseLineHeightMultiple
                p.paragraphSpacing = 4
                let quoted = NSMutableAttributedString(attributedString: renderInline(text, theme: theme))
                let range = NSRange(location: 0, length: quoted.length)
                quoted.addAttribute(.paragraphStyle, value: p, range: range)
                quoted.addAttribute(.foregroundColor, value: NSColor.secondaryLabelColor, range: range)
                result.append(quoted)

            case .xmlBlock(let content):
                let p = NSMutableParagraphStyle()
                p.firstLineHeadIndent = 8
                p.headIndent = 8
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: AppType.monospaced(.subheadline),
                    .foregroundColor: NSColor.systemPurple,
                    .backgroundColor: NSColor.systemPurple.withAlphaComponent(0.10),
                    .paragraphStyle: p,
                ]
                result.append(NSAttributedString(string: content, attributes: attrs))

            }
            blockCache.setObject(result.attributedSubstring(from: NSRange(location: start, length: result.length - start)),
                                 forKey: blockKey)
        }
        return result
    }

    /// Render a table as an `NSTextTable` run appended directly into the
    /// message's continuous attributed string, so drag-selection and copy
    /// span prose and table cells together like every other block instead of
    /// stopping at the table's edge. `NSTextTable` has no "tight to content"
    /// sizing mode — every column is a percentage of the available width —
    /// so columns are weighted by content length
    /// reading column.
    ///
    /// Cell content is rendered through `renderCell`, memoized by cell text
    /// - a table's earlier rows/cells don't change once streamed, only the
    /// actively-growing last cell does, so this amortizes the per-cell
    /// markdown/LaTeX-segmentation cost to near zero after the first full
    /// render instead of repeating it for every unchanged cell on every
    /// token.
    private static let cellRenderCache: NSCache<NSString, NSAttributedString> = {
        let c = NSCache<NSString, NSAttributedString>()
        c.countLimit = 2048
        return c
    }()

    private static func renderCell(_ text: String, theme: LaTeXTheme, bold: Bool) -> NSAttributedString {
        let key = "\(theme.rawValue)\u{0}\(bold)\u{0}\(text)" as NSString
        if let hit = cellRenderCache.object(forKey: key) { return hit }
        let rendered = renderInline(text, theme: theme, weight: bold ? .semibold : .regular)
        cellRenderCache.setObject(rendered, forKey: key)
        return rendered
    }

    private static func renderTable(
        headers: [String],
        rows: [[String]],
        alignments: [TableAlignment],
        theme: LaTeXTheme
    ) -> NSAttributedString {
        let result = NSMutableAttributedString()
        let cols = headers.count
        guard cols > 0 else { return result }

        let table = NSTextTable()
        table.numberOfColumns = cols
        let fractions = MarkdownTable.columnFractions(headers: headers, rows: rows)
        let dividerColor = NSColor.separatorColor
        // A tint of the page toward the ink: thinning a label colour only
        // darkens, in both appearances.
        let headerFill = NSColor.textBackgroundColor
            .blended(withFraction: 0.05, of: .labelColor) ?? .quaternaryLabelColor

        func textAlignment(_ column: Int) -> NSTextAlignment {
            guard column < alignments.count else { return .left }
            switch alignments[column] {
            case .left: return .left
            case .right: return .right
            case .center: return .center
            }
        }

        // `NSTextTable` has no frame of its own: the outline is the edge cells'
        // borders. Only `.maxY` between rows, or a neighbour's `.minY` doubles
        // the line.
        let outlineWeight: CGFloat = 1
        let rowRuleWeight: CGFloat = 0.5
        let lastRow = rows.count   // header is row 0

        func appendRow(_ cells: [String], rowIndex: Int, bold: Bool) {
            for column in 0..<cols {
                let text = column < cells.count ? cells[column] : ""
                let block = NSTextTableBlock(
                    table: table, startingRow: rowIndex, rowSpan: 1,
                    startingColumn: column, columnSpan: 1
                )
                block.setContentWidth(Double(fractions[column]) * 100, type: .percentageValueType)
                block.setWidth(6, type: .absoluteValueType, for: .padding)

                if rowIndex == 0 {
                    block.backgroundColor = headerFill
                    block.setBorderColor(dividerColor, for: .minY)
                    block.setWidth(outlineWeight, type: .absoluteValueType, for: .border, edge: .minY)
                    // A text table ignores the previous paragraph's spacing:
                    // air above is a margin on the first row.
                    block.setWidth(10, type: .absoluteValueType, for: .margin, edge: .minY)
                }
                if rowIndex == lastRow {
                    block.setWidth(10, type: .absoluteValueType, for: .margin, edge: .maxY)
                }
                block.setBorderColor(dividerColor, for: .maxY)
                block.setWidth(rowIndex == lastRow || rowIndex == 0 ? outlineWeight : rowRuleWeight,
                               type: .absoluteValueType, for: .border, edge: .maxY)

                // No rules between columns.
                if column == 0 {
                    block.setBorderColor(dividerColor, for: .minX)
                    block.setWidth(outlineWeight, type: .absoluteValueType, for: .border, edge: .minX)
                }
                if column == cols - 1 {
                    block.setBorderColor(dividerColor, for: .maxX)
                    block.setWidth(outlineWeight, type: .absoluteValueType, for: .border, edge: .maxX)
                }
                let pStyle = NSMutableParagraphStyle()
                pStyle.textBlocks = [block]
                pStyle.alignment = textAlignment(column)
                let cell = NSMutableAttributedString(attributedString: renderCell(text, theme: theme, bold: bold))
                cell.append(NSAttributedString(string: "\n"))
                cell.addAttribute(.paragraphStyle, value: pStyle, range: NSRange(location: 0, length: cell.length))
                result.append(cell)
            }
        }

        appendRow(headers, rowIndex: 0, bold: true)
        for (index, row) in rows.enumerated() {
            appendRow(row, rowIndex: index + 1, bold: false)
        }
        return result
    }

    /// One-and-a-half blank lines between blocks. Encoded as a `\n` with extra
    /// paragraph spacing so tall blocks don't collapse.
    private static func blockSpacer() -> NSAttributedString {
        let p = NSMutableParagraphStyle()
        p.paragraphSpacing = 8
        return NSAttributedString(string: "\n", attributes: [
            .font: NSFont.systemFont(ofSize: 6),
            .paragraphStyle: p,
        ])
    }

    /// Render an inline span by delegating to AttributedString's markdown parser
    /// (handles `**bold**`, `_italic_`, `` `code` ``, `[link](url)`). Falls back
    /// to a plain-text NSAttributedString if the parse fails. Returned string
    /// carries the body font and a dynamic foreground color so the rendering
    /// flips correctly between light and dark modes — Foundation's converter
    /// can leave `**bold**` and link spans with a baked-in `NSColor` that
    /// doesn't adapt, so we overwrite missing-or-static colors with
    /// `.labelColor` (links keep their dynamic `linkColor`).
    private struct InlineMathReplacement {
        let marker: String
        let latex: String
        let raw: String
    }
    /// A streaming reply rebuilds its whole string per flush while only its
    /// last block changed; every earlier block's inline render is a hit here.
    private static let inlineRenderCache: NSCache<NSString, NSAttributedString> = {
        let c = NSCache<NSString, NSAttributedString>()
        c.countLimit = 4096
        return c
    }()

    static func renderInline(
        _ text: String,
        theme: LaTeXTheme,
        weight: NSFont.Weight = .regular,
        fontSize: CGFloat = ChatMetrics.transcriptFontSize
    ) -> NSAttributedString {
        let key = "\(theme.rawValue)\u{0}\(weight.rawValue)\u{0}\(fontSize)\u{0}\(text)" as NSString
        if let hit = inlineRenderCache.object(forKey: key) { return hit }
        let built = NSAttributedString(attributedString:
            buildInline(text, theme: theme, weight: weight, fontSize: fontSize))
        inlineRenderCache.setObject(built, forKey: key)
        return built
    }

    private static func buildInline(
        _ text: String,
        theme: LaTeXTheme,
        weight: NSFont.Weight,
        fontSize: CGFloat
    ) -> NSAttributedString {
        let bodyFont = NSFont.systemFont(ofSize: fontSize, weight: weight)
        let prepared = inlineMathPlaceholders(in: text)
        var result = markdownAttributedString(prepared.source)

        let located = prepared.replacements.compactMap { replacement -> (InlineMathReplacement, NSRange)? in
            let range = (result.string as NSString).range(of: replacement.marker)
            return range.location == NSNotFound ? nil : (replacement, range)
        }
        // Foundation should preserve private-use marker scalars. If a future
        // parser version does not, keep every source byte visible instead of
        // silently dropping an equation.
        if located.count != prepared.replacements.count {
            result = markdownAttributedString(text)
            applyInlineTypography(to: result, bodyFont: bodyFont)
            linkifyBareUrls(result)
            return result
        }

        applyInlineTypography(to: result, bodyFont: bodyFont)
        for (replacement, range) in located.reversed() {
            let inherited = result.attributes(at: range.location, effectiveRange: nil)
            let rendered = InlineLaTeXRenderer.attributedAttachment(
                latex: replacement.latex,
                raw: replacement.raw,
                theme: theme,
                fontSize: fontSize
            )
            let inserted: NSMutableAttributedString
            if let rendered {
                inserted = NSMutableAttributedString(attributedString: rendered)
            } else {
                inserted = NSMutableAttributedString(string: replacement.raw)
            }
            inserted.addAttributes(
                inherited,
                range: NSRange(location: 0, length: inserted.length)
            )
            result.replaceCharacters(in: range, with: inserted)
        }
        linkifyBareUrls(result)
        return result
    }

    private static func inlineMathPlaceholders(
        in text: String
    ) -> (source: String, replacements: [InlineMathReplacement]) {
        var source = ""
        var replacements: [InlineMathReplacement] = []

        for segment in LaTeXSegmenter.segments(text) {
            switch segment {
            case .text(let value):
                source += value
            case .display(_, let raw):
                // Display equations are split into their own SwiftUI view by
                // latexBlocks(in:). Direct renderer callers keep them literal.
                source += raw
            case .inline(let latex, let raw):
                var marker = "\u{E000}mlxlatex\(replacements.count)\u{E001}"
                while text.contains(marker) || source.contains(marker) {
                    marker += "x"
                }
                source += marker
                replacements.append(InlineMathReplacement(marker: marker, latex: latex, raw: raw))
            }
        }
        return (source, replacements)
    }

    private static func markdownAttributedString(_ text: String) -> NSMutableAttributedString {
        if let attr = try? AttributedString(
            markdown: text,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return NSMutableAttributedString(attr)
        }
        return NSMutableAttributedString(string: text)
    }

    private static func applyInlineTypography(
        to result: NSMutableAttributedString,
        bodyFont: NSFont
    ) {
        let full = NSRange(location: 0, length: result.length)
        // Default font for any character that didn't pick up an explicit font
        // from the markdown parser.
        result.enumerateAttribute(.font, in: full, options: []) { value, range, _ in
            if value == nil {
                result.addAttribute(.font, value: bodyFont, range: range)
            }
        }
        // Force a dynamic foreground for every non-link span. AttributedString's
        // markdown→NSAttributedString bridge sometimes inserts `NSColor.black`
        // for bold/italic — that reads fine in light mode but is invisible on
        // a dark bubble background. Walk the whole string and replace any
        // foreground that's NOT explicitly the dynamic linkColor with
        // labelColor (which adapts).
        result.enumerateAttribute(.foregroundColor, in: full, options: []) { value, range, _ in
            // Spans inside a link keep linkColor; everything else gets labelColor.
            let isLink = result.attribute(.link, at: range.location, effectiveRange: nil) != nil
            if isLink {
                result.addAttribute(.foregroundColor, value: NSColor.linkColor, range: range)
                return
            }
            // If the existing color is already dynamic-equal-to-labelColor we
            // can leave it; checking via `==` handles both the missing case
            // (value nil) and the static-black case Foundation often picks.
            if let existing = value as? NSColor,
               existing.isEqual(NSColor.labelColor) {
                return
            }
            result.addAttribute(.foregroundColor, value: NSColor.labelColor, range: range)
        }
        // `~~struck~~` arrives as an intent, like bold and inline code do.
        result.enumerateAttribute(.inlinePresentationIntent, in: full, options: []) { value, range, _ in
            guard isStruckThrough(value) else { return }
            result.addAttribute(.strikethroughStyle, value: NSUnderlineStyle.single.rawValue, range: range)
        }
        tintInlineCode(result, bodyFont: bodyFont)
    }

    /// The intent crosses the `AttributedString` bridge as an `NSNumber`.
    private static func isStruckThrough(_ value: Any?) -> Bool {
        if let intent = value as? InlinePresentationIntent { return intent.contains(.strikethrough) }
        if let number = value as? NSNumber {
            return InlinePresentationIntent(rawValue: number.uintValue).contains(.strikethrough)
        }
        return false
    }

    /// Inline code is found by `inlinePresentationIntent`, never by the font:
    /// `NSFont.monospacedSystemFont` does not advertise the `.monoSpace` trait.
    private static func tintInlineCode(_ result: NSMutableAttributedString, bodyFont: NSFont) {
        let full = NSRange(location: 0, length: result.length)
        let mono = NSFont.monospacedSystemFont(ofSize: ChatMetrics.transcriptCodeFontSize,
                                               weight: .regular)
        result.enumerateAttributes(in: full, options: []) { attrs, range, _ in
            guard isInlineCode(attrs[.inlinePresentationIntent]),
                  // A fenced block sets its own ground and its own colours.
                  attrs[.backgroundColor] == nil
            else { return }
            // A marker, not `.backgroundColor` (that paints the whole line
            // fragment): `IntrinsicTextView` draws the ground itself.
            result.addAttributes([.font: mono, .inlineCodeGround: true], range: range)
        }
    }

    /// The intent crosses the `AttributedString` bridge as an `NSNumber` of the
    /// option set's raw value, not as the Swift type.
    private static func isInlineCode(_ value: Any?) -> Bool {
        if let intent = value as? InlinePresentationIntent { return intent.contains(.code) }
        if let number = value as? NSNumber {
            return InlinePresentationIntent(rawValue: number.uintValue).contains(.code)
        }
        return false
    }

    /// Shared detector — creating an NSDataDetector is not free and renderInline
    /// runs many times per second while streaming.
    private static let urlDetector = try? NSDataDetector(
        types: NSTextCheckingResult.CheckingType.link.rawValue
    )

    /// Add `.link` attributes for http(s) URLs the markdown parser left
    /// unlinked. CommonMark autolinks a bare `http://…` but NOT one inside a
    /// code span — and models love `` `http://localhost:3000` `` — so a URL
    /// would flicker clickable mid-stream (before the closing backtick
    /// arrives) then go dead once the span completes. NSDataDetector handles
    /// boundaries and trailing punctuation; only http/https matches are
    /// linkified (no bare-domain or mailto surprises), and spans that already
    /// carry a link (e.g. from `[text](url)`) are left untouched. Display
    /// styling comes from the text view's `linkTextAttributes`.
    private static func linkifyBareUrls(_ result: NSMutableAttributedString) {
        guard let detector = urlDetector else { return }
        let full = NSRange(location: 0, length: result.length)
        for match in detector.matches(in: result.string, range: full) {
            guard let url = match.url,
                  let scheme = url.scheme?.lowercased(),
                  scheme == "http" || scheme == "https" else { continue }
            var alreadyLinked = false
            result.enumerateAttribute(.link, in: match.range, options: []) { value, _, stop in
                if value != nil {
                    alreadyLinked = true
                    stop.pointee = true
                }
            }
            if !alreadyLinked {
                result.addAttribute(.link, value: url, range: match.range)
            }
        }
    }

}

/// A complete display equation is its own horizontally scrollable surface.
fileprivate struct DisplayLaTeXView: View {
    let latex: String
    let raw: String
    let theme: LaTeXTheme

    private var fontSize: CGFloat { ChatMetrics.transcriptFontSize + 4 }

    var body: some View {
        if let math = LaTeXRenderer.render(latex, theme: theme, fontSize: fontSize, display: true) {
            ScrollView(.horizontal) {
                Image(nsImage: math.image)
                    .accessibilityLabel(Text(verbatim: latex))
                    .padding(.vertical, 2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contextMenu {
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(raw, forType: .string)
                } label: { Text("Copy Equation")
                    .font(.app(.body)) }
            }
        } else {
            SelectableMarkdownNSText(attributed: NSAttributedString(
                string: raw,
                attributes: [
                    .font: NSFont.systemFont(ofSize: ChatMetrics.transcriptFontSize),
                    .foregroundColor: NSColor.labelColor,
                ]
            ))
        }
    }
}

extension NSAttributedString.Key {
    /// Marks an inline code span; `IntrinsicTextView` draws the ground.
    static let inlineCodeGround = NSAttributedString.Key("MLXInlineCodeGround")
}

// MARK: - SelectableMarkdownNSText (NSTextView wrapper)

/// NSViewRepresentable around an NSTextView. NSTextView is the only AppKit text
/// surface that natively supports drag-selection across an arbitrarily styled
/// attributed string, which is what we need so users can highlight an entire
/// assistant message — paragraphs, list items, code blocks, tables — in one
/// motion and copy the lot. The view reports its intrinsic content size to
/// SwiftUI so layout in a VStack works without forcing a fixed height.
fileprivate struct SelectableMarkdownNSText: NSViewRepresentable {
    let attributed: NSAttributedString

    func makeNSView(context: Context) -> IntrinsicTextView {
        let tv = IntrinsicTextView()
        tv.isEditable = false
        tv.isSelectable = true
        tv.drawsBackground = false
        tv.textContainerInset = .zero
        tv.textContainer?.lineFragmentPadding = 0
        tv.textContainer?.widthTracksTextView = true
        tv.isVerticallyResizable = true
        tv.isHorizontallyResizable = false
        tv.autoresizingMask = [.width]
        // Match the surrounding bubble's text color when no explicit foreground
        // is set on a span (e.g. plain paragraphs).
        tv.textColor = .labelColor
        tv.linkTextAttributes = [
            .foregroundColor: NSColor.linkColor,
            .underlineStyle: NSUnderlineStyle.single.rawValue,
            .cursor: NSCursor.pointingHand,
        ]
        tv.show(attributed)
        return tv
    }

    func updateNSView(_ nsView: IntrinsicTextView, context: Context) {
        nsView.show(attributed)
    }
}

extension NSAttributedString {
    /// Where the first paragraph `new` changes begins. A rebuilt text table counts
    /// as changed from its first cell, because its cells must share one object.
    fileprivate func unchangedPrefix(of new: NSAttributedString) -> Int {
        func blocks(_ attributes: [Key: Any]) -> [NSTextBlock] {
            (attributes[.paragraphStyle] as? NSParagraphStyle)?.textBlocks ?? []
        }
        let limit = min(length, new.length)
        var same = 0
        while same < limit {
            var here = NSRange(), there = NSRange()
            let old = attributes(at: same, effectiveRange: &here)
            let next = new.attributes(at: same, effectiveRange: &there)
            guard (old as NSDictionary).isEqual(to: next), blocks(old).elementsEqual(blocks(next), by: ===) else { break }
            same = min(NSMaxRange(here), NSMaxRange(there), limit)
        }
        let a = string as NSString, b = new.string as NSString
        var i = 0
        while i < same, a.character(at: i) == b.character(at: i) { i += 1 }
        return a.paragraphRange(for: NSRange(location: i, length: 0)).location
    }
}

/// Where an inline-code span's ground is drawn: one rect per line the span
/// occupies, each ending at that line's last visible glyph.
///
/// Not `enumerateEnclosingRects`, which is SELECTION geometry: a span that
/// continues on the next line takes its first fragment all the way to the
/// container's trailing edge, and the tint ran to the right margin.
enum InlineCodeGround {
    static func rects(forGlyphRange glyphs: NSRange,
                      layoutManager: NSLayoutManager,
                      in container: NSTextContainer) -> [NSRect] {
        guard glyphs.length > 0, let text = layoutManager.textStorage?.string as NSString? else { return [] }
        var rects: [NSRect] = []
        layoutManager.enumerateLineFragments(forGlyphRange: glyphs) { _, _, _, lineGlyphs, _ in
            let onThisLine = NSIntersectionRange(lineGlyphs, glyphs)
            guard onThisLine.length > 0 else { return }
            // The space a line breaks at belongs to the line, and tinting
            // it is what reaches the margin.
            var chars = layoutManager.characterRange(forGlyphRange: onThisLine, actualGlyphRange: nil)
            while chars.length > 0,
                  let last = text.substring(with: NSRange(location: chars.upperBound - 1, length: 1)).unicodeScalars.first,
                  CharacterSet.whitespacesAndNewlines.contains(last) {
                chars.length -= 1
            }
            guard chars.length > 0 else { return }
            let visible = layoutManager.glyphRange(forCharacterRange: chars, actualCharacterRange: nil)
            guard visible.length > 0 else { return }
            rects.append(layoutManager.boundingRect(forGlyphRange: visible, in: container))
        }
        return rects
    }
}

/// NSTextView that reports its laid-out height as its intrinsic content size,
/// so embedding it in SwiftUI's layout system "just works" — no manual height
/// binding required.
fileprivate final class IntrinsicTextView: NSTextView {
    /// Answering costs a full `ensureLayout` of the run, and auto-layout asks
    /// several times per pass — so the answer is cached until something that can
    /// actually change it happens.
    private var cachedHeight: CGFloat?

    /// What `show` was last given; the storage itself substitutes fonts.
    private var shown = NSAttributedString()

    /// Replaces from the first changed paragraph, so a streaming reply lays out only
    /// its end and a selection above it stays.
    func show(_ attributed: NSAttributedString) {
        guard let textStorage, attributed !== shown, !attributed.isEqual(to: shown) else { return }
        let keep = shown.unchangedPrefix(of: attributed)
        textStorage.replaceCharacters(
            in: NSRange(location: keep, length: textStorage.length - keep),
            with: attributed.attributedSubstring(from: NSRange(location: keep, length: attributed.length - keep)))
        shown = attributed
        invalidateIntrinsicContentSize()
    }

    override var intrinsicContentSize: NSSize {
        if let cachedHeight { return NSSize(width: NSView.noIntrinsicMetric, height: cachedHeight) }
        guard let lm = layoutManager, let tc = textContainer else {
            return super.intrinsicContentSize
        }
        lm.ensureLayout(for: tc)
        let height = ceil(lm.usedRect(for: tc).height)
        cachedHeight = height
        return NSSize(width: NSView.noIntrinsicMetric, height: height)
    }

    override func invalidateIntrinsicContentSize() {
        cachedHeight = nil
        super.invalidateIntrinsicContentSize()
    }

    /// Inline-code grounds go under the glyphs, at the font's own band rather
    /// than the line fragment a `.backgroundColor` attribute would fill.
    override func draw(_ dirtyRect: NSRect) {
        drawInlineCodeGrounds()
        super.draw(dirtyRect)
    }

    private func drawInlineCodeGrounds() {
        guard let layoutManager, let textContainer, let textStorage else { return }
        let origin = textContainerOrigin
        // Same tint as a table header.
        let fill = NSColor.textBackgroundColor
            .blended(withFraction: 0.05, of: .labelColor) ?? .quaternaryLabelColor
        fill.setFill()

        textStorage.enumerateAttribute(.inlineCodeGround,
                                       in: NSRange(location: 0, length: textStorage.length),
                                       options: []) { value, range, _ in
            guard value != nil else { return }
            let font = textStorage.attribute(.font, at: range.location,
                                             effectiveRange: nil) as? NSFont
            let band = ((font?.ascender ?? 10) - (font?.descender ?? -3)) + 2
            let glyphs = layoutManager.glyphRange(forCharacterRange: range,
                                                  actualCharacterRange: nil)
            for rect in InlineCodeGround.rects(forGlyphRange: glyphs,
                                               layoutManager: layoutManager,
                                               in: textContainer) {
                var box = rect.offsetBy(dx: origin.x, dy: origin.y)
                if box.height > band {
                    box = box.insetBy(dx: 0, dy: (box.height - band) / 2)
                }
                // Flipped view: extra height grows downward.
                box = box.insetBy(dx: -4, dy: 0)
                box.size.height += 4
                NSBezierPath(roundedRect: box, xRadius: 3, yRadius: 3).fill()
            }
        }
    }

    override func didChangeText() {
        super.didChangeText()
        invalidateIntrinsicContentSize()
    }

    override func copy(_ sender: Any?) {
        let range = selectedRange()
        guard range.length > 0, let textStorage else {
            super.copy(sender)
            return
        }

        var containsLaTeX = false
        textStorage.enumerateAttribute(.mlxLaTeXSource, in: range) { value, _, stop in
            if value != nil {
                containsLaTeX = true
                stop.pointee = true
            }
        }
        guard containsLaTeX else {
            super.copy(sender)
            return
        }

        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(
            LaTeXCopyText.string(from: textStorage, range: range),
            forType: .string
        )
    }

    override func setFrameSize(_ newSize: NSSize) {
        // This view WRAPS, so only a width change can alter its height.
        // Invalidating on any frame change fed the height we ourselves just
        // reported straight back in as a fresh invalidation — layout, invalidate,
        // layout again, several times per frame.
        let widthChanged = abs(newSize.width - frame.width) > 0.5
        super.setFrameSize(newSize)
        if widthChanged { invalidateIntrinsicContentSize() }
    }
}

// MARK: - GrowingTextEditor (editable, auto-growing, scrollable composer)

/// Pure layout math for the auto-growing composer. Factored out of the
/// NSViewRepresentable so it is unit-testable (the view itself is not).
enum ComposerLayout {
    /// Clamp the editor height between `minLines` and `maxLines` worth of text.
    /// Returns the height SwiftUI frames the editor at, plus whether the content
    /// overflows the cap (so the inner scroll view scrolls — the behavior the
    /// old `TextField(axis: .vertical)` never had).
    static func resolve(contentHeight: CGFloat,
                        lineHeight: CGFloat,
                        minLines: Int,
                        maxLines: Int,
                        verticalInset: CGFloat) -> (height: CGFloat, scrolls: Bool) {
        let lo = max(1, minLines)
        let hi = max(lo, maxLines)
        let minH = lineHeight * CGFloat(lo) + verticalInset
        let maxH = lineHeight * CGFloat(hi) + verticalInset
        let natural = contentHeight + verticalInset
        let clamped = Swift.max(minH, Swift.min(natural, maxH))
        return (clamped, natural > maxH + 0.5)
    }
}

/// What a Return keypress does in the composer. Mirrors the prior `.onKeyPress`
/// contract: Shift+Return is always a newline; a bare Return sends only when
/// idle, and is otherwise swallowed (never a stray newline mid-generation).
/// `.steer`: the chat is generating, so the text becomes a note for the
/// agent's next step rather than a second send.
enum ComposerReturnAction: Equatable {
    case send, steer, newline, ignore
    /// The field is mid-input-method-composition; Return belongs to that.
    case confirmMarkedText
}

/// What an Escape keypress does in the composer. `.pass` hands the key back to
/// AppKit rather than swallowing it — with no turn to stop, Escape still has
/// its platform meaning here.
enum ComposerEscapeAction: Equatable { case stop, pass }

/// A key the composer offers to the "/" menu before handling it itself.
enum ComposerKeyCommand { case up, down, accept, cancel }

enum ComposerKey {
    /// `hasMarkedText`: Enter is also the input method's confirm key, so a
    /// mid-composition Return outranks every other arm. `canSteer`: a busy
    /// chat steers instead of sending; the edit bubble leaves it false.
    static func onReturn(shift: Bool, isIdle: Bool, canSteer: Bool = false,
                         hasMarkedText: Bool = false) -> ComposerReturnAction {
        if hasMarkedText { return .confirmMarkedText }
        if shift { return .newline }
        if isIdle { return .send }
        return canSteer ? .steer : .ignore
    }

    /// Whether an external write may replace what the field holds: mid
    /// composition the binding is the STALE side, and assigning it drops the
    /// unconfirmed string the user is looking at on every redraw.
    static func shouldAdoptExternalText(field: String, bound: String,
                                        hasMarkedText: Bool) -> Bool {
        !hasMarkedText && field != bound
    }

    /// The empty-field example line, and only on a field the user actually
    /// sees as empty: the binding carries no marked text, so emptiness
    /// alone is blind to an in-progress composition.
    static func showsPlaceholder(_ text: String, hasMarkedText: Bool) -> Bool {
        text.isEmpty && !hasMarkedText
    }

    /// Escape stops the reply being written, and does nothing otherwise.
    ///
    /// This runs from `cancelOperation(_:)` — the RESPONDER CHAIN — not from a
    /// `.keyboardShortcut(.cancelAction)`. Key equivalents are offered the
    /// keystroke first, so the edit bubble's Cancel and the tool-approval
    /// sheet's Deny keep Escape whenever they are on screen, and the composer
    /// only sees it when neither is. That ordering is the whole reason this
    /// is not a hidden button like ⌘R regenerate.
    static func onEscape(isGenerating: Bool) -> ComposerEscapeAction {
        isGenerating ? .stop : .pass
    }

    /// Whether an in-place message edit is submittable — the ONE gate the Save
    /// button and the Return key both read. A resubmit drops the old reply and
    /// everything after it, so a blanked draft must not be able to spend that:
    /// the edit field feeds this to `onReturn`'s `isIdle`, which turns a bare
    /// Return on nothing into `.ignore` rather than a send.
    static func editCanSubmit(_ draft: String) -> Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}

/// A direct line to the composer's field, for what its text binding cannot carry.
final class ComposerHandle {
    fileprivate weak var coordinator: GrowingTextEditor.Coordinator?

    /// Ends a live composition, keeping what it spells. Nil when there is none.
    func commitComposition() -> String? {
        guard let tv = coordinator?.textView, tv.hasMarkedText() else { return nil }
        tv.unmarkText()
        tv.inputContext?.discardMarkedText()
        return tv.string
    }

    /// Puts another draft in the field. The undo history belongs to the one leaving.
    func swapDraft(to text: String) {
        guard let coordinator, let tv = coordinator.textView else { return }
        tv.string = text
        tv.setSelectedRange(NSRange(location: (text as NSString).length, length: 0))
        coordinator.undoManager.removeAllActions()
        coordinator.recomputeHeight()
    }
}

/// Editable, auto-growing, scrollable text input backed by NSTextView in an
/// NSScrollView. SwiftUI's `TextField(axis: .vertical)` re-lays out the whole
/// string on every edit (janky on a big paste) and exposes no scroller (the
/// mouse wheel does nothing past the line limit). TextKit handles large text
/// natively and the scroll view gives real mouse-wheel scrolling.
struct GrowingTextEditor: NSViewRepresentable {
    @Binding var text: String
    @Binding var isFocused: Bool
    @Binding var measuredHeight: CGFloat
    var font: NSFont = .preferredFont(forTextStyle: .body)
    var minLines: Int = 1
    var maxLines: Int = 15
    var isIdle: Bool
    var canSteer: Bool = false
    var handle: ComposerHandle?
    /// Fires when the input method starts or stops holding marked text in
    /// the field. `text` never carries an unconfirmed string and
    /// `textDidChange` waits for the commit, so the binding is blind here.
    var onMarkedTextChanged: (Bool) -> Void = { _ in }
    var onSend: () -> Void
    /// Escape, from the responder chain. Defaults to nothing so a field that
    /// has no use for the key leaves it to AppKit.
    var onCancel: () -> Bool = { false }
    /// ↑ / ↓, with WHERE THE CARET IS — the composer recalls earlier messages,
    /// but only from the edge of the text, so the keys keep moving the caret
    /// inside a multi-line draft (`ComposerHistory`). Returning false hands the
    /// key back to AppKit. Defaults to nothing: the in-place message editor has
    /// no history to walk.
    var onArrow: (ComposerHistory.Direction, _ caretAtStart: Bool, _ caretAtEnd: Bool) -> Bool = { _, _, _ in false }
    /// Keys the "/" menu wants first. Returns true when it consumed one — the
    /// editor's own Return handling, Escape and arrow recall only run when
    /// nothing above claimed the key.
    var onKeyCommand: (ComposerKeyCommand) -> Bool = { _ in false }

    /// Read from the SAME constants the placeholder overlay reads — the two
    /// are related only by arithmetic nobody's type system checks.
    let inset = NSSize(width: ComposerTextMetrics.containerInsetWidth,
                       height: ComposerTextMetrics.containerInsetHeight)

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = false
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.verticalScrollElasticity = .allowed

        let tv = ComposerTextView()
        tv.delegate = context.coordinator
        tv.isEditable = context.environment.isEnabled
        tv.isSelectable = true
        tv.isRichText = false
        tv.allowsUndo = true
        tv.drawsBackground = false
        tv.font = font
        tv.textColor = .labelColor
        tv.insertionPointColor = .labelColor
        tv.textContainerInset = inset
        tv.isVerticallyResizable = true
        tv.isHorizontallyResizable = false
        tv.textContainer?.widthTracksTextView = true
        tv.textContainer?.lineFragmentPadding = ComposerTextMetrics.lineFragmentPadding
        tv.autoresizingMask = [.width]
        tv.string = text
        tv.onBecomeFocus = { [weak c = context.coordinator] in c?.setFocus(true) }
        tv.onResignFocus = { [weak c = context.coordinator] in c?.setFocus(false) }
        tv.onMarkedTextChanged = { [weak c = context.coordinator] marked in c?.parent.onMarkedTextChanged(marked) }

        scroll.documentView = tv
        context.coordinator.textView = tv
        handle?.coordinator = context.coordinator
        DispatchQueue.main.async { context.coordinator.recomputeHeight() }
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let tv = scroll.documentView as? ComposerTextView else { return }
        context.coordinator.parent = self
        // External text changes (e.g. cleared on send) without clobbering an
        // in-progress edit at the same value.
        if ComposerKey.shouldAdoptExternalText(field: tv.string, bound: text,
                                               hasMarkedText: tv.hasMarkedText()) {
            tv.string = text
            // Caret to the END of whatever was just put in the field. Setting
            // `string` collapses the selection to the front, which after a
            // history recall means typing lands BEFORE the recalled message and
            // ↓ (which arms at the end) can never walk back out of it.
            tv.setSelectedRange(NSRange(location: (text as NSString).length, length: 0))
            context.coordinator.recomputeHeight()
        }
        let enabled = context.environment.isEnabled
        if tv.isEditable != enabled { tv.isEditable = enabled }
        // Drive AppKit first-responder from the SwiftUI focus mirror — on the
        // EDGE of a request, never on its level.
        //
        // This ran on every update while `isFocused` was true, which made the
        // field impossible to leave: `onResignFocus` publishes the cleared flag
        // ASYNCHRONOUSLY, so any update in between saw a still-true flag and a
        // text view that no longer had the keyboard, and handed it straight
        // back. `isFocused` is set true on appear and again whenever a turn goes
        // idle, and nothing ever cleared it, so the composer held the keyboard
        // for the life of the window — and ⌘⌫ read "the user is typing" forever
        // (live 2026-08-12).
        if isFocused != context.coordinator.appliedFocus {
            context.coordinator.appliedFocus = isFocused
            if isFocused, tv.window != nil, tv.window?.firstResponder !== tv {
                DispatchQueue.main.async { tv.window?.makeFirstResponder(tv) }
            }
        }
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: GrowingTextEditor
        weak var textView: ComposerTextView?
        /// The last focus REQUEST this view acted on, so `updateNSView` can
        /// tell "focus me" from "you are still notionally focused" — see the
        /// note there.
        var appliedFocus = false
        /// The field's own, so clearing it leaves the window's history alone.
        let undoManager = UndoManager()
        init(_ parent: GrowingTextEditor) { self.parent = parent }

        func undoManager(for view: NSTextView) -> UndoManager? { undoManager }

        func textDidChange(_ notification: Notification) {
            guard let tv = textView else { return }
            if parent.text != tv.string { parent.text = tv.string }
            recomputeHeight()
        }

        func textView(_ textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
            // The "/" skill menu gets FIRST REFUSAL on every key it navigates
            // with, and only a menu that is actually open claims one. When it
            // declines, the composer's own bindings below run unchanged — so
            // Escape still stops a reply and ↑/↓ still walk history whenever
            // the menu is closed. Order matters both ways: an open menu that
            // let Escape through would stop the generation instead of closing
            // itself, and arrows reaching history would scroll the transcript
            // out from under the highlighted row.
            switch commandSelector {
            case #selector(NSResponder.moveUp(_:)):
                if parent.onKeyCommand(.up) { return true }
            case #selector(NSResponder.moveDown(_:)):
                if parent.onKeyCommand(.down) { return true }
            case #selector(NSResponder.insertTab(_:)):
                if parent.onKeyCommand(.accept) { return true }
            case #selector(NSResponder.cancelOperation(_:)):
                if parent.onKeyCommand(.cancel) { return true }
            default:
                break
            }
            // Escape. Reached only when no `.cancelAction` key equivalent is on
            // screen to claim it first — see ComposerKey.onEscape.
            if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
                return parent.onCancel()
            }
            // ↑ / ↓ recall earlier messages, but the caret position is what
            // decides — a draft is regularly several lines tall, and swallowing
            // the arrows inside one would make it uneditable. The rule needs
            // both edges, so both are measured here rather than inferred: the
            // caret is at the start and the end simultaneously in an empty
            // field, which is the state the walk arms from.
            if commandSelector == #selector(NSResponder.moveUp(_:))
                || commandSelector == #selector(NSResponder.moveDown(_:)) {
                let selection = textView.selectedRange()
                let length = (textView.string as NSString).length
                let collapsed = selection.length == 0
                return parent.onArrow(
                    commandSelector == #selector(NSResponder.moveUp(_:)) ? .up : .down,
                    collapsed && selection.location == 0,
                    collapsed && selection.location == length)
            }
            guard commandSelector == #selector(NSResponder.insertNewline(_:)) else { return false }
            let marked = textView.hasMarkedText()
            // Return picks the highlighted command when the menu is open —
            // it must not send a half-typed "/mus", nor steal Enter from an
            // input method mid-composition.
            if !marked, parent.onKeyCommand(.accept) { return true }
            let shift = NSApp.currentEvent?.modifierFlags.contains(.shift) ?? false
            switch ComposerKey.onReturn(shift: shift, isIdle: parent.isIdle,
                                        canSteer: parent.canSteer,
                                        hasMarkedText: marked) {
            case .newline:
                textView.insertNewlineIgnoringFieldEditor(self)
                return true
            case .send, .steer:
                // `onSend` reads the composer state itself and queues a
                // steering note while the chat generates.
                parent.onSend()
                return true
            case .ignore:
                return true
            case .confirmMarkedText:
                // Return belongs to the input method: hand it to AppKit's
                // default (what it does after committing is IME-dependent).
                return false
            }
        }

        func setFocus(_ value: Bool) {
            guard parent.isFocused != value else { return }
            DispatchQueue.main.async { self.parent.isFocused = value }
        }

        func recomputeHeight() {
            guard let tv = textView, let lm = tv.layoutManager, let tc = tv.textContainer else { return }
            lm.ensureLayout(for: tc)
            let content = lm.usedRect(for: tc).height
            let line = tv.font.map { $0.ascender - $0.descender + $0.leading } ?? 16
            let r = ComposerLayout.resolve(contentHeight: content,
                                           lineHeight: max(line, 12),
                                           minLines: parent.minLines,
                                           maxLines: parent.maxLines,
                                           verticalInset: parent.inset.height * 2)
            // Past the cap the scroll view owns overflow; below it the frame grows.
            if let scroll = tv.enclosingScrollView {
                scroll.hasVerticalScroller = r.scrolls
            }
            if abs(parent.measuredHeight - r.height) > 0.5 {
                DispatchQueue.main.async { self.parent.measuredHeight = r.height }
            }
        }
    }
}

/// NSTextView that reports focus transitions so SwiftUI's `inputFocused` mirror
/// stays accurate — the Cmd+V "attach from clipboard" monitor reads it.
final class ComposerTextView: NSTextView {
    var onBecomeFocus: (() -> Void)?
    var onResignFocus: (() -> Void)?
    /// The only channel by which SwiftUI learns about composition — every
    /// input-method entry point reports the state AFTER the superclass ran,
    /// which is when `hasMarkedText` flips.
    var onMarkedTextChanged: ((Bool) -> Void)?
    override func setMarkedText(_ markedString: Any, selectedRange: NSRange,
                                replacementRange: NSRange) {
        super.setMarkedText(markedString, selectedRange: selectedRange,
                            replacementRange: replacementRange)
        onMarkedTextChanged?(hasMarkedText())
    }
    override func unmarkText() {
        super.unmarkText()
        onMarkedTextChanged?(hasMarkedText())
    }
    override func insertText(_ insertString: Any, replacementRange: NSRange) {
        super.insertText(insertString, replacementRange: replacementRange)
        onMarkedTextChanged?(hasMarkedText())
    }
    override func becomeFirstResponder() -> Bool {
        let ok = super.becomeFirstResponder()
        if ok { onBecomeFocus?() }
        return ok
    }
    override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok { onResignFocus?() }
        return ok
    }
}
