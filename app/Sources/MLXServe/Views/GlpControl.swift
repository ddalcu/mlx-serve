import SwiftUI
import AppKit
import UniformTypeIdentifiers

/// The composer's GLP control: what is steering this conversation, and the
/// popover that changes it. The choice itself lives on the session; this view
/// only resolves it against the server's launch default and loaded vectors.
struct GlpControl: View {
    @EnvironmentObject var server: ServerManager
    @Binding var choice: GlpChoice

    @State private var showPopover = false
    @State private var vectors: [GlpVector] = []
    /// Whether the server's list was read: only then may a stored id be called unloaded.
    @State private var listed = false
    @State private var loading = false
    @State private var loadError: String?
    @State private var addError: String?
    @State private var adding = false
    /// What turning the toggle back on restores. Per conversation (the control
    /// is `.id(sessionId)`), and `.auto` after a relaunch.
    @State private var restore: GlpChoice = .auto

    private var effective: GlpEffective {
        choice.effective(launch: server.glpDefault, vectors: vectors, listed: listed)
    }

    private var launchVector: GlpVector? {
        vectors.first(where: \.launch) ?? vectors.first
    }

    /// Something to steer with, or a stored vector that must still be
    /// switchable off after the server restarted without its vectors.
    private var canSteer: Bool { server.glpDefault != nil || !vectors.isEmpty || choice.vectorId != nil }

    var body: some View {
        Button {
            showPopover.toggle()
        } label: {
            label
        }
        .buttonStyle(.plain)
        .popover(isPresented: $showPopover, arrowEdge: .bottom) {
            popover
        }
        .help(L10n.text("GLP steering for this chat. Click to choose a vector and its strength."))
        .task(id: server.status) {
            if server.status == .running { await refresh() }
        }
    }

    private var label: some View {
        HStack(spacing: 4) {
            Image(systemName: "slider.horizontal.3")
                .font(.app(.caption2, weight: .semibold))
            Text(effective.label)
                .font(.app(.caption, weight: .medium))
                .lineLimit(1)
                .frame(maxWidth: 180, alignment: .leading)
            if effective.isAuto {
                Text("auto")
                    .font(.app(.caption2))
                    .foregroundStyle(.secondary)
            }
        }
        .foregroundStyle(effective.isSteered ? Color.primary : Color.secondary)
        .padding(.horizontal, 8)
        .frame(minHeight: ChatMetrics.composerIconSize)
        .background(Color.secondary.opacity(0.12))
        .clipShape(Capsule())
        .contentShape(Capsule())
    }

    // MARK: - Popover

    private var popover: some View {
        VStack(alignment: .leading, spacing: 12) {
            Toggle(isOn: steeringBinding) {
                Text("Steering").font(.app(.body))
            }
            .toggleStyle(.switch)
            .disabled(!canSteer)

            Divider()
            vectorList
            Divider()
            alphaRow
            Divider()
            addRow
            Text("GLP direction steering changes the model's behaviour at inference; the weights are untouched. [More information about GLP direction steering on weightle.ss](https://weightle.ss)")
                .font(.app(.caption))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(width: 320)
        .onAppear { Task { await refresh() } }
    }

    @ViewBuilder
    private var vectorList: some View {
        if loading && vectors.isEmpty {
            ProgressView().controlSize(.small)
        } else if vectors.isEmpty && server.glpDefault == nil {
            Text("No GLP vectors loaded.").font(.app(.callout)).foregroundStyle(.secondary)
        } else {
            VStack(alignment: .leading, spacing: 6) {
                // Once the list names the launch's vector, its row is the server default: one row, not two.
                if let launch = server.glpDefault, !vectors.contains(where: \.launch) {
                    vectorRow(title: "Server default",
                              detail: "layers \(launch.firstLayer)..\(launch.lastLayer)",
                              selected: choice == .auto,
                              badge: "launch") { choice = .auto }
                }
                ForEach(vectors) { vector in
                    vectorRow(title: vector.name,
                              detail: vector.layersLabel,
                              selected: choice.vectorId == vector.id || (vector.launch && choice == .auto),
                              badge: vector.launch ? "launch" : nil) {
                        // The launch's row follows the server default; any other names its vector.
                        if vector.launch { choice = .auto } else { select(vector) }
                    }
                }
            }
        }
        if let loadError {
            Text(loadError).font(.app(.caption)).foregroundStyle(.red)
        }
        if effective.isMissing {
            Text("The vector this chat names is not loaded on this server. Pick another, or turn steering off.")
                .font(.app(.caption))
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func vectorRow(title: String, detail: String, selected: Bool, badge: String?,
                           action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: selected ? "largecircle.fill.circle" : "circle")
                    .font(.app(.callout))
                    .foregroundStyle(selected ? Color.accentColor : Color.secondary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title).font(.app(.callout)).lineLimit(1)
                    Text(detail).font(.app(.caption)).foregroundStyle(.secondary)
                }
                Spacer(minLength: 4)
                if let badge {
                    Text(badge)
                        .font(.app(.caption2))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.secondary.opacity(0.15))
                        .clipShape(Capsule())
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var alphaRow: some View {
        HStack(spacing: 8) {
            Text("Strength").font(.app(.body))
            Spacer()
            Text(GlpChoice.formatAlpha(currentAlpha))
                .font(.app(.body).monospacedDigit())
                .foregroundStyle(.secondary)
            Stepper("", value: alphaBinding, in: 0...4, step: 0.1)
                .labelsHidden()
        }
        .disabled(!alphaEnabled)
    }

    private var addRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                pickVector()
            } label: {
                Label("Add a vector…", systemImage: "plus")
                    .font(.app(.body))
            }
            .disabled(adding || server.status != .running)
            if adding { ProgressView().controlSize(.small) }
            if let addError {
                Text(addError).font(.app(.caption)).foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - State

    private var steeringBinding: Binding<Bool> {
        Binding(get: { effective.isSteered }, set: { setSteering($0) })
    }

    private func setSteering(_ on: Bool) {
        if on {
            if case .off = choice {
                choice = restore
            } else if case .auto = choice, server.glpDefault == nil, let first = vectors.first {
                choice = .vector(id: first.id, alpha: first.alphaDefault)
            }
        } else {
            if case .off = choice {} else { restore = choice }
            choice = .off
        }
    }

    private var currentAlpha: Double {
        switch choice {
        case .vector(_, let alpha): return alpha
        case .auto, .off: return server.glpDefault?.alpha ?? launchVector?.alphaDefault ?? 1.0
        }
    }

    private var alphaEnabled: Bool {
        guard choice != .off else { return false }
        return choice.vectorId != nil || launchVector != nil
    }

    private var alphaBinding: Binding<Double> {
        Binding(get: { currentAlpha }, set: { setAlpha($0) })
    }

    private func setAlpha(_ value: Double) {
        let clamped = min(4, max(0, (value * 10).rounded() / 10))
        switch choice {
        case .vector(let id, _):
            choice = .vector(id: id, alpha: clamped)
        case .auto, .off:
            // The launch vector is the one the server applies; naming it keeps
            // the wire to the three-state model instead of a bare alpha.
            if let launch = launchVector { choice = .vector(id: launch.id, alpha: clamped) }
        }
    }

    private func select(_ vector: GlpVector) {
        let alpha = choice.vectorId == vector.id ? currentAlpha : vector.alphaDefault
        choice = .vector(id: vector.id, alpha: alpha)
    }

    // MARK: - Server

    private func refresh() async {
        guard server.status == .running else { return }
        loading = true
        loadError = nil
        defer { loading = false }
        do {
            vectors = try await server.api.fetchGlpVectors(port: server.port)
            listed = true
        } catch {
            loadError = message(for: error)
        }
    }

    private func pickVector() {
        let panel = OpenPanel.make()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [UTType(filenameExtension: "gguf") ?? .data]
        panel.message = "Choose a GLP vector (.gguf)"
        panel.prompt = "Add"
        AppActivation.beginPanel(panel) { response in
            guard response == .OK, let url = panel.url else { return }
            Task { await add(path: url.path) }
        }
    }

    private func add(path: String) async {
        adding = true
        addError = nil
        defer { adding = false }
        do {
            let vector = try await server.api.addGlpVector(port: server.port, path: path)
            if !vectors.contains(where: { $0.id == vector.id }) { vectors.append(vector) }
            await refresh()
            choice = .vector(id: vector.id, alpha: vector.alphaDefault)
        } catch {
            addError = message(for: error)
        }
    }

    private func message(for error: Error) -> String {
        if case let APIError.badStatus(_, detail) = error { return detail }
        return error.localizedDescription
    }
}
