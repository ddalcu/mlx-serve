import SwiftUI
import AppKit
import UniformTypeIdentifiers

/// The composer's GLP control: what is steering this conversation, and the
/// popover that changes it. The choice itself lives on the session; this view
/// resolves it against the model's own default and vector list.
struct GlpControl: View {
    @EnvironmentObject var server: ServerManager
    /// The model the next message goes to, as `/v1/models` spells it.
    let modelId: String?
    @Binding var choice: GlpChoice

    @State private var showPopover = false
    @State private var state: GlpModelState?
    @State private var loading = false
    @State private var loadError: String?
    @State private var saveError: String?
    @State private var notice: String?
    @State private var saving = false
    @State private var addPath = ""
    /// The row whose Remove is waiting for its confirm step.
    @State private var confirmRemove: String?
    /// What turning the toggle back on restores. Per conversation (the control
    /// is `.id(sessionId)`), and `.auto` after a relaunch.
    @State private var restore: GlpChoice = .auto

    /// `/props` is the loaded model's list; use it until `GET /v1/glp` answers
    /// for the model this conversation actually names.
    private var props: GlpProps? {
        guard let modelId, modelId == server.residentChatModel?.name else { return nil }
        return server.glpProps
    }

    private var vectors: [GlpVector] { state?.vectors ?? props?.vectors ?? [] }
    private var modelDefault: GlpDefault? { state?.defaultVector ?? props?.defaultVector }
    /// The first entry is the model's default; a broken entry has no id to name.
    private var defaultEntry: GlpVector? {
        vectors.first(where: \.isDefault) ?? vectors.first(where: { $0.id != nil })
    }
    private var listed: Bool { state != nil || props != nil }
    private var takesVectors: Bool { state?.takesVectors ?? true }

    private var effective: GlpEffective {
        choice.effective(modelDefault: modelDefault, vectors: vectors, listed: listed)
    }

    /// A model that takes vectors always offers a way to start: pick one when none is listed.
    private var canSteer: Bool { takesVectors }

    /// A default that changed is saved, and the model is loading again to take it.
    private var reloading: Bool { state?.reload == .reloading }

    private var refreshKey: String { "\(modelId ?? "")|\(server.status)" }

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
        .help("GLP steering for this chat. Click to choose a vector and its strength.")
        .task(id: refreshKey) {
            if server.status == .running {
                await refresh()
            } else {
                state = nil
            }
        }
        .onChange(of: modelId) { _, _ in
            state = nil
            loadError = nil
        }
    }

    // MARK: - Chip

    private var label: some View {
        HStack(spacing: 4) {
            marker
            Text(effective.label)
                .font(.app(.caption, weight: .medium))
                .lineLimit(1)
            if effective.isSteered, let name = effective.name {
                Text(name)
                    .font(.app(.caption))
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: 120, alignment: .leading)
            }
            if effective.isAuto {
                Text("auto")
                    .font(.app(.caption2))
                    .foregroundStyle(.secondary)
            }
        }
        .foregroundStyle(chipTextColor)
        .padding(.horizontal, 8)
        .frame(minHeight: ChatMetrics.composerIconSize)
        .background(chipFill)
        .overlay(Capsule().strokeBorder(chipBorder, lineWidth: 1))
        .clipShape(Capsule())
        .contentShape(Capsule())
    }

    private var marker: some View {
        Circle()
            .strokeBorder(markerColor, lineWidth: 1.5)
            .background(Circle().fill(effective.isSteered ? markerColor : Color.clear))
            .frame(width: 7, height: 7)
    }

    private var markerColor: Color {
        if effective.isProblem { return .orange }
        return effective.isSteered ? .green : .secondary
    }

    private var chipTextColor: Color {
        if effective.isProblem { return .primary }
        return effective.isSteered ? .primary : .secondary
    }

    private var chipFill: Color {
        if effective.isProblem { return Color.orange.opacity(0.15) }
        return effective.isSteered ? Color.green.opacity(0.15) : Color.secondary.opacity(0.12)
    }

    private var chipBorder: Color {
        if effective.isProblem { return Color.orange.opacity(0.45) }
        return effective.isSteered ? Color.green.opacity(0.45) : Color.clear
    }

    // MARK: - Popover

    private var popover: some View {
        VStack(alignment: .leading, spacing: 12) {
            steeringSection
            Divider()
            vectorsSection
            Divider()
            addSection
            Divider()
            strengthSection
            Divider()
            footer
        }
        .padding(14)
        .frame(width: 340)
        .onAppear { Task { await refresh() } }
    }

    private var steeringSection: some View {
        HStack(spacing: 8) {
            Text("Steering").font(.app(.body))
            Text(reloading ? "Reloading…" : effective.isChecking ? "Checking…" : effective.isSteered ? "On" : "Off")
                .font(.app(.body, weight: .medium))
                .foregroundStyle(reloading || effective.isSteered ? Color.green : Color.secondary)
            Spacer()
            Toggle("", isOn: steeringBinding)
                .labelsHidden()
                .toggleStyle(.switch)
                .disabled(effective.isChecking || !canSteer)
        }
    }

    @ViewBuilder
    private var vectorsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Vectors for this model")
                .font(.app(.caption))
                .foregroundStyle(.secondary)
            Text("The first is the model's default. Pick one for this conversation.")
                .font(.app(.caption))
                .foregroundStyle(.secondary)
            if loading && vectors.isEmpty {
                ProgressView().controlSize(.small)
            } else if !takesVectors {
                Text("This model does not take GLP vectors.")
                    .font(.app(.callout))
                    .foregroundStyle(.secondary)
            } else if vectors.isEmpty {
                Text("No vectors for this model yet.")
                    .font(.app(.callout))
                    .foregroundStyle(.secondary)
            } else {
                ForEach(vectors, id: \.stableId) { vector in
                    vectorRow(vector)
                }
            }
            if let loadError {
                Text(loadError).font(.app(.caption)).foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if effective.isMissing {
                Text("This conversation uses a GLP vector that is not available for this model. Choose another, or turn steering off.")
                    .font(.app(.caption))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Turn steering off") { choice = .off }
                    .buttonStyle(.plain)
                    .font(.app(.caption))
                    .foregroundStyle(.orange)
            }
        }
    }

    private func vectorRow(_ vector: GlpVector) -> some View {
        HStack(spacing: 6) {
            Button {
                select(vector)
            } label: {
                Image(systemName: isSelected(vector) ? "largecircle.fill.circle" : "circle")
                    .font(.app(.callout))
                    .foregroundStyle(isSelected(vector) ? Color.accentColor : Color.secondary)
            }
            .buttonStyle(.plain)
            .disabled(vector.id == nil)

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 4) {
                    Text(vector.name)
                        .font(.app(.callout))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    if vector.isDefault {
                        Text("default")
                            .font(.app(.caption2))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Color.secondary.opacity(0.15))
                            .clipShape(Capsule())
                    }
                }
                if let problem = vector.problemLabel {
                    Text(problem)
                        .font(.app(.caption))
                        .foregroundStyle(.orange)
                        .lineLimit(2)
                } else {
                    Text(vector.layersLabel)
                        .font(.app(.caption))
                        .foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 4)
            if !vector.isDefault {
                Button("Make default") {
                    Task { await makeDefault(vector) }
                }
                .buttonStyle(.plain)
                .font(.app(.caption))
                .disabled(saving || server.status != .running || vector.id == nil)
            }
            removeControl(vector)
        }
    }

    @ViewBuilder
    private func removeControl(_ vector: GlpVector) -> some View {
        if confirmRemove == vector.stableId {
            HStack(spacing: 4) {
                Button("Remove") {
                    confirmRemove = nil
                    Task { await remove(vector) }
                }
                .buttonStyle(.plain)
                .font(.app(.caption))
                .foregroundStyle(.red)
                Button("Cancel") { confirmRemove = nil }
                    .buttonStyle(.plain)
                    .font(.app(.caption))
            }
        } else {
            Button {
                confirmRemove = vector.stableId
            } label: {
                Image(systemName: "xmark")
                    .font(.app(.caption2, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Remove this vector")
            .disabled(saving || server.status != .running)
        }
    }

    private var addSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Add a vector for this model")
                .font(.app(.caption))
                .foregroundStyle(.secondary)
            HStack(spacing: 6) {
                TextField("Path to a .gguf vector", text: $addPath)
                    .textFieldStyle(.roundedBorder)
                    .font(.app(.caption))
                Button("Choose…") { pickVector() }
                    .buttonStyle(.plain)
                    .font(.app(.caption))
                Button("Add") {
                    Task { await add() }
                }
                .buttonStyle(.plain)
                .font(.app(.caption))
                .disabled(addPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                          || saving || server.status != .running || !takesVectors)
            }
            if saving { ProgressView().controlSize(.small) }
            if let saveError {
                Text(saveError)
                    .font(.app(.caption))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let notice {
                Text(notice)
                    .font(.app(.caption))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var strengthSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text("Strength").font(.app(.body))
                Slider(value: alphaBinding, in: 0...4, step: 0.1)
                Text(GlpChoice.formatAlpha(currentAlpha))
                    .font(.app(.body).monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .trailing)
            }
            Text("0 is the model without steering")
                .font(.app(.caption2))
                .foregroundStyle(.secondary)
        }
        .disabled(!alphaEnabled)
    }

    private var footer: some View {
        Text("GLP steers at inference without touching the weights. [More information about GLP direction steering on weightle.ss](https://weightle.ss)")
            .font(.app(.caption))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: - State

    private var steeringBinding: Binding<Bool> {
        Binding(get: { effective.isSteered }, set: { setSteering($0) })
    }

    private func setSteering(_ on: Bool) {
        if on {
            switch GlpTurnOnPlan.plan(choice: choice, modelDefault: modelDefault, vectors: vectors, listed: listed) {
            case .checking:
                return
            case .addVector:
                showPopover = true
                pickVector()
                return
            case .available:
                break
            }
            if effective.isMissing {
                // An unavailable stored id is cleared by the next available choice, never restored blindly.
                if modelDefault != nil {
                    choice = .auto
                } else if let first = defaultEntry, let id = first.id {
                    choice = .vector(id: id, alpha: first.alpha)
                } else {
                    choice = .auto
                }
                return
            }
            if case .off = choice {
                choice = restore
            }
            if case .auto = choice, modelDefault == nil, let first = defaultEntry, let id = first.id {
                choice = .vector(id: id, alpha: first.alpha)
            }
        } else {
            if case .off = choice {} else { restore = choice }
            choice = .off
        }
    }

    private var currentAlpha: Double {
        switch choice {
        case .vector(_, let alpha): return alpha
        case .auto, .off: return modelDefault?.alpha ?? defaultEntry?.alpha ?? 1.0
        }
    }

    private var alphaEnabled: Bool {
        guard choice != .off, !effective.isChecking, !effective.isMissing else { return false }
        return choice.vectorId != nil || modelDefault != nil || !vectors.isEmpty
    }

    private var alphaBinding: Binding<Double> {
        Binding(get: { currentAlpha }, set: { setAlpha($0) })
    }

    private func setAlpha(_ value: Double) {
        let clamped = min(4, max(0, (value * 10).rounded() / 10))
        switch choice {
        case .vector(let id, _):
            if id == defaultEntry?.id, clamped == defaultEntry?.alpha {
                choice = .auto
            } else {
                choice = .vector(id: id, alpha: clamped)
            }
        case .auto, .off:
            // Naming the default vector keeps the wire to the three-state model
            // instead of a bare alpha; stepping back to its own alpha is auto.
            guard let first = defaultEntry, let id = first.id else { return }
            choice = clamped == first.alpha ? .auto : .vector(id: id, alpha: clamped)
        }
    }

    private func isSelected(_ vector: GlpVector) -> Bool {
        guard let id = vector.id else { return false }
        if vector.isDefault { return choice == .auto || choice.vectorId == id }
        return choice.vectorId == id
    }

    private func select(_ vector: GlpVector) {
        if vector.isDefault {
            choice = .auto
        } else if let id = vector.id {
            choice = .vector(id: id, alpha: vector.alpha)
        }
    }

    // MARK: - Server

    private func refresh() async {
        guard server.status == .running, let modelId, !modelId.isEmpty else { return }
        loading = true
        loadError = nil
        defer { loading = false }
        do {
            state = try await server.api.fetchGlpState(port: server.port, model: modelId)
        } catch {
            loadError = message(for: error)
        }
    }

    private func save(_ requests: [GlpVectorRequest]) async -> GlpModelState? {
        guard let modelId else { return nil }
        saving = true
        saveError = nil
        notice = nil
        defer { saving = false }
        do {
            let result = try await server.api.saveGlpVectors(port: server.port, model: modelId,
                                                             vectors: requests)
            state = result
            notice = result.reload.notice
            if result.reload == .reloading {
                await settle()
            } else {
                await server.refreshStatus()
            }
            return result
        } catch {
            saveError = message(for: error)
            return nil
        }
    }

    /// Reads the model again until the reload a save started has ended: a long reply may hold the old default
    /// for a while, and `/props` only describes the model once it is resident again.
    private func settle() async {
        for _ in 0..<450 where reloading {
            try? await Task.sleep(for: .seconds(2))
            await refresh()
        }
        notice = nil
        await server.refreshStatus()
    }

    private func add() async {
        let path = addPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !path.isEmpty else { return }
        guard let result = await save(GlpVectorList.adding(path: path, to: vectors)) else { return }
        if let added = result.vectors.first(where: { $0.path == path }), let id = added.id {
            choice = .vector(id: id, alpha: added.alpha)
        }
        addPath = ""
    }

    private func remove(_ vector: GlpVector) async {
        let wasSelected = vector.id != nil && choice.vectorId == vector.id
        if await save(GlpVectorList.removing(path: vector.path, from: vectors)) != nil, wasSelected {
            choice = .auto
        }
    }

    private func makeDefault(_ vector: GlpVector) async {
        _ = await save(GlpVectorList.makingDefault(path: vector.path, in: vectors))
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
            addPath = url.path
        }
    }

    private func message(for error: Error) -> String {
        if case let APIError.badStatus(_, detail) = error { return detail }
        return error.localizedDescription
    }
}
