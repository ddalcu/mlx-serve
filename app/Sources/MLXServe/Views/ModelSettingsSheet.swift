import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ModelSettingsRequest: Identifiable {
    let path: String
    let title: String
    var id: String { path }
}

/// Per-model context / KV quant / MTP (issue #269). Writes the server's
/// `model-settings.json`, then applies it per `ModelSettingsApply.plan`.
enum ModelSettingsApply {
    enum Plan { case saveOnly, refresh, reload, restart }

    /// The startup model restarts the server: a hot unload + load re-bills
    /// it under `--max-resident-mem`, which the launch load never paid.
    static func plan(serverRunning: Bool, loaded: Bool, isStartupModel: Bool, glpChanged: Bool = false) -> Plan {
        guard serverRunning else { return .saveOnly }
        guard loaded else { return glpChanged ? .refresh : .saveOnly }
        return isStartupModel ? .restart : .reload
    }

    /// MTP rows only where a head exists (unknown = older server, show);
    /// acceptance only while MTP is not Off and no DFlash drafter forces it exact.
    static func mtpRows(available: Bool?, mtp: Bool?, dflash: Bool = false) -> (mtp: Bool, acceptance: Bool) {
        let show = available ?? true
        return (show, show && mtp != false && !dflash)
    }

    /// The running server's row for the model at `path` (its id is the path's org/repo tail, or `name` when `path`
    /// resolved a symlink whose target folder has another basename).
    static func row(for path: String, name: String? = nil, in models: [ModelInfo]) -> ModelInfo? {
        // `NSString` path calls return UTF-16 strings, several times slower to compare.
        var path = path
        path.makeContiguousUTF8()
        return models.first { path.hasSuffix("/" + $0.name) || $0.name == path || (name != nil && $0.name == name) }
    }

    /// The engine picker's choices: Automatic ("") and what the server says can
    /// serve the pack, plus a stored choice it no longer lists (so it can be reset).
    /// Empty when there is nothing to pick.
    static func engineChoices(engines: [String], stored: String?) -> [String] {
        var out = engines
        if let stored, !out.contains(stored) { out.append(stored) }
        return out.count > 1 || stored != nil ? [""] + out : []
    }

    static func engineLabel(_ engine: String) -> String {
        switch engine {
        case "": return "Automatic"
        case "mlx": return "MLX (GPU)"
        case "ane": return "Neural Engine"
        case "llama": return "llama.cpp"
        case "splash": return "Splash (Metal 4)"
        case "sushi": return "Sushi"
        default: return engine
        }
    }

    /// The int8 prefill route: Prism Hadamard packs (Bonsai 2) and dense Qwen3.5/3.8 trunks, whose projections the
    /// engine tiles for its row lanes on M5 when a DFlash drafter binds.
    static func hasInt8PrefillRoute(modelType: String?) -> Bool {
        modelType == "prism_hadamard_qwen35" || int8PrefillByDefault(modelType: modelType)
    }

    /// Mirrors the qwen3_5 plugin: on by default for the tiled dense trunk, opt-in on Prism packs.
    static func int8PrefillByDefault(modelType: String?) -> Bool {
        ["qwen3_5", "qwen3_5_text", "minicpmv4_7"].contains(modelType ?? "")
    }

    /// LoopCD contrasts the passes of a looped model (Inkling 2 Mini).
    static func hasLoopCdRoute(modelType: String?) -> Bool {
        modelType == "inkling2_loop"
    }

    /// Whether the MLX-only rows (KV cache, expert streaming, prefill, config overrides, GLP) apply:
    /// not on a GGUF's engines, nor on Sushi or Splash, which manage their own KV and speculation.
    static func mlxRows(isGguf: Bool, engine: ServerEngine?, isStq: Bool) -> Bool {
        !isGguf && (engine.map { $0 != .sushi && $0 != .splash } ?? !isStq)
    }

    /// GGUF settings use the file key, but automatic drafter discovery runs in the registered folder.
    static func speculationDirectory(for path: String, local: LocalModel?, live: ModelInfo?, models: [LocalModel],
                                     settings: ModelSettingsFile, engineChoice: String?) -> String? {
        guard local?.kind != .drafter else { return nil }
        if !path.hasSuffix(".gguf"), local?.quantFile == nil {
            return mlxRows(isGguf: false, engine: live?.engine, isStq: local?.isStq == true) ? path : nil
        }
        // An unloaded server row reports what MLX can claim, before a forced embedded engine takes precedence.
        guard live?.engine == .mlxGguf, engineChoice == nil || engineChoice == "mlx",
              let local, local.name == live?.name, GgufQuant.shardCount(forName: (path as NSString).lastPathComponent) == nil,
              !models.contains(where: { $0.name == local.name && $0.path != path })
        else { return nil }
        let dir = (path as NSString).deletingLastPathComponent
        // lookupPack prefers the folder's entry over the file, so a shadowed edit would have no effect.
        return settings.override(for: dir) == nil ? dir : nil
    }

    /// The live row or the requested engine can change while the settings sheet is open.
    static func socketEdit(_ socket: DrafterSocket, initial: DrafterSocket, isGguf: Bool, directory: String?) -> DrafterSocket? {
        guard socket != initial, !isGguf || directory != nil else { return nil }
        return socket
    }

    static func writeSocket(_ socket: DrafterSocket, into o: inout ModelOverride, isGguf: Bool, gemPath: String?) {
        let mtp = o.mtp
        socket.write(into: &o, gemPath: gemPath)
        if isGguf { o.mtp = mtp }
    }

    /// What the server actually loaded, and whether drafts are byte-exact.
    static func speculationStatus(_ live: ModelInfo?) -> String? {
        guard let live, live.loaded else { return nil }
        let exact = live.specExact.map { $0 ? ", byte-exact" : ", not byte-exact" } ?? ""
        if live.drafterLoaded {
            let name = live.drafterPath.map { ($0 as NSString).lastPathComponent } ?? ""
            let suffix = name.isEmpty || name == DrafterGems.packFolder ? "" : " \(name)"
            return "Loaded: drafter\(suffix)\(exact)"
        }
        if live.mtpLoaded { return "Loaded: MTP head\(exact)" }
        return "Loaded without speculation"
    }

    /// The packs whose plugin declares `Caps.glp` (`qwen4_exp` and `deepseek_v41`).
    /// Keep equal to their `model_types`, and add a plugin here when it gains `Caps.glp`.
    static func hasGlpRoute(modelType: String?) -> Bool {
        ["qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "deepseek_v41"].contains(modelType ?? "")
    }

    static let glpBrowseURL = URL(string: "https://huggingface.co/models?library=gguf&sort=created&search=glp")!
}

struct ModelSettingsSheet: View {
    let request: ModelSettingsRequest
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var server: ServerManager
    @EnvironmentObject var downloads: DownloadManager
    @Environment(\.dismiss) private var dismiss

    @State private var override = ModelOverride()
    @State private var initialOverride = ModelOverride()
    @State private var settingsFile = ModelSettingsFile()
    @State private var inheritedGeneration = GenerationDefaults()
    @State private var addingCustom = false
    @State private var customKey = ""
    @State private var customValue = ""
    @State private var showGenerationDefaults = false
    /// The `config_overrides` box, as typed; `override.configOverrides` only takes it while it is valid.
    @State private var configText = ""
    @State private var busy = false
    /// The save reloads the model; the sheet stays up and shows the load until it is ready.
    @State private var reloading = false
    @State private var error: String?
    @State private var socket: DrafterSocket = .automatic
    @State private var initialSocket: DrafterSocket = .automatic
    @State private var modelGB: Double = 0
    /// The pack's drafter folder follows the eligible model directory.
    @State private var packDrafter: String?

    private var live: ModelInfo? {
        ModelSettingsApply.row(for: request.path, name: local?.name, in: server.allModels)
    }

    private var socketEdit: DrafterSocket? {
        ModelSettingsApply.socketEdit(socket, initial: initialSocket, isGguf: isGguf, directory: speculationDir)
    }

    private var plan: ModelSettingsApply.Plan {
        if !override.changesLoad(from: initialOverride) && socketEdit == nil { return .saveOnly }
        return ModelSettingsApply.plan(serverRunning: server.status == .running,
                                loaded: live?.loaded ?? false,
                                isStartupModel: server.currentModelPath == request.path,
                                glpChanged: override.glpPath != initialOverride.glpPath || override.glpEnabled != initialOverride.glpEnabled)
    }

    /// Why the typed alias cannot be saved, if it cannot.
    private var aliasError: String? {
        guard let a = override.alias else { return nil }
        if !ModelOverride.isValidAlias(a) { return "An alias has no spaces, @, / or quotes, and is not \"mlx-serve\"." }
        if let other = settingsFile.pathUsingAlias(a, except: request.path) {
            return "\"\(a)\" is already the alias of \((other as NSString).lastPathComponent)."
        }
        if server.allModels.contains(where: { $0.glpID == a || ($0.name == a && $0.name != live?.name) }) {
            return "\"\(a)\" is already the id of another model."
        }
        return nil
    }

    /// Why the typed `config_overrides` cannot be stored, if it cannot.
    private var configError: String? { ConfigOverrides.rejection(configText) }

    /// The rope recipe the server's plugin advertises for this model. The plugin decides which arch scales and
    /// how far; the sheet only offers what it is told.
    private var yarnRecipe: (json: String, window: Int)? {
        guard let live, live.loaded, let json = live.yarnOverrides, live.yarnWindow > 0 else { return nil }
        return (json, live.yarnWindow)
    }

    /// A running server answers from `/v1/models`; otherwise the app's own disk probe.
    private var mtpAvailable: Bool? {
        if let a = live?.mtpAvailable { return a }
        return appState.localModels.first { $0.path == request.path }?.hasMtpHead
    }

    /// llama.cpp reads only the context size from model-settings.json.
    private var isGguf: Bool {
        request.path.hasSuffix(".gguf") || local?.quantFile != nil
    }

    private var mlxRows: Bool {
        ModelSettingsApply.mlxRows(isGguf: isGguf, engine: live?.engine, isStq: local?.isStq == true)
    }

    private var speculationDir: String? {
        ModelSettingsApply.speculationDirectory(for: request.path, local: local, live: live, models: appState.localModels,
                                                 settings: settingsFile, engineChoice: override.engineChoice)
    }

    private var engineChoices: [String] {
        ModelSettingsApply.engineChoices(engines: live?.engines ?? [], stored: override.engineChoice)
    }

    private var local: LocalModel? { appState.localModels.first { $0.path == request.path } }
    private var modelType: String? { local?.modelType }
    private var hasQwen4Prefill: Bool {
        mlxRows && local?.supportsQwen4Prefill == true && AnePrefillAdvice.liveIsM5Family
    }
    private var hasInt8PrefillRoute: Bool { mlxRows && ModelSettingsApply.hasInt8PrefillRoute(modelType: modelType) }
    private var int8PrefillByDefault: Bool { ModelSettingsApply.int8PrefillByDefault(modelType: modelType) }

    private var hasLoopCdRoute: Bool { mlxRows && ModelSettingsApply.hasLoopCdRoute(modelType: modelType) }

    /// An engine beside MLX applies no GLP vector and refuses the load that arms one.
    private var hasGlp: Bool { mlxRows && ModelSettingsApply.hasGlpRoute(modelType: modelType) }

    /// Shown only where the server's row reports an expert bank (`stream_experts`).
    private var expertPlan: ExpertStreamPlan? {
        guard mlxRows, let bank = live?.expertBank, let pack = live?.bytesOnDisk else { return nil }
        return ExpertStreamPlan(bank: bank, packBytes: pack, memory: .current())
    }

    private var rows: (mtp: Bool, acceptance: Bool) {
        if !mlxRows || local?.kind == .drafter { return (false, false) }
        return ModelSettingsApply.mtpRows(available: mtpAvailable, mtp: override.mtp, dflash: bindsDflash)
    }

    private var bindsDflash: Bool {
        socket.bindsDflash(localDrafter: packDrafter != nil)
    }

    private var repoId: String {
        appState.localModels.first { $0.path == request.path }?.name ?? (request.path as NSString).lastPathComponent
    }

    private var specLine: String? { ModelSettingsApply.speculationStatus(live) }

    private var formHeight: CGFloat {
        var n = mlxRows ? 3 : 2
        if hasInt8PrefillRoute || hasQwen4Prefill { n += 1 }
        if hasLoopCdRoute { n += 1 }
        if !engineChoices.isEmpty { n += 1 }
        if speculationDir != nil { n += 2 + (specLine == nil ? 0 : 1) }
        if rows.acceptance { n += 2 }
        if live?.loaded == true { n += 1 }
        if mlxRows { n += 2 } // the config_overrides box and its explainer
        if !isGguf { n += 2 + override.templateKwargs.count + (addingCustom ? 1 : 0) }
        if hasGlp { n += 3 }
        return min(650, CGFloat(44 * n + 50 + (showGenerationDefaults ? 10 * 72 : 44)))
    }

    @ViewBuilder
    private func kwargRow(_ key: String) -> some View {
        let value = override.templateKwargs[key] ?? ""
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                Text(key).font(.app(.body).monospaced())
                if let hint = TemplateKwargs.hint(for: key) {
                    Text(L10n.text(hint)).font(.app(.caption2)).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if let choices = TemplateKwargs.choices(for: key) {
                Picker("", selection: Binding(
                    get: { TemplateKwargs.display(value) },
                    set: { picked in
                        override.templateKwargs[key] = choices.first { TemplateKwargs.display($0) == picked } ?? picked
                    })) {
                    ForEach(choices.map(TemplateKwargs.display), id: \.self) { Text($0).font(.app(.body)).tag($0) }
                }
                .labelsHidden().fixedSize()
            } else {
                TextField("value", text: Binding(
                    get: { TemplateKwargs.display(value) },
                    set: { if let v = TemplateKwargs.parse($0) { override.templateKwargs[key] = v } }))
                    .font(.app(.body).monospaced()).frame(width: 140)
            }
            Button { override.templateKwargs[key] = nil } label: { Image(systemName: "xmark") }
                .buttonStyle(.plain).foregroundStyle(.secondary).font(.app(.body))
        }
    }

    @ViewBuilder
    private var qwen4PrefillPicker: some View {
        let memory = SystemMemoryInfo.current()
        let cap = appState.serverOptions.maxResidentMemGB
        let resident = live?.bytesResident ?? 0
        let extra = live?.qwen4Prefill?.extraBytes ?? 0
        let bytes = resident > extra ? resident - extra : UInt64(max(0, local?.sizeBytes ?? 0))
        Picker("Prefill acceleration", selection: $override.qwen4Choice) {
            Text("Server default (normally Exact)").tag(Qwen4Prefill?.none)
            ForEach(Qwen4Prefill.allCases, id: \.self) { mode in
                let fits = mode.fits(modelBytes: bytes, memory: memory, capGB: cap)
                let size = String(format: "%.2f GiB", Double(mode.extraBytes) / 1_073_741_824)
                let label = mode == .off ? mode.label : "\(mode.label)  +\(size)"
                Text(fits ? label : label + " · " + L10n.text("Insufficient memory"))
                    .tag(Optional(mode)).disabled(!fits)
            }
        }
        .help("INT8 accelerates prompt chunks of 256+ tokens. Routed experts need 2,048+. The server checks available memory again at load.")
        Text("Both INT8 modes are lossy and may change answers. Decode keeps the original weights.")
            .font(.app(.caption)).foregroundStyle(.secondary)
        if let mode = live?.qwen4Prefill {
            Text(mode.status(requested: initialOverride.qwen4Choice)).font(.app(.caption))
        }
    }

    private func commitCustom() {
        let key = customKey.trimmingCharacters(in: .whitespaces)
        guard !key.isEmpty, let v = TemplateKwargs.parse(customValue) else { return }
        override.templateKwargs[key] = v
        customKey = ""; customValue = ""; addingCustom = false
    }

    private var footnote: String {
        switch plan {
        case .saveOnly, .refresh: return "Generation defaults apply to the next request. Load settings apply when the model loads."
        case .reload: return "Applied when the model loads; the resident model is reloaded now."
        case .restart: return "Applied when the model loads; the server is restarted now."
        }
    }

    private var glpSection: some View {
        Section {
            Toggle(isOn: Binding(
                get: { override.glpPath != nil && override.glpEnabled },
                set: { override.glpEnabled = $0 })) {
                Text("Enable GLP steering").font(.app(.body))
            }
            .disabled(override.glpPath == nil)
            HStack {
                TextField(text: Binding(
                    get: { override.glpPath ?? "" },
                    set: {
                        let t = $0.trimmingCharacters(in: .whitespaces)
                        let wasNil = override.glpPath == nil
                        override.glpPath = t.isEmpty ? nil : t
                        if t.isEmpty {
                            override.glpAlpha = nil
                            override.glpEnabled = true
                        } else if wasNil {
                            override.glpEnabled = true
                        }
                    }),
                          prompt: Text("none")) { Text("Vector").font(.app(.body)) }
                    .font(.app(.body))
                Button("Choose…") { pickGlpVector() }
                Button("Browse") { NSWorkspace.shared.open(ModelSettingsApply.glpBrowseURL) }
            }
            HStack {
                Slider(value: Binding(get: { override.glpAlpha ?? 1 }, set: { override.glpAlpha = $0 }), in: 0...8, step: 0.25) {
                    Text("Alpha").font(.app(.body))
                }
                Text(override.glpAlpha.map { String(format: "%.2f", $0) } ?? "file default")
                    .font(.app(.callout).monospacedDigit()).foregroundStyle(.secondary)
            }
            .disabled(override.glpPath == nil || !override.glpEnabled)
        } header: {
            Text("GLP steering").font(.app(.body))
        } footer: {
            Text("A GLP control vector (.gguf) loaded with this model. Request \"<model>+glp\" to steer; the plain name stays unsteered.")
                .font(.app(.caption)).foregroundStyle(.secondary)
        }
    }

    private func pickGlpVector() {
        let panel = OpenPanel.make()
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [UTType(filenameExtension: "gguf") ?? .data]
        AppActivation.beginPanel(panel) { response in
            if response == .OK, let url = panel.url {
                override.glpPath = url.path
                override.glpEnabled = true
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Model Settings").font(.app(.title3).weight(.semibold))
                    Text(request.title).font(.app(.caption)).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer()
            }
            .padding(16)
            Divider()
            Form {
                TextField(text: Binding(
                    get: { override.alias ?? "" },
                    set: { let t = $0.trimmingCharacters(in: .whitespaces); override.alias = t.isEmpty ? nil : t }),
                          prompt: Text("none")) { Text("Alias").font(.app(.body)) }
                    .font(.app(.body))
                Picker("Context size", selection: Binding(
                    get: { override.ctxSize ?? -1 },
                    set: { override.ctxSize = $0 < 0 ? nil : $0 })) {
                    Text("Default").font(.app(.body)).tag(-1)
                    ForEach(ContextSizeDisplay.presets, id: \.self) { n in
                        Text(ContextSizeDisplay.formatTokens(n)).font(.app(.body)).tag(n)
                    }
                }
                if mlxRows {
                Picker("KV cache", selection: Binding(
                    get: { override.kvQuant?.rawValue ?? "" },
                    set: { override.kvQuant = KvQuantChoice(rawValue: $0) })) {
                    Text("Default").tag("").font(.app(.body))
                    ForEach(KvQuantChoice.allCases, id: \.rawValue) { Text(L10n.text($0.label)).tag($0.rawValue) }
                }
                }
                if let expertPlan {
                    ExpertStreamingSection(setting: $override.streamExperts, plan: expertPlan)
                }
                if let speculationDir {
                    Section("Speculation") {
                        SpeculationSocketRow(socket: $socket, repoId: repoId, isGguf: isGguf, modelDir: speculationDir,
                                             packDrafter: packDrafter, modelGB: modelGB, mtpAvailable: rows.mtp)
                        if let specLine {
                            Text(specLine).font(.app(.caption)).foregroundStyle(.secondary)
                        }
                    }
                }
                if rows.acceptance {
                Picker("MTP acceptance", selection: Binding(
                    get: { override.mtpAcceptance?.rawValue ?? "" },
                    set: { override.mtpAcceptance = MtpAcceptanceChoice(rawValue: $0) })) {
                    Text("Default").tag("").font(.app(.body))
                    ForEach(MtpAcceptanceChoice.allCases, id: \.rawValue) { Text(L10n.text($0.label)).tag($0.rawValue) }
                }
                }
                if rows.acceptance {
                Picker("MTP greedy tail", selection: Binding(
                    get: { override.mtpGreedyTail.map { $0 ? 1 : 0 } ?? -1 },
                    set: { override.mtpGreedyTail = $0 < 0 ? nil : $0 == 1 })) {
                    Text("Default").font(.app(.body)).tag(-1)
                    Text("On").font(.app(.body)).tag(1)
                    Text("Off").font(.app(.body)).tag(0)
                }
                .help("Sampled requests draft only the first MTP token from the sampler and take the head's argmax after it. Pays with Typical acceptance.")
                }
                if hasQwen4Prefill { qwen4PrefillPicker }
                if hasInt8PrefillRoute {
                Picker("Int8 prefill (lossy)", selection: Binding(
                    get: { override.int8Prefill.map { $0 ? 1 : 0 } ?? -1 },
                    set: { override.int8Prefill = $0 < 0 ? nil : $0 == 1 })) {
                    Text(int8PrefillByDefault ? "Default (On)" : "Default (Off)").font(.app(.body)).tag(-1)
                    Text("On").font(.app(.body)).tag(1)
                    Text("Off").font(.app(.body)).tag(0)
                }
                .help("Faster prompt processing by quantizing activations to int8. Changes numerics; needs an M5-class GPU (Qwen3.5/3.8: with a DFlash drafter).")
                }
                if hasLoopCdRoute {
                Picker("LoopCD", selection: Binding(
                    get: { override.loopCdSelection },
                    set: { override.loopCdSelection = $0 })) {
                    Text("Off (Default)").tag("").font(.app(.body))
                    ForEach(LoopCdChoice.allCases, id: \.rawValue) { Text(L10n.text($0.label)).tag($0.rawValue) }
                    if override.loopCdSelection == "custom" { Text("Custom (kept)").tag("custom").font(.app(.body)) }
                }
                .help("Pushes the final loop pass away from an earlier one. Changes output; Logits and Adaptive run the final layers twice, so decode is slower.")
                }
                if !engineChoices.isEmpty {
                Picker("Engine", selection: Binding(
                    get: { override.engineChoice ?? "" },
                    set: { override.engineChoice = $0.isEmpty ? nil : $0 })) {
                    ForEach(engineChoices, id: \.self) { e in
                        Text(ModelSettingsApply.engineLabel(e)).font(.app(.body)).tag(e)
                    }
                }
                .help("What serves this model; Automatic leaves it to the server. Splash runs supported models on Metal 4 with DFlash2; Neural Engine leaves the GPU free (text only; first load compiles for minutes).")
                }
                if mlxRows {
                    Section {
                        TextField("", text: $configText,
                                  prompt: Text(verbatim: "{}").font(.app(.body).monospaced()), axis: .vertical)
                            .font(.app(.body).monospaced())
                            .lineLimit(1...6)
                            .onChange(of: configText) { _, v in
                                switch ConfigOverrides.edit(v) {
                                case .clear: override.configOverrides = nil
                                case .set(let text): override.configOverrides = text
                                case .keep: break // half-typed: keep what is stored, and block the save
                                }
                            }
                    } header: {
                        HStack {
                            Text("Config overrides").font(.app(.body))
                            Spacer()
                            if let yarn = yarnRecipe {
                                Button {
                                    configText = yarn.json
                                    override.ctxSize = yarn.window
                                } label: {
                                    Text("YaRN to \(ContextSizeDisplay.formatTokens(yarn.window))").font(.app(.body))
                                }
                                .help("Fills the box with the rope document this model's plugin advertises, and sets the context size to what it resolves to.")
                            }
                        }
                    } footer: {
                        Text(L10n.text("A JSON object the server deep-merges into this model's config.json at load — the per-model form of --config-overrides. A rope the model was not trained with reads as one-token answers: state it here as rope_parameters (rope_type yarn, its factor and original_max_position_embeddings) and raise max_position_embeddings with it. A launch --config-overrides wins a key both name.")).font(.app(.body))
                    }
                }
                if hasGlp {
                    glpSection
                }
                Section {
                    DisclosureGroup(isExpanded: $showGenerationDefaults) {
                        if override.extra["generation_defaults"] != nil {
                            Text("The stored generation policy contains invalid or unsupported fields. It is preserved; correct model-settings.json before editing it here.")
                                .font(.app(.caption)).foregroundStyle(.orange)
                        }
                        GenerationDefaultsRows(profile: $override.generationDefaults, inheritance: "Global",
                                               inherited: inheritedGeneration)
                            .disabled(override.extra["generation_defaults"] != nil)
                        Text("Applies to the next request without reloading. Model rules replace global values and their client-override policy.")
                            .font(.app(.caption)).foregroundStyle(.secondary)
                    } label: {
                        HStack {
                            Text("Generation defaults").font(.app(.body))
                            Spacer()
                            if override.extra["generation_defaults"] != nil {
                                Text("Invalid").font(.app(.caption)).foregroundStyle(.orange)
                            } else if !override.generationDefaults.rules.isEmpty {
                                let count = override.generationDefaults.rules.count
                                Text(L10n.format(count == 1 ? "%lld rule" : "%lld rules", Int64(count)))
                                    .font(.app(.caption)).foregroundStyle(.tint)
                            }
                        }
                    }
                }
                if !isGguf {
                    Section {
                        ForEach(override.sortedKwargKeys, id: \.self) { key in
                            kwargRow(key)
                        }
                        if addingCustom {
                            HStack {
                                TextField("key", text: $customKey).font(.app(.body).monospaced())
                                TextField("value", text: $customValue).font(.app(.body).monospaced())
                                    .onSubmit(commitCustom)
                                Button(action: commitCustom, label: { Text("Add")
                                    .font(.app(.body)) })
                                    .disabled(customKey.trimmingCharacters(in: .whitespaces).isEmpty || TemplateKwargs.parse(customValue) == nil)
                            }
                        }
                    } header: {
                        HStack {
                            Text("Chat template kwargs").font(.app(.body))
                            Spacer()
                            Menu {
                                ForEach(TemplateKwargs.known, id: \.key) { k in
                                    Button { override.templateKwargs[k.key] = k.choices[0] } label: { Text(k.key)
                                        .font(.app(.body)) }
                                        .disabled(override.templateKwargs[k.key] != nil)
                                }
                                Divider()
                                Button { addingCustom = true } label: { Text("Custom…")
                                    .font(.app(.body)) }
                            } label: {
                                Label("Add", systemImage: "plus").font(.app(.body))
                            }
                            .menuStyle(.borderlessButton).fixedSize()
                        }
                    } footer: {
                        Text("Forwarded to the model's chat template. Values the request decides (thinking, effort) win.").font(.app(.body))
                    }
                }
                if let live, live.loaded {
                    LabeledContent("Live") {
                        Text(!mlxRows
                             ? L10n.format("%@ context", ContextSizeDisplay.formatTokens(live.contextLength))
                             : L10n.format("%@ context, KV %@",
                                           ContextSizeDisplay.formatTokens(live.contextLength),
                                           live.kvQuant.isEmpty ? L10n.text("default") : live.kvQuant))
                            .foregroundStyle(.secondary).font(.app(.body))
                    }
                }
            }
            .formStyle(.grouped)
            // A grouped Form is a scroll view with no ideal height: hosted in a
            // Window it collapsed to nothing.
            .frame(height: formHeight)
            if rows.acceptance {
                Text(L10n.text("Lossy acceptance can loop on repetitive output: in our tests Typical looped 10% of runs, TokenV3 40%."))
                    .font(.app(.caption2)).foregroundStyle(.secondary)
                    .padding(.horizontal, 16).padding(.bottom, 4)
            }
            Text(L10n.text(footnote))
                .font(.app(.caption2)).foregroundStyle(.secondary)
                .padding(.horizontal, 16)
            if let aliasError {
                Text(verbatim: aliasError).font(.app(.caption)).foregroundStyle(.red).padding(.horizontal, 16)
            }
            if let configError {
                Text(verbatim: configError).font(.app(.caption)).foregroundStyle(.red).padding(.horizontal, 16)
            }
            if let error {
                Text(error).font(.app(.caption)).foregroundStyle(.red).padding(.horizontal, 16)
            }
            if reloading {
                LoadProgressLine(name: ModelDisplayName.pretty(URL(fileURLWithPath: request.path).lastPathComponent),
                                 progress: LoadProgress.lookup(server.loadProgress, path: request.path))
                    .padding(.horizontal, 16)
            }
            HStack {
                Spacer()
                Button { dismiss() } label: { Text("Cancel")
                    .font(.app(.body)) }.keyboardShortcut(.cancelAction)
                Button { Task { await save() } } label: { Text(L10n.text(plan == .restart ? "Save & Restart" : "Save"))
                    .font(.app(.body)) }
                    .keyboardShortcut(.defaultAction)
                    .disabled(busy || aliasError != nil || configError != nil)
            }
            .padding(16)
        }
        .frame(width: 660)
        .onAppear {
            settingsFile = ModelSettingsFile.load()
            override = settingsFile.override(for: request.path) ?? ModelOverride()
            initialOverride = override
            configText = override.configOverrides ?? ""
            inheritedGeneration = (try? GenerationDefaultsFile.load()) ?? .init()
            if let speculationDir { packDrafter = DrafterGems.packDrafterFolder(modelDir: speculationDir) }
            let gems = SpeculationSocketRow.gems(repoId: repoId, isGguf: isGguf, packDrafter: packDrafter,
                                                 mtpAvailable: rows.mtp, listing: downloads.packListings[repoId])
            socket = DrafterSocket.read(override, gems: gems) { downloads.gemPath($0, modelDir: request.path) }
            initialSocket = socket
            modelGB = Self.weightsGB(in: request.path)
        }
        .onChange(of: speculationDir) { _, directory in
            if isGguf { packDrafter = directory.flatMap { DrafterGems.packDrafterFolder(modelDir: $0) } }
        }
        .task { await downloads.checkPackUpdate(repoId: repoId, dir: request.path, force: true) }
    }

    private func save() async {
        busy = true
        defer { busy = false }
        var saved = override
        if let socket = socketEdit {
            let gemPath: String? = if case .gem(let g) = socket { downloads.gemPath(g, modelDir: request.path) } else { nil }
            ModelSettingsApply.writeSocket(socket, into: &saved, isGguf: isGguf, gemPath: gemPath)
        }
        if !isGguf && bindsDflash { saved.mtpAcceptance = nil; saved.mtpGreedyTail = nil }
        var file = ModelSettingsFile.load()
        file.set(saved, for: request.path)
        do {
            try file.save()
        } catch {
            self.error = "Could not write model-settings.json: \(error.localizedDescription)"
            return
        }
        override = saved
        let plan = plan
        reloading = plan == .reload
        defer { reloading = false }
        do {
            try await appState.apply(plan, resident: live?.name ?? "", path: request.path)
        } catch {
            self.error = "Saved, but the reload failed: \(error.localizedDescription)"
            return
        }
        dismiss()
    }

    private static func weightsGB(in dir: String) -> Double {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []
        let bytes = files.filter { $0.hasSuffix(".safetensors") }
            .reduce(UInt64(0)) { $0 + DownloadManager.resolvedFileSize((dir as NSString).appendingPathComponent($1)) }
        return Double(bytes) / 1e9
    }
}

/// The speculation socket: one slot, the gems that fit this model. Slotting a
/// gem that is not on disk downloads it; emptying a downloaded one offers to
/// delete its files.
struct SpeculationSocketRow: View {
    @Binding var socket: DrafterSocket
    @EnvironmentObject var downloads: DownloadManager
    let repoId: String
    let isGguf: Bool
    let modelDir: String
    let packDrafter: String?
    let modelGB: Double
    let mtpAvailable: Bool
    @State private var removing: DrafterGem?

    private var gems: [DrafterGem] {
        Self.gems(repoId: repoId, isGguf: isGguf, packDrafter: packDrafter, mtpAvailable: mtpAvailable, listing: downloads.packListings[repoId])
    }

    static func gems(repoId: String, isGguf: Bool, packDrafter: String?, mtpAvailable: Bool, listing: [String: Int64]?) -> [DrafterGem] {
        // A GGUF's folder can be shared and its weight is outside the safetensors budget.
        // Automatic and Empty leave its sidecar on disk, without offering downloads or deletion.
        guard !isGguf else { return [] }
        return DrafterGems.gems(forRepoId: repoId, packFiles: listing, localDrafter: packDrafter != nil,
                         packDrafterFolder: packDrafter ?? DrafterGems.packFolder, mtpAvailable: mtpAvailable)
    }

    private var fetching: DrafterGem? { gems.first { downloads.isFetchingGem($0) } }

    var body: some View {
        LabeledContent("Drafter") {
            if let g = fetching {
                HStack(spacing: 8) {
                    ProgressView(value: downloads.downloads[g.repo]?.progress ?? 0).frame(width: 100)
                    Button("Cancel") {
                        downloads.cancelGem(g)
                        socket = .empty
                    }
                }
            } else {
                Menu(Self.label(socket, localFolder: isGguf ? packDrafter : nil)) {
                    Button("Automatic") { choose(.automatic) }
                    Button("Empty") { choose(.empty) }
                    if !gems.isEmpty { Divider() }
                    ForEach(gems) { g in
                        Button(itemLabel(g)) { pick(g) }.disabled(!onDisk(g) && !fits(g))
                    }
                }
                .fixedSize()
            }
        }
        .alert("Remove drafter", isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } }),
               presenting: removing) { g in
            Button("Keep Files", role: .cancel) {}
            Button("Delete Files", role: .destructive) { downloads.removeGem(g, modelDir: modelDir) }
                .keyboardShortcut(.defaultAction)
        } message: { g in
            Text("Also delete the \(g.label) files (\(SystemMemoryInfo.preciseGB(g.sizeGB)))?").font(.app(.body))
        }
    }

    static func label(_ s: DrafterSocket, localFolder: String? = nil) -> String {
        switch s {
        case .automatic: localFolder.map { "Automatic · \($0)" } ?? "Automatic"
        case .empty: "Empty"
        case .gem(let g): g.label
        case .custom(let p): (p as NSString).lastPathComponent
        }
    }

    private func onDisk(_ g: DrafterGem) -> Bool {
        !g.needsDownload || downloads.gemPath(g, modelDir: modelDir) != nil
    }

    private func fits(_ g: DrafterGem) -> Bool {
        DrafterGems.fits(g, modelGB: modelGB, memory: .current())
    }

    private func itemLabel(_ g: DrafterGem) -> String {
        Self.menuLabel(g, onDisk: onDisk(g), fits: fits(g), unfinished: downloads.gemUnfinished(g, modelDir: modelDir))
    }

    static func menuLabel(_ g: DrafterGem, onDisk: Bool, fits: Bool, unfinished: Bool = false) -> String {
        if onDisk { return g.label }
        let size = SystemMemoryInfo.preciseGB(g.sizeGB)
        if !fits { return "\(g.label) (\(size), does not fit in memory)" }
        let terms = g.licenseNote.map { ", \($0)" } ?? ""
        if unfinished { return L10n.format("%@ (unfinished, resume download%@)", g.label, terms) }
        return "\(g.label) (download \(size)\(terms))"
    }

    private func pick(_ g: DrafterGem) {
        guard !onDisk(g) else { socket = .gem(g); return }
        downloads.startGem(g, modelDir: modelDir) { ok in if ok { socket = .gem(g) } }
    }

    private func choose(_ s: DrafterSocket) {
        if case .gem(let g) = socket, g.needsDownload, downloads.gemPath(g, modelDir: modelDir) != nil { removing = g }
        socket = s
    }
}
