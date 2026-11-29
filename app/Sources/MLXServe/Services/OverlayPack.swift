import Foundation

/// Zero-copy overlay pack manifest (`overlay.json`) and materializer.
///
/// An overlay repo (~1 GB) carries only adapter/sidecar weights + `overlay.json`
/// and overlays onto a frozen base model already on disk (0 GB base re-download),
/// or pulls a RAM-matched default base repo when none is installed yet.
enum OverlayPack {
    static let manifestName = "overlay.json"

    struct BaseMatch: Equatable {
        let modelTypes: [String]
        let numHiddenLayers: Int?
        let hiddenSize: Int?
        let denseOnly: Bool
        let excludeMarkers: [String]
    }

    struct OverlayFile: Equatable {
        let remote: String
        let local: String
        let index: Bool
        let stripBasePrefixes: [String]
    }

    struct Manifest {
        let version: Int
        let baseMatch: BaseMatch
        let defaultBases: [String: String]
        let files: [OverlayFile]
        let skipBaseEntries: [String]
        let configPatch: [String: Any]

        /// Picks the default base HF repo ID for a Mac's RAM tier (4-bit < 36 GB,
        /// 6-bit 36-47 GB, 8-bit 48+ GB), falling back across available entries.
        func defaultBaseRepo(ramGB: Int) -> String? {
            let order: [String] = ramGB < 36
                ? ["4bit", "6bit", "8bit", "default"]
                : ramGB < 48
                    ? ["6bit", "4bit", "8bit", "default"]
                    : ["8bit", "6bit", "4bit", "default"]
            for key in order {
                if let repo = defaultBases[key] { return repo }
            }
            return defaultBases.keys.sorted().compactMap { defaultBases[$0] }.first
        }
    }

    enum Error: LocalizedError, Equatable {
        case invalidManifest(String)
        case missingBaseModel
        case missingOverlayFile(String)
        case invalidSafetensors(String)

        var errorDescription: String? {
            switch self {
            case .invalidManifest(let why): return "Invalid overlay.json: \(why)"
            case .missingBaseModel: return "No compatible base model found locally and no default_bases specified in overlay.json."
            case .missingOverlayFile(let path): return "Overlay file missing from repo: \(path)"
            case .invalidSafetensors(let name): return "Could not read safetensors header for \(name)."
            }
        }
    }

    // MARK: - Parsing & Validation

    static func isSafeRepoId(_ repo: String) -> Bool {
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        return parts.allSatisfy { p in
            !p.isEmpty && !p.hasPrefix(".") && p != ".."
                && p.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "_.-".contains($0)) }
        }
    }

    static func isSafeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.hasSuffix("/") else { return false }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        return parts.allSatisfy { p in
            !p.isEmpty && p != "." && p != ".."
                && p.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "_.-".contains($0)) }
        }
    }

    static func parseManifest(data: Data) throws -> Manifest {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Error.invalidManifest("top level must be a JSON object")
        }
        guard let version = root["version"] as? Int, version == 1 else {
            throw Error.invalidManifest("unsupported version (expected 1)")
        }
        guard let bm = root["base_match"] as? [String: Any],
              let types = bm["model_types"] as? [String], !types.isEmpty else {
            throw Error.invalidManifest("base_match.model_types is required")
        }
        let baseMatch = BaseMatch(
            modelTypes: types,
            numHiddenLayers: bm["num_hidden_layers"] as? Int,
            hiddenSize: bm["hidden_size"] as? Int,
            denseOnly: bm["dense_only"] as? Bool ?? false,
            excludeMarkers: bm["exclude_markers"] as? [String] ?? []
        )

        var defaultBases: [String: String] = [:]
        if let rawBases = root["default_bases"] as? [String: Any] {
            for (k, v) in rawBases {
                guard let repo = v as? String, isSafeRepoId(repo) else {
                    throw Error.invalidManifest("unsafe repo id in default_bases.\(k)")
                }
                defaultBases[k] = repo
            }
        }

        guard let rawFiles = root["files"] as? [[String: Any]], !rawFiles.isEmpty else {
            throw Error.invalidManifest("files must be a non-empty array")
        }
        var files: [OverlayFile] = []
        var seenLocals: Set<String> = []
        for entry in rawFiles {
            guard let remote = entry["remote"] as? String, isSafeRelativePath(remote),
                  let local = entry["local"] as? String, isSafeRelativePath(local) else {
                throw Error.invalidManifest("every files entry needs safe remote and local paths")
            }
            if local == "config.json" || local == "model.safetensors.index.json" || local == manifestName {
                throw Error.invalidManifest("overlay file cannot target reserved \(local)")
            }
            guard seenLocals.insert(local).inserted else {
                throw Error.invalidManifest("duplicate local target \(local)")
            }
            files.append(OverlayFile(
                remote: remote,
                local: local,
                index: entry["index"] as? Bool ?? false,
                stripBasePrefixes: entry["strip_base_prefixes"] as? [String] ?? []
            ))
        }

        let skipBase = root["skip_base_entries"] as? [String] ?? []
        let configPatch = root["config_patch"] as? [String: Any] ?? [:]

        return Manifest(
            version: version,
            baseMatch: baseMatch,
            defaultBases: defaultBases,
            files: files,
            skipBaseEntries: skipBase,
            configPatch: configPatch
        )
    }

    // MARK: - Local Base Pack Discovery

    static var physicalRamGB: Int {
        Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024))
    }

    /// Inspects `dir` and returns its quantization bit-width (4, 6, 8, or 16 for bf16/fp16)
    /// when `dir` is a complete local pack matching `match`, or `nil` otherwise.
    static func matchLocalPack(_ dir: String, against match: BaseMatch) -> Int? {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dir, isDirectory: &isDir), isDir.boolValue else { return nil }

        let cfgPath = (dir as NSString).appendingPathComponent("config.json")
        guard let data = fm.contents(atPath: cfgPath),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }

        guard let entries = try? fm.contentsOfDirectory(atPath: dir) else { return nil }
        if entries.contains(where: { $0.hasSuffix(".partial") }) { return nil }

        guard let modelType = cfg["model_type"] as? String, match.modelTypes.contains(modelType) else { return nil }

        let tc = cfg["text_config"] as? [String: Any] ?? cfg
        if let wantLayers = match.numHiddenLayers {
            guard (tc["num_hidden_layers"] as? Int ?? cfg["num_hidden_layers"] as? Int) == wantLayers else { return nil }
        }
        if let wantHidden = match.hiddenSize {
            guard (tc["hidden_size"] as? Int ?? cfg["hidden_size"] as? Int) == wantHidden else { return nil }
        }
        if match.denseOnly {
            let experts = tc["num_experts"] as? Int ?? cfg["num_experts"] as? Int ?? 0
            if experts > 0 { return nil }
        }
        for marker in match.excludeMarkers {
            if cfg[marker] != nil || tc[marker] != nil || entries.contains(marker) { return nil }
        }

        // Verify weight shards exist on disk (no broken/partial pack).
        if entries.contains("model.safetensors.index.json") {
            if DownloadManager.missingIndexedShards(inDir: dir) != false { return nil }
        } else if !entries.contains(where: { $0.hasSuffix(".safetensors") }) {
            return nil
        }

        let q = (cfg["quantization"] as? [String: Any]) ?? (cfg["quantization_config"] as? [String: Any]) ?? [:]
        if !q.isEmpty {
            let mode = (q["mode"] as? String) ?? "affine"
            guard ["affine", "nvfp4", "mxfp4", "mxfp8"].contains(mode) else { return nil }
            return (q["bits"] as? Int).flatMap { $0 > 0 ? $0 : nil } ?? 16
        }
        return 16
    }

    /// Searches `roots` (up to 2 levels deep: `<root>/<name>` and `<root>/<org>/<name>`)
    /// for an already-installed complete base pack matching `match`, preferring the
    /// quantization tier suited to `ramGB` and earlier roots first.
    static func findLocalBase(matching match: BaseMatch, inRoots roots: [String], ramGB: Int = physicalRamGB) -> String? {
        let fm = FileManager.default
        var candidates: [(rootIndex: Int, bits: Int, path: String)] = []
        var seen: Set<String> = []

        func consider(_ path: String, rootIndex: Int) {
            let resolved = URL(fileURLWithPath: path).resolvingSymlinksInPath().path
            guard seen.insert(resolved).inserted else { return }
            if let bits = matchLocalPack(resolved, against: match) {
                candidates.append((rootIndex, bits, resolved))
            }
        }

        for (rootIdx, root) in roots.enumerated() {
            guard let top = try? fm.contentsOfDirectory(atPath: root).sorted() else { continue }
            for name in top where !name.hasPrefix(".") {
                let d1 = (root as NSString).appendingPathComponent(name)
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: d1, isDirectory: &isDir), isDir.boolValue else { continue }
                if fm.fileExists(atPath: (d1 as NSString).appendingPathComponent("config.json")) {
                    consider(d1, rootIndex: rootIdx)
                    continue
                }
                guard let sub = try? fm.contentsOfDirectory(atPath: d1).sorted() else { continue }
                for child in sub where !child.hasPrefix(".") {
                    let d2 = (d1 as NSString).appendingPathComponent(child)
                    consider(d2, rootIndex: rootIdx)
                }
            }
        }

        guard !candidates.isEmpty else { return nil }
        let order: [Int: Int] = ramGB < 36
            ? [4: 0, 6: 1, 8: 2, 16: 3]
            : ramGB < 48
                ? [6: 0, 4: 1, 8: 2, 16: 3]
                : [8: 0, 6: 1, 4: 2, 16: 3]
        candidates.sort { a, b in
            let oa = order[a.bits] ?? 9
            let ob = order[b.bits] ?? 9
            if oa != ob { return oa < ob }
            if a.rootIndex != b.rootIndex { return a.rootIndex < b.rootIndex }
            return a.path < b.path
        }
        return candidates[0].path
    }

    // MARK: - Safetensors Header Reader & Materializer

    /// Reads tensor key names from a `.safetensors` file header (8-byte LE length + JSON).
    static func safetensorsKeys(at path: String) throws -> [String] {
        guard let fh = FileHandle(forReadingAtPath: path) else {
            throw Error.invalidSafetensors((path as NSString).lastPathComponent)
        }
        defer { try? fh.close() }
        let lenData = fh.readData(ofLength: 8)
        guard lenData.count == 8 else {
            throw Error.invalidSafetensors((path as NSString).lastPathComponent)
        }
        var headerLen: UInt64 = 0
        _ = withUnsafeMutableBytes(of: &headerLen) { lenData.copyBytes(to: $0) }
        let n = UInt64(littleEndian: headerLen)
        guard n > 0, n <= 64 * 1024 * 1024 else {
            throw Error.invalidSafetensors((path as NSString).lastPathComponent)
        }
        let headerData = fh.readData(ofLength: Int(n))
        guard headerData.count == Int(n),
              let obj = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw Error.invalidSafetensors((path as NSString).lastPathComponent)
        }
        return obj.keys.filter { $0 != "__metadata__" }.sorted()
    }

    static func deepMerge(_ base: [String: Any], _ patch: [String: Any]) -> [String: Any] {
        var out = base
        for (k, v) in patch {
            if let bv = out[k] as? [String: Any], let pv = v as? [String: Any] {
                out[k] = deepMerge(bv, pv)
            } else {
                out[k] = v
            }
        }
        return out
    }

    /// Materializes a zero-copy symlinked pack in `destDir` combining `baseDir`'s
    /// weights/tokenizer with the overlay files already downloaded into `destDir`.
    static func materialize(manifest: Manifest, baseDir: String, destDir: String) throws {
        let fm = FileManager.default
        let resolvedBase = URL(fileURLWithPath: baseDir).resolvingSymlinksInPath().path
        try fm.createDirectory(atPath: destDir, withIntermediateDirectories: true)

        var skip: Set<String> = [
            "config.json",
            "model.safetensors.index.json",
            manifestName,
            ".DS_Store",
            ".mlx-serve-source.json",
        ]
        for s in manifest.skipBaseEntries { skip.insert(s) }
        for f in manifest.files {
            if let top = f.local.split(separator: "/").first { skip.insert(String(top)) }
        }

        // 1. Symlink all non-skipped base entries into destDir.
        let baseEntries = try fm.contentsOfDirectory(atPath: resolvedBase).sorted()
        for name in baseEntries {
            if skip.contains(name) || name.hasSuffix(".partial") || name.hasSuffix(".parts") { continue }
            let src = (resolvedBase as NSString).appendingPathComponent(name)
            let dst = (destDir as NSString).appendingPathComponent(name)
            if fm.fileExists(atPath: dst) || (try? fm.attributesOfItem(atPath: dst)) != nil {
                var isDir: ObjCBool = false
                let isSym = ((try? fm.attributesOfItem(atPath: dst)[.type] as? FileAttributeType) == .typeSymbolicLink)
                if !isSym && fm.fileExists(atPath: dst, isDirectory: &isDir) && isDir.boolValue { continue }
                try? fm.removeItem(atPath: dst)
            }
            try fm.createSymbolicLink(atPath: dst, withDestinationPath: src)
        }

        // 2. Build merged model.safetensors.index.json.
        let stripPrefixes = manifest.files.flatMap(\.stripBasePrefixes)
        func shouldStrip(_ key: String) -> Bool {
            for p in stripPrefixes {
                if p.hasPrefix(".") {
                    if key.contains(p) { return true }
                } else {
                    let bare = p.hasSuffix(".") ? String(p.dropLast()) : p
                    if key == bare || key.hasPrefix(p) { return true }
                }
            }
            return false
        }

        var weightMap: [String: String] = [:]
        var metadata: [String: Any] = [:]
        let baseIndexPath = (resolvedBase as NSString).appendingPathComponent("model.safetensors.index.json")
        if let idxData = fm.contents(atPath: baseIndexPath),
           let idxObj = try? JSONSerialization.jsonObject(with: idxData) as? [String: Any],
           let rawMap = idxObj["weight_map"] as? [String: String] {
            if let m = idxObj["metadata"] as? [String: Any] { metadata = m }
            for (k, v) in rawMap where !shouldStrip(k) {
                weightMap[k] = v
            }
        } else {
            for name in baseEntries where name.hasSuffix(".safetensors") && !skip.contains(name) {
                let keys = try safetensorsKeys(at: (resolvedBase as NSString).appendingPathComponent(name))
                for k in keys where !shouldStrip(k) {
                    weightMap[k] = name
                }
            }
        }

        for f in manifest.files where f.index {
            let localPath = (destDir as NSString).appendingPathComponent(f.local)
            let keys = try safetensorsKeys(at: localPath)
            for k in keys {
                weightMap[k] = f.local
            }
        }

        let mergedIndex: [String: Any] = ["metadata": metadata, "weight_map": weightMap]
        let indexData = try JSONSerialization.data(withJSONObject: mergedIndex, options: [.prettyPrinted, .sortedKeys])
        try indexData.write(to: URL(fileURLWithPath: (destDir as NSString).appendingPathComponent("model.safetensors.index.json")), options: .atomic)

        // 3. Merge base config.json + config_patch and write atomically last
        //    (so `holdsWeightLayout` flips true only once the pack is complete).
        let baseCfgPath = (resolvedBase as NSString).appendingPathComponent("config.json")
        guard let baseCfgData = fm.contents(atPath: baseCfgPath),
              let baseCfg = try? JSONSerialization.jsonObject(with: baseCfgData) as? [String: Any] else {
            throw Error.invalidManifest("base model config.json unreadable")
        }
        let mergedCfg = deepMerge(baseCfg, manifest.configPatch)
        let cfgData = try JSONSerialization.data(withJSONObject: mergedCfg, options: [.prettyPrinted, .sortedKeys])
        try cfgData.write(to: URL(fileURLWithPath: (destDir as NSString).appendingPathComponent("config.json")), options: .atomic)
    }
}
