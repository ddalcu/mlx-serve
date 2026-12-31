import Foundation

/// One selectable quant in a GGUF repo.
///
/// A quant is a SHARD GROUP, not necessarily one file. Small quants are one
/// `.gguf` (`Qwen3.5-4B-Q4_K_M.gguf`); large ones (anything HF splits over
/// ~50 GB) ship as a subfolder of split shards
/// (`Hy3-IQ1_M/Hy3-IQ1_M-00001-of-00002.gguf`, `…-00002-of-00002.gguf`). The
/// server loads the `-00001` shard by explicit path and libllama auto-loads the
/// rest, so grouping is purely client-side.
struct GgufQuant: Identifiable, Equatable, Hashable {
    /// Repo-relative path of the PRIMARY shard — the `-00001-of-…` file for a
    /// split quant, or the whole file for a single-file quant. This is the path
    /// the server loads and the tray selects.
    let filename: String
    /// Short human label for menus (`Q4_K_M`, `IQ1_M`).
    let label: String
    /// Every repo-relative shard path, primary first. EMPTY for a single-file
    /// quant (`allFiles` then falls back to `[filename]`).
    var shards: [String] = []

    var id: String { filename }

    /// Every file this quant comprises — the shard list, or `[filename]` when
    /// it's a single file.
    var allFiles: [String] { shards.isEmpty ? [filename] : shards }

    /// True when every shard is present. A single-file quant is always complete;
    /// a split quant is complete only when the shard count matches the
    /// `-NNNNN-of-MMMMM` total encoded in the primary's name.
    var isComplete: Bool {
        guard let total = GgufQuant.shardCount(forName: filename) else { return true }
        return allFiles.count >= total
    }

    /// The `MMMMM` total from a `-NNNNN-of-MMMMM.gguf` split-shard name, or nil
    /// when the name isn't a split shard. Accepts a basename or a full path.
    static func shardCount(forName name: String) -> Int? {
        let base = (name as NSString).lastPathComponent
        guard let re = try? NSRegularExpression(pattern: "-[0-9]+-of-([0-9]+)\\.gguf$", options: [.caseInsensitive]),
              let m = re.firstMatch(in: base, range: NSRange(base.startIndex..., in: base)),
              let r = Range(m.range(at: 1), in: base) else { return nil }
        return Int(base[r])
    }

    /// Group a flat list of repo-relative `.gguf` paths into quants (shard
    /// groups). Sidecars (`mmproj-*`, `*tokenizer*`) are dropped. A split quant's
    /// shards fold into one entry (primary = the lowest-numbered shard, i.e.
    /// `-00001`); a non-split quant becomes a group of one with an empty
    /// `shards`. Result sorted by primary path so ordering is filesystem-stable.
    static func groupQuants(_ paths: [String]) -> [GgufQuant] {
        let supported = paths.filter { DownloadManager.isSupportedGguf($0) }
        var groups: [String: [String]] = [:]
        for p in supported {
            groups[shardGroupKey(p), default: []].append(p)
        }
        let quants = groups.values.compactMap { shardPaths -> GgufQuant? in
            let sorted = shardPaths.sorted()
            guard let primary = sorted.first else { return nil }
            // Sidecar primaries are already filtered above, but never let one
            // through as a quant even if a future filename slips the filter.
            guard DownloadManager.isSupportedGguf(primary) else { return nil }
            let split = shardCount(forName: primary) != nil
            return GgufQuant(
                filename: primary,
                label: DownloadManager.quantLabel(forFilename: primary),
                shards: split ? sorted : []
            )
        }
        .sorted { $0.filename < $1.filename }
        return disambiguateLabels(quants)
    }

    // MARK: - Label disambiguation
    //
    // A repo can ship several files that reduce to the SAME quant token
    // (`quantLabel`) while differing in tier, calibration, variant, or the build
    // they were quantized from — antirez/deepseek-v4-gguf ships every scheme
    // twice (pre-0731 and 0731) on top of four IQ2XXS files (Flash/Pro ×
    // imatrix/static). Three passes, in order: append the tokens that tell a
    // collision apart, always show a build stamp, then break whatever still
    // ties. The last one is the INVARIANT — two identical rows in the dropdown
    // is the failure this whole thing exists to prevent, and a categorical rule
    // alone can't promise it.

    /// Filename tokens that identify a model TIER — the most useful
    /// disambiguator (e.g. Flash 86 GB vs Pro 465 GB). Lowercased.
    private static let tierTokens: Set<String> = [
        "flash", "pro", "lite", "mini", "max", "air", "nano", "base", "plus", "turbo",
    ]
    /// Filename tokens that identify a meaningful VARIANT worth surfacing.
    private static let qualityTokens: Set<String> = [
        "imatrix", "fixed", "thinking", "reasoning", "distill", "distilled",
    ]

    /// A BUILD STAMP — an all-digit token long enough to be a date or version
    /// (`0731`, `20260731`), never a layer index (`Layers-31`) or a `chat-v2`
    /// format marker. Shard indices are stripped before this ever sees them
    /// (`namingBasename`), or every split quant would read `· 00001 · 00002`.
    private static func isBuildStamp(_ token: String) -> Bool {
        token.count >= 4 && token.allSatisfy(\.isNumber)
    }

    private static func disambiguateLabels(_ quants: [GgufQuant]) -> [GgufQuant] {
        var indicesByLabel: [String: [Int]] = [:]
        for (i, q) in quants.enumerated() { indicesByLabel[q.label, default: []].append(i) }
        var out = quants

        for (_, idxs) in indicesByLabel where idxs.count > 1 {
            let tokenLists = idxs.map { disambiguationTokens(of: quants[$0].filename) }
            let common = commonTokens(tokenLists)
            for (k, i) in idxs.enumerated() {
                let extra = distinguishingTokens(tokenLists[k], common: common, label: quants[i].label)
                guard !extra.isEmpty else { continue }   // the "base" file keeps the plain label
                out[i] = quants[i].relabelled(([quants[i].label] + extra).joined(separator: " · "))
            }
        }

        // A build stamp shows even with nothing to disambiguate against: a repo
        // that re-quantized against new weights has files whose ONLY difference
        // from the ones you already know is which release they came from, and
        // the one scheme published just once ("is this the 0731 mxfp4?") is
        // exactly the question a unique-but-silent label can't answer.
        for i in out.indices {
            guard let stamp = buildStamp(of: out[i].filename) else { continue }
            out[i] = out[i].relabelled("\(out[i].label) · \(stamp)")
        }

        breakRemainingTies(&out)
        return out
    }

    /// The categorical pick is CAPPED so a label stays readable, so two files
    /// differing only in tokens the cap dropped can still land on one label.
    /// Re-derive "what is different" over just the survivors of a collision and
    /// append that. The one member with nothing left to add is the base and is
    /// left alone — it becomes unique as soon as its siblings grow. Two such
    /// members means the basenames tokenize identically (the same name in two
    /// subfolders), and the only thing that differs is the path, which IS unique
    /// because it's the group key.
    private static func breakRemainingTies(_ out: inout [GgufQuant]) {
        var indicesByLabel: [String: [Int]] = [:]
        for (i, q) in out.enumerated() { indicesByLabel[q.label, default: []].append(i) }
        for (_, idxs) in indicesByLabel where idxs.count > 1 {
            let tokenLists = idxs.map { disambiguationTokens(of: out[$0].filename) }
            let common = commonTokens(tokenLists)
            let extras = tokenLists.map { dedupPreservingOrder($0.filter { !common.contains($0.lowercased()) }) }
            let bare = extras.filter(\.isEmpty).count
            for (k, i) in idxs.enumerated() {
                if !extras[k].isEmpty {
                    out[i] = out[i].relabelled(([out[i].label] + extras[k]).joined(separator: " · "))
                } else if bare > 1 {
                    out[i] = out[i].relabelled("\(out[i].label) · \(namingBasename(out[i].filename))")
                }
            }
        }
    }

    private func relabelled(_ newLabel: String) -> GgufQuant {
        GgufQuant(filename: filename, label: newLabel, shards: shards)
    }

    /// Split an extension-stripped basename into `-`/`_`/`.`/space tokens.
    static func tokens(of basename: String) -> [String] {
        (basename as NSString).deletingPathExtension
            .components(separatedBy: CharacterSet(charactersIn: "-_. "))
            .filter { !$0.isEmpty }
    }

    /// The part of a path that NAMES the quant: the basename with its extension
    /// and any `-NNNNN-of-MMMMM` shard suffix removed. Extension first — a name
    /// carrying a dot (`Qwen3.5-4B`) loses half of itself the other way round.
    private static func namingBasename(_ path: String) -> String {
        let base = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
        guard let r = base.range(of: "-[0-9]+-of-[0-9]+$", options: [.regularExpression, .caseInsensitive]) else {
            return base
        }
        return String(base[base.startIndex..<r.lowerBound])
    }

    /// Naming tokens minus the build stamp, which is appended unconditionally
    /// later — leaving it in would let it be picked here and printed twice.
    private static func disambiguationTokens(of path: String) -> [String] {
        tokens(of: namingBasename(path)).filter { !isBuildStamp($0) }
    }

    /// Trailing by convention, so the LAST stamp-shaped token wins.
    private static func buildStamp(of path: String) -> String? {
        tokens(of: namingBasename(path)).last { isBuildStamp($0) }
    }

    private static func commonTokens(_ lists: [[String]]) -> Set<String> {
        guard var acc = lists.first.map({ Set($0.map { $0.lowercased() }) }) else { return [] }
        for l in lists.dropFirst() { acc.formIntersection(l.map { $0.lowercased() }) }
        return acc
    }

    /// Up to two tokens that best distinguish this file from its collision
    /// siblings: tier first, then variant markers, else the first unique token
    /// that isn't just the label again (`Q4KExperts · Q4KExperts` says nothing
    /// twice). Original casing preserved; deduped in order.
    private static func distinguishingTokens(_ fileTokens: [String], common: Set<String>, label: String) -> [String] {
        let unique = dedupPreservingOrder(fileTokens.filter { !common.contains($0.lowercased()) })
        guard !unique.isEmpty else { return [] }
        var picks: [String] = []
        if let tier = unique.first(where: { tierTokens.contains($0.lowercased()) }) { picks.append(tier) }
        for tok in unique where qualityTokens.contains(tok.lowercased()) && !picks.contains(tok) {
            picks.append(tok)
        }
        if picks.isEmpty {
            picks.append(unique.first { $0.caseInsensitiveCompare(label) != .orderedSame } ?? unique[0])
        }
        return Array(picks.prefix(2))
    }

    private static func dedupPreservingOrder(_ tokens: [String]) -> [String] {
        var seen = Set<String>()
        return tokens.filter { seen.insert($0.lowercased()).inserted }
    }

    /// The key that folds a split quant's shards together: the path with its
    /// `-NNNNN-of-MMMMM.gguf` suffix stripped. A non-split path keys on itself,
    /// so each single-file quant is its own group.
    static func shardGroupKey(_ path: String) -> String {
        if let r = path.range(of: "-[0-9]+-of-[0-9]+\\.gguf$", options: [.regularExpression, .caseInsensitive]) {
            return String(path[path.startIndex..<r.lowerBound])
        }
        return path
    }
}

/// The Discover row's GGUF action menu, as data.
///
/// A GGUF repo is not one model: it ships a folder of quants and the user picks
/// which to run. The row therefore never collapses into a terminal "on disk"
/// state — having `Q4_K_M` says nothing about whether you also want `Q8_0`, so
/// the menu keeps offering the ones you don't have, alongside the ones you do.
enum GgufQuantMenuModel {

    struct Menu: Equatable {
        /// Quants present on this Mac — offer Use / Delete.
        let onDisk: [GgufQuant]
        /// Quants the repo publishes that we don't have yet — offer Download.
        let available: [GgufQuant]
    }

    /// Split a repo's published `.gguf` list against what's on disk.
    ///
    /// Both lists are grouped into quants (shard groups) first, so a sharded
    /// quant folds its many shards into one menu entry. A quant is `onDisk`
    /// only when EVERY shard is present — an incomplete download stays in
    /// `available` (resume). An on-disk quant the repo no longer lists
    /// (re-quantized, renamed) stays in `onDisk`: it's still a real file the
    /// server can load, and hiding it would strand it with no way to select
    /// or delete it.
    static func build(remote: [String], onDisk: [String]) -> Menu {
        let onDiskComplete = GgufQuant.groupQuants(onDisk).filter { $0.isComplete }
        let haveComplete = Set(onDiskComplete.map(\.filename))

        let available = GgufQuant.groupQuants(remote)
            .filter { !haveComplete.contains($0.filename) }

        return Menu(onDisk: onDiskComplete, available: available)
    }

    /// A quant's menu title with its whole download size (every shard), or the bare label when a size is unknown.
    static func title(_ quant: GgufQuant, sizes: [String: Int64]) -> String {
        let parts = quant.allFiles.compactMap { sizes[$0] }.filter { $0 > 0 }
        guard parts.count == quant.allFiles.count else { return quant.label }
        return "\(quant.label) · \(MemoryInfo.format(parts.reduce(0, +)))"
    }

    /// The menu's button title. Owning quants outranks a failed/partial transfer
    /// of a *different* quant — the row must keep reporting what you actually
    /// have, not the state of the last thing you clicked.
    static func buttonLabel(onDisk: [GgufQuant], failed: Bool, hasPartial: Bool) -> String {
        if onDisk.count == 1 { return L10n.format("✓ %@", onDisk[0].label) }
        if onDisk.count > 1 { return L10n.format("✓ %lld on disk", Int64(onDisk.count)) }
        if failed { return L10n.text("Retry") }
        return L10n.text(hasPartial ? "Resume" : "Download")
    }
}
