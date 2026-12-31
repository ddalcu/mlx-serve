import Foundation

/// The community plugin catalog (`plugins.json` in github.com/CommunityServe/plugins) and the pure rules around
/// it: what the entries look like, which are installed or outdated, which this server can run, and which names
/// are safe to hand to a build script. No network and no process here; `PluginManager` does those.
enum PluginCatalog {
    static let repoURL = "https://github.com/CommunityServe/plugins.git"
    static let ref = "main"

    private static var repoWebURL: String { repoURL.replacingOccurrences(of: ".git", with: "") }

    /// The plugin's own folder in the plugins repo.
    static func folderURL(_ name: String) -> URL {
        URL(string: repoWebURL + "/tree/\(ref)/plugins/" + name)!
    }

    private static var rawBase: String { "https://raw.githubusercontent.com/CommunityServe/plugins/\(ref)/" }

    /// The catalog's own mark, beside its link.
    static var logoURL: URL { URL(string: rawBase + "docs/assets/logo.png")! }

    /// The icon, only as a `.png` directly inside the plugin's own folder: the catalog is untrusted input.
    static func iconURL(_ entry: Entry) -> URL? {
        let prefix = "plugins/\(entry.name)/"
        guard entry.icon.hasPrefix(prefix), entry.icon.hasSuffix(".png") else { return nil }
        let file = entry.icon.dropFirst(prefix.count)
        guard !file.hasPrefix("."), file.allSatisfy({ $0.isLetter || $0.isNumber || "_.-".contains($0) }) else { return nil }
        return URL(string: rawBase + entry.icon)
    }

    static func homepageURL(_ entry: Entry) -> URL? {
        guard let url = URL(string: entry.homepage), url.scheme == "https", url.host != nil else { return nil }
        return url
    }

    /// The fetched tree a user approves, on GitHub; nil for anything but a full hex commit.
    static func commitURL(_ commit: String) -> URL? {
        guard commit.count == 40, commit.allSatisfy(\.isHexDigit) else { return nil }
        return URL(string: repoWebURL + "/tree/" + commit)
    }
    static let catalogURL = URL(string: "https://raw.githubusercontent.com/CommunityServe/plugins/\(ref)/plugins.json")!

    struct Entry: Decodable, Equatable, Identifiable {
        var name: String
        /// The name people read ("Project - Model"); "" shows `name`.
        var title: String
        var kind: String
        var version: String
        var summary: String
        var models: [String]
        var requiresMlxServe: String
        /// Repo-relative path of the plugin's PNG icon; "" draws its monogram.
        var icon: String
        /// The original project the plugin packages.
        var homepage: String

        var id: String { name }

        private enum CodingKeys: String, CodingKey {
            case name, title, kind, version, summary, models, icon, homepage
            case requiresMlxServe = "requires_mlx_serve"
        }

        init(name: String, kind: String, version: String, summary: String = "", models: [String] = [], requiresMlxServe: String = "",
             icon: String = "", homepage: String = "", title: String = "") {
            self.name = name; self.title = title; self.kind = kind; self.version = version
            self.summary = summary; self.models = models; self.requiresMlxServe = requiresMlxServe
            self.icon = icon; self.homepage = homepage
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.init(name: try c.decode(String.self, forKey: .name),
                      kind: try c.decode(String.self, forKey: .kind),
                      version: try c.decodeIfPresent(String.self, forKey: .version) ?? "",
                      summary: try c.decodeIfPresent(String.self, forKey: .summary) ?? "",
                      models: try c.decodeIfPresent([String].self, forKey: .models) ?? [],
                      requiresMlxServe: try c.decodeIfPresent(String.self, forKey: .requiresMlxServe) ?? "",
                      icon: try c.decodeIfPresent(String.self, forKey: .icon) ?? "",
                      homepage: try c.decodeIfPresent(String.self, forKey: .homepage) ?? "",
                      title: (try c.decodeIfPresent(String.self, forKey: .title) ?? "").trimmingCharacters(in: .whitespaces))
        }
    }

    private struct Document: Decodable { var plugins: [Entry] }

    /// The entries of a catalog file. An entry whose name is not a plain identifier is dropped: the name becomes a
    /// folder in the checkout and an argument to a shell script, so the catalog is untrusted input.
    static func decode(_ data: Data) throws -> [Entry] {
        try JSONDecoder().decode(Document.self, from: data).plugins.filter { isSafeName($0.name) }
    }

    /// `[a-z0-9_]{1,64}`, the shape every plugin folder in the repo has.
    static func isSafeName(_ name: String) -> Bool {
        !name.isEmpty && name.utf8.count <= 64
            && name.utf8.allSatisfy { ($0 >= 97 && $0 <= 122) || ($0 >= 48 && $0 <= 57) || $0 == 95 }
    }

    enum Status: Equatable {
        case notInstalled
        case installed
        case updateAvailable(installed: String)
    }

    static func status(of entry: Entry, receipts: [OutsidePlugins.Receipt]) -> Status {
        guard let r = receipts.first(where: { $0.name == entry.name }) else { return .notInstalled }
        return compare(r.version, entry.version) == .orderedAscending ? .updateAvailable(installed: r.version) : .installed
    }

    /// Numeric dot-separated compare (`26.11.1` vs `26.9`); a missing part is 0, a non-number part is 0.
    static func compare(_ a: String, _ b: String) -> ComparisonResult {
        func parts(_ s: String) -> [Int] { s.split(separator: ".").map { Int($0.filter(\.isNumber)) ?? 0 } }
        let (x, y) = (parts(a), parts(b))
        for i in 0..<max(x.count, y.count) {
            let (p, q) = (i < x.count ? x[i] : 0, i < y.count ? y[i] : 0)
            if p != q { return p < q ? .orderedAscending : .orderedDescending }
        }
        return .orderedSame
    }

    /// Whether a running mlx-serve satisfies an entry's `requires_mlx_serve` (`>=26.11.1`; empty or unknown form
    /// says yes, because the server itself refuses a plugin built against another MLX).
    static func runs(on running: String?, requirement: String) -> Bool {
        guard let running, requirement.hasPrefix(">=") else { return true }
        return compare(running, String(requirement.dropFirst(2)).trimmingCharacters(in: .whitespaces)) != .orderedAscending
    }

    /// mlx-serve's own kit folder (`plugin new` reads it too, `src/host/plugins/cli.zig`).
    static let homeKitDir = NSString(string: "~/.mlx-serve/kit").expandingTildeInPath

    /// `dir` when it holds a plugin kit for `running` (its `build.zig.zon` version), else nil: the install script
    /// otherwise downloads the plugins repo's KIT_VERSION from a release, and a plugin built on another server's kit
    /// is refused at load.
    static func kit(at dir: String, matching running: String?) -> String? {
        guard let running, FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent("build.zig")),
              let zon = try? String(contentsOfFile: (dir as NSString).appendingPathComponent("build.zig.zon"), encoding: .utf8),
              let match = zon.range(of: #"\.version\s*=\s*"([^"]+)""#, options: .regularExpression) else { return nil }
        let version = zon[match].split(separator: "\"").dropFirst().first.map(String.init)
        return version == running ? dir : nil
    }

    /// The running release's kit asset, or nil for a version no release carries (`X.Y.Z`, or `X.Y.Z-pre-release.N`).
    static func kitURL(version: String) -> URL? {
        guard UpdateChecker.parseCalVer(version) ?? UpdateChecker.parsePreRelease(version) != nil else { return nil }
        return URL(string: "https://github.com/\(UpdateChecker.repo)/releases/download/v\(version)/mlx-serve-plugin-kit-\(version).tar.gz")
    }

    /// What the running server says of an installed plugin (`/props` `plugins`): loaded, or refused and why, and
    /// whether a rebuild with this release's kit would load it (built for another MLX or plugin ABI).
    struct ServerStatus: Equatable {
        var loaded: Bool
        var rebuild: Bool
        var why: String
        /// The option values it set for the plugin when it started.
        var options: [String: String] = [:]
    }

    /// The `plugins` array of a `/props` body by name; empty from a server too old to report it.
    static func serverStatus(fromProps data: Data) -> [String: ServerStatus] {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = json["plugins"] as? [[String: Any]] else { return [:] }
        var out: [String: ServerStatus] = [:]
        for row in rows {
            guard let name = row["name"] as? String else { continue }
            out[name] = ServerStatus(loaded: row["loaded"] as? Bool ?? false, rebuild: row["rebuild"] as? Bool ?? false,
                                     why: row["why"] as? String ?? "", options: row["options"] as? [String: String] ?? [:])
        }
        return out
    }

    /// Why an install step exited non-zero: a kit no release carries yet is named, everything else is the log's.
    static func installFailure(status: Int32, log: String, running: String?) -> String {
        guard log.contains("[fetch-kit] cannot download") else { return "build or install failed (exit \(status)); see the log" }
        let version = running ?? "?"
        return L10n.format("no plugin kit for mlx-serve %@: it is not released yet. Put the kit for %@ in ~/.mlx-serve/kit (in an mlx-serve checkout: zig build kit), then install again", version, version)
    }

    /// The release on the mlx-serve line of `mlx-serve --version`, if any, without a dev build's flavor (`26.11.1 (fast)`).
    static func runningVersion(fromVersionOutput text: String) -> String? {
        EngineVersions.parse(text).first { $0.name == "mlx-serve" }?.version.split(separator: " ").first.map(String.init)
    }

    /// Removes an installed plugin's dylib and receipt. Plugins load at startup, so it takes effect on restart.
    static func uninstall(_ name: String, inDir dir: String = OutsidePlugins.defaultDir) throws {
        guard isSafeName(name) else { throw CocoaError(.fileWriteInvalidFileName) }
        for ext in ["dylib", "json"] {
            let path = (dir as NSString).appendingPathComponent("\(name).\(ext)")
            if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
        }
    }
}
