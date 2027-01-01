import Foundation
import OrderedCollections

/// Phonon either has a voice_name table or accepts precomputed speaker embeddings.
/// Keep the index available offline and fetch only the speaker used for synthesis.
enum PhononVoiceCatalog {
    // Same immutable catalog as Gradium's ptts frontend.
    private static let revision = "48cc4f312168a83651a71485b58640f09ad4bc36"
    private static let encoder = "ba7a5a45@300"

    struct Voice: Identifiable {
        let id: String
        let name: String
    }

    struct Group: Identifiable {
        let id: String
        let voices: [Voice]

        var title: String {
            switch id {
            case "built-in": return L10n.text("Built-in")
            case "characters": return L10n.text("Characters")
            default: return Locale.current.localizedString(forIdentifier: id) ?? id
            }
        }
    }

    struct Config: Decodable {
        struct Conditioner: Decodable {
            struct Table: Decodable { let possible_values: [String] }
            let name: String
            let lut: Table?
        }
        let languages: [String]?
        let embeddings_ext: [String]?
        let conditioners: [Conditioner]?

        var builtIn: [String] {
            conditioners?.first { $0.name == "voice_name" }?.lut?.possible_values ?? []
        }

        static func read(_ directory: URL) throws -> Config {
            try JSONDecoder().decode(Self.self, from: Data(contentsOf: directory.appending(path: "config.json")))
        }
    }

    /// The voices of the installed pack `repo`; none when it is not on this Mac.
    @MainActor static func groups(repo: String) async throws -> [Group] {
        guard let path = ServerManager.resolveModelDir(repo: repo) else { return [] }
        return try await groups(in: URL(fileURLWithPath: path))
    }

    static func groups(in directory: URL) async throws -> [Group] {
        let config = try Config.read(directory)
        if !config.builtIn.isEmpty {
            return [Group(id: "built-in", voices: config.builtIn.map { Voice(id: $0, name: $0) })]
        }
        guard config.embeddings_ext?.contains(encoder) == true else { return [] }
        let index = URL.cachesDirectory.appending(path: "mlx-serve/phonon-voices/\(revision)/voices.jsonl")
        let languages = config.languages ?? ["en"]
        if let cached = try? Data(contentsOf: index), let groups = try? parse(cached, languages: languages) {
            return groups
        }
        let data = try await fetch("voices.jsonl")
        let result = try parse(data, languages: languages)
        try? save(data, to: index)
        return result
    }

    static func parse(_ data: Data, languages: [String]) throws -> [Group] {
        struct Entry: Decodable {
            let voice_id, name, language, locale: String
        }
        let decoder = JSONDecoder()
        var groups = OrderedDictionary<String, [Voice]>()
        for line in data.split(separator: 10) {
            let row = try decoder.decode(Entry.self, from: Data(line))
            guard languages.contains(row.language), validID(row.voice_id) else { continue }
            groups[row.locale, default: []].append(Voice(id: row.voice_id, name: row.name))
        }
        return groups.map { Group(id: $0.key, voices: $0.value) }
    }

    private static func validID(_ id: String) -> Bool {
        (1...96).contains(id.utf8.count) && id.allSatisfy {
            $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_")
        }
    }

    static func prepare(_ id: String, in directory: URL) async throws {
        if id.isEmpty || id == "default" { return }
        let config = try Config.read(directory)
        if config.builtIn.contains(id) { return }
        guard config.embeddings_ext?.contains(encoder) == true, validID(id) else {
            throw MediaGenError.server("Unsupported Phonon voice.")
        }
        let path = "voices/\(id).safetensors"
        let file = directory.appending(path: path)
        if FileManager.default.fileExists(atPath: file.path) { return }
        let data = try await fetch(path)
        guard data.count > 8, data.count < 300_000,
              let size = Int(exactly: data.withUnsafeBytes({ $0.loadUnaligned(as: UInt64.self) })),
              size == data.count - 8 - 256_000, size > 0,
              let header = try JSONSerialization.jsonObject(with: data[8..<(8 + size)]) as? [String: Any],
              let tensor = header["speaker_wavs"] as? [String: Any],
              tensor["data_offsets"] as? [Int] == [0, 256_000],
              tensor["shape"] as? [Int] == [1, 512, 125], tensor["dtype"] as? String == "F32" else {
            throw MediaGenError.server("Invalid Phonon voice file.")
        }
        try Task.checkCancellation()
        try save(data, to: file)
    }

    private static func fetch(_ path: String) async throws -> Data {
        guard let url = DownloadManager.hubURL("/gradium/phonon-voices/resolve/\(revision)/\(path)") else {
            throw URLError(.badURL)
        }
        let (data, response) = try await URLSession.shared.data(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw MediaGenError.server("Couldn’t download Phonon voices. Check your connection or use the default voice.")
        }
        return data
    }

    private static func save(_ data: Data, to file: URL) throws {
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: file, options: .atomic)
    }
}
