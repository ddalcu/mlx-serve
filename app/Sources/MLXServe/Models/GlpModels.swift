import Foundation

/// One GLP vector in a model's `model-settings.json` list. The first entry is the default;
/// `alpha` is the strength it applies at when the model loads (nil = the file's own).
struct GlpVectorSpec: Equatable {
    var path: String
    var alpha: Double?
    /// Off = keep the entry in the list but never arm it at load (the server
    /// skips disabled entries; the first enabled one arms the model).
    var enabled = true

    var name: String { (path as NSString).lastPathComponent }
    var alphaLabel: String { String(format: "%.1f", alpha ?? 1.0) }

    init(path: String, alpha: Double? = nil) {
        self.path = path
        self.alpha = alpha
    }

    init?(json: [String: Any]) {
        guard let path = json["path"] as? String, !path.isEmpty else { return nil }
        self.path = path
        alpha = (json["alpha"] as? NSNumber)?.doubleValue
        if let e = json["enabled"] as? NSNumber { enabled = e.boolValue }
    }

    var json: [String: Any] {
        var out: [String: Any] = ["path": path]
        if let alpha { out["alpha"] = alpha }
        if !enabled { out["enabled"] = false }
        return out
    }
}

/// The list edits Model Settings makes, kept pure so a test can reach them.
enum GlpVectorList {
    static func adding(path: String, alpha: Double? = nil, to vectors: [GlpVectorSpec]) -> [GlpVectorSpec] {
        vectors + [GlpVectorSpec(path: path, alpha: alpha)]
    }

    static func removing(path: String, from vectors: [GlpVectorSpec]) -> [GlpVectorSpec] {
        vectors.filter { $0.path != path }
    }

    /// The chosen entry moves to the front, which is what makes it the default.
    static func makingDefault(path: String, in vectors: [GlpVectorSpec]) -> [GlpVectorSpec] {
        guard let chosen = vectors.first(where: { $0.path == path }) else { return vectors }
        return [chosen] + vectors.filter { $0.path != path }
    }
}
