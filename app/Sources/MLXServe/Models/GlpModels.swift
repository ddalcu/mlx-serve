import Foundation

/// This conversation's GLP steering choice, persisted with the session's other
/// chat options. `auto` sends no field (the server's launch default wins),
/// `off` sends `false`, and a vector sends its id and strength.
enum GlpChoice: Equatable, Sendable {
    case auto
    case off
    case vector(id: String, alpha: Double)

    /// The wire value, or nil when the field is absent.
    enum RequestField: Equatable {
        case off
        case vector(id: String, alpha: Double)
    }

    var requestField: RequestField? {
        switch self {
        case .auto: return nil
        case .off: return .off
        case .vector(let id, let alpha): return .vector(id: id, alpha: alpha)
        }
    }

    var vectorId: String? {
        if case .vector(let id, _) = self { return id }
        return nil
    }

    /// What this conversation is actually steered by, resolved against the
    /// server's launch default and the loaded vectors. `listed` is whether the
    /// server's list was read: only then may an id nothing lists be called unloaded.
    func effective(launch: GlpDefault?, vectors: [GlpVector], listed: Bool = true) -> GlpEffective {
        switch self {
        case .off:
            return GlpEffective(isSteered: false, name: nil, alpha: nil, isAuto: false)
        case .auto:
            guard let launch else {
                return GlpEffective(isSteered: false, name: nil, alpha: nil, isAuto: false)
            }
            return GlpEffective(isSteered: true, name: launch.name, alpha: launch.alpha, isAuto: true)
        case .vector(let id, let alpha):
            if let named = vectors.first(where: { $0.id == id }) {
                return GlpEffective(isSteered: true, name: named.name, alpha: alpha, isAuto: false)
            }
            return GlpEffective(isSteered: true, name: listed ? "an unloaded vector" : id, alpha: alpha, isAuto: false, isMissing: listed)
        }
    }

    /// One decimal at least, trailing zeros trimmed: 1 → "1.0", 0.75 → "0.75".
    static func formatAlpha(_ alpha: Double) -> String {
        var text = String(format: "%.2f", alpha)
        while text.hasSuffix("0") && !text.hasSuffix(".0") { text.removeLast() }
        return text
    }
}

extension GlpChoice: Codable {
    private enum CodingKeys: String, CodingKey { case mode, id, alpha }
    private enum Mode: String, Codable { case auto, off, vector }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try c.decodeIfPresent(Mode.self, forKey: .mode) ?? .auto {
        case .auto:
            self = .auto
        case .off:
            self = .off
        case .vector:
            guard let id = try c.decodeIfPresent(String.self, forKey: .id), !id.isEmpty else {
                self = .auto
                return
            }
            self = .vector(id: id, alpha: try c.decodeIfPresent(Double.self, forKey: .alpha) ?? 1.0)
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .auto:
            try c.encode(Mode.auto, forKey: .mode)
        case .off:
            try c.encode(Mode.off, forKey: .mode)
        case .vector(let id, let alpha):
            try c.encode(Mode.vector, forKey: .mode)
            try c.encode(id, forKey: .id)
            try c.encode(alpha, forKey: .alpha)
        }
    }
}

/// The control's resolved state: what the label says and whether the server's
/// launch default (rather than a user pick) is doing the steering.
struct GlpEffective: Equatable {
    var isSteered: Bool
    var name: String?
    var alpha: Double?
    var isAuto: Bool
    /// The chat names a vector this server no longer lists: every send is refused until the chat picks another.
    var isMissing: Bool = false

    var label: String {
        guard isSteered, let name, let alpha else { return "GLP off" }
        return "GLP · \(name) · α \(GlpChoice.formatAlpha(alpha))"
    }
}

/// One row of `GET /v1/glp`.
struct GlpVector: Decodable, Equatable, Identifiable, Sendable {
    let id: String
    let name: String
    let layers: Int
    let firstLayer: Int
    let lastLayer: Int
    let width: Int
    let alphaDefault: Double
    let baseModel: String
    let hook: String
    let launch: Bool

    enum CodingKeys: String, CodingKey {
        case id, name, layers, width, hook, launch
        case firstLayer = "first_layer"
        case lastLayer = "last_layer"
        case alphaDefault = "alpha_default"
        case baseModel = "base_model"
    }

    var layersLabel: String { "layers \(firstLayer)..\(lastLayer)" }

    static func decodeList(_ data: Data) throws -> [GlpVector] {
        struct Envelope: Decodable { let data: [GlpVector] }
        return try JSONDecoder().decode(Envelope.self, from: data).data
    }

    static func decode(_ data: Data) throws -> GlpVector {
        try JSONDecoder().decode(GlpVector.self, from: data)
    }
}

/// `/props` `glp`: the launch vector the loaded model is steered by.
struct GlpDefault: Equatable, Sendable {
    var name: String
    var layers: Int
    var firstLayer: Int
    var lastLayer: Int
    var alpha: Double
    var hook: String

    static func parse(_ json: [String: Any]) -> GlpDefault? {
        guard let obj = json["glp"] as? [String: Any], let name = obj["name"] as? String else { return nil }
        return GlpDefault(
            name: name,
            layers: obj["layers"] as? Int ?? 0,
            firstLayer: obj["first_layer"] as? Int ?? 0,
            lastLayer: obj["last_layer"] as? Int ?? 0,
            alpha: (obj["alpha"] as? NSNumber)?.doubleValue ?? 1.0,
            hook: obj["hook"] as? String ?? "")
    }
}
