import Foundation

/// This conversation's GLP steering choice, persisted with the session's other
/// chat options. `auto` sends no field (the model's default wins), `off` sends
/// `false`, and a vector sends its id and strength.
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
    /// model's default and its vector list. `listed` is whether the list was
    /// read: only then may an id nothing lists be called unloaded.
    func effective(modelDefault: GlpDefault?, vectors: [GlpVector], listed: Bool = true) -> GlpEffective {
        let hasProblem = vectors.contains { $0.problem != nil }
        switch self {
        case .off:
            return GlpEffective(isSteered: false, name: nil, alpha: nil, isAuto: false,
                                hasProblem: hasProblem)
        case .auto:
            guard let modelDefault else {
                return GlpEffective(isSteered: false, name: nil, alpha: nil, isAuto: false,
                                    hasProblem: hasProblem)
            }
            return GlpEffective(isSteered: true, name: modelDefault.name, alpha: modelDefault.alpha,
                                isAuto: true, hasProblem: hasProblem)
        case .vector(let id, let alpha):
            if let named = vectors.first(where: { $0.id == id }) {
                return GlpEffective(isSteered: true, name: named.name, alpha: alpha, isAuto: false,
                                    hasProblem: hasProblem)
            }
            // An id is an opaque key, never a user-facing vector name. An unavailable vector is not steering.
            if listed {
                return GlpEffective(isSteered: false, name: nil, alpha: nil, isAuto: false,
                                    isMissing: true, hasProblem: true)
            }
            return GlpEffective(isSteered: false, name: nil, alpha: nil, isAuto: false,
                                isChecking: true, hasProblem: hasProblem)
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

/// The control's resolved state: what the chip says and whether the model's
/// default (rather than a user pick) is doing the steering.
struct GlpEffective: Equatable {
    var isSteered: Bool
    var name: String?
    var alpha: Double?
    var isAuto: Bool
    /// The chat names a vector this model no longer lists: every send is refused until the chat picks another.
    var isMissing: Bool = false
    /// The model's list has not answered yet: steering is unconfirmed, never shown as on.
    var isChecking: Bool = false
    /// A listed entry could not be read at load: the chip says so before a click.
    var hasProblem: Bool = false

    var isProblem: Bool { isMissing || hasProblem }

    var label: String {
        if isChecking { return "GLP …" }
        if isMissing { return "GLP unavailable" }
        guard isSteered, let alpha else { return "GLP off" }
        return "GLP α \(GlpChoice.formatAlpha(alpha))"
    }
}

/// What turning steering on must do when the model has no usable vector yet.
enum GlpTurnOnPlan: Equatable {
    /// The list has not answered: do not change the conversation yet.
    case checking
    /// Open the vector picker / path field; never claim steering without a vector.
    case addVector
    /// A default or listed vector exists, so the normal restore/selection path can run.
    case available

    static func plan(choice: GlpChoice, modelDefault: GlpDefault?, vectors: [GlpVector], listed: Bool) -> GlpTurnOnPlan {
        if !listed || choice.effective(modelDefault: modelDefault, vectors: vectors, listed: listed).isChecking { return .checking }
        if modelDefault != nil || vectors.contains(where: { $0.id != nil }) { return .available }
        return .addVector
    }
}

/// One vector in a model's list (`/props` `glp.vectors`, `GET /v1/glp`).
struct GlpVector: Equatable, Sendable {
    /// nil when the file could not be read at load (`problem` says why).
    var id: String?
    var path: String
    var name: String
    var layers: Int
    var firstLayer: Int
    var lastLayer: Int
    var width: Int
    /// The strength this vector applies at when a conversation picks it without naming one.
    var alpha: Double
    var isDefault: Bool
    var problem: String?

    /// `id` is nil for a broken entry, so rows key on the path instead.
    var stableId: String { id ?? path }

    var layersLabel: String { "layers \(firstLayer)..\(lastLayer)" }

    /// The detail line under the name: the server's reason, or `unloaded`.
    var problemLabel: String? {
        if let problem { return problem }
        return id == nil ? "unloaded" : nil
    }

    init?(json: [String: Any]) {
        guard let path = json["path"] as? String, let name = json["name"] as? String else { return nil }
        self.id = json["id"] as? String
        self.path = path
        self.name = name
        self.layers = json["layers"] as? Int ?? 0
        self.firstLayer = json["first_layer"] as? Int ?? 0
        self.lastLayer = json["last_layer"] as? Int ?? 0
        self.width = json["width"] as? Int ?? 0
        self.alpha = (json["alpha"] as? NSNumber)?.doubleValue ?? 1.0
        self.isDefault = json["default"] as? Bool ?? false
        self.problem = json["problem"] as? String
    }

    init(id: String?, path: String, name: String, layers: Int, firstLayer: Int, lastLayer: Int,
         width: Int, alpha: Double, isDefault: Bool, problem: String? = nil) {
        self.id = id
        self.path = path
        self.name = name
        self.layers = layers
        self.firstLayer = firstLayer
        self.lastLayer = lastLayer
        self.width = width
        self.alpha = alpha
        self.isDefault = isDefault
        self.problem = problem
    }
}

/// A model's default vector (`/props` `glp.default`): what steers a conversation
/// that sends no `glp` field.
struct GlpDefault: Equatable, Sendable {
    var id: String?
    var name: String
    var layers: Int
    var firstLayer: Int
    var lastLayer: Int
    var alpha: Double
    var hook: String

    init?(json: [String: Any]) {
        guard let name = json["name"] as? String else { return nil }
        self.id = json["id"] as? String
        self.name = name
        self.layers = json["layers"] as? Int ?? 0
        self.firstLayer = json["first_layer"] as? Int ?? 0
        self.lastLayer = json["last_layer"] as? Int ?? 0
        self.alpha = (json["alpha"] as? NSNumber)?.doubleValue ?? 1.0
        self.hook = json["hook"] as? String ?? ""
    }

    init(id: String?, name: String, layers: Int, firstLayer: Int, lastLayer: Int,
         alpha: Double, hook: String) {
        self.id = id
        self.name = name
        self.layers = layers
        self.firstLayer = firstLayer
        self.lastLayer = lastLayer
        self.alpha = alpha
        self.hook = hook
    }
}

/// `/props` `glp`: the loaded model's default and its own vector list.
struct GlpProps: Equatable, Sendable {
    var defaultVector: GlpDefault?
    var vectors: [GlpVector]

    static func parse(_ json: [String: Any]) -> GlpProps? {
        guard let obj = json["glp"] as? [String: Any] else { return nil }
        return GlpProps(
            defaultVector: (obj["default"] as? [String: Any]).flatMap(GlpDefault.init(json:)),
            vectors: (obj["vectors"] as? [[String: Any]])?.compactMap(GlpVector.init(json:)) ?? [])
    }
}

/// `GET /v1/glp?model=` and the body `POST /v1/glp` answers with.
struct GlpModelState: Equatable, Sendable {
    var model: String
    var key: String?
    var takesVectors: Bool
    /// Resident: a request is answered without a load.
    var loaded: Bool
    /// A load is under way; the next request waits for it.
    var loading: Bool
    var defaultVector: GlpDefault?
    var vectors: [GlpVector]
    var reload: GlpReload

    static func decode(_ data: Data) throws -> GlpModelState {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw URLError(.cannotParseResponse)
        }
        return try parse(json)
    }

    static func parse(_ json: [String: Any]) throws -> GlpModelState {
        guard let model = json["model"] as? String else { throw URLError(.cannotParseResponse) }
        return GlpModelState(
            model: model,
            key: json["key"] as? String,
            takesVectors: json["takes_vectors"] as? Bool ?? false,
            loaded: json["loaded"] as? Bool ?? false,
            loading: json["loading"] as? Bool ?? false,
            defaultVector: (json["default"] as? [String: Any]).flatMap(GlpDefault.init(json:)),
            vectors: (json["vectors"] as? [[String: Any]])?.compactMap(GlpVector.init(json:)) ?? [],
            reload: GlpReload(rawValue: json["reload"] as? String ?? "") ?? .none)
    }
}

/// A resident model reloading for a default that changed: a save answers it, and every read repeats it until
/// that reload has ended.
enum GlpReload: String, Equatable, Sendable {
    case none
    case reloading

    /// The one line the popover shows while the model reloads.
    var notice: String? {
        switch self {
        case .none: return nil
        case .reloading: return "Saved. The model is reloading."
        }
    }
}

/// One entry of the list `POST /v1/glp` replaces: a path and, optionally, the
/// strength to apply. The first entry becomes the model's default.
struct GlpVectorRequest: Equatable, Sendable {
    var path: String
    var alpha: Double?
}

/// The list edits the popover makes, kept pure so a test can reach them.
enum GlpVectorList {
    static func requests(from vectors: [GlpVector]) -> [GlpVectorRequest] {
        vectors.map { GlpVectorRequest(path: $0.path, alpha: $0.alpha) }
    }

    /// A new vector goes first when the model has none (so it becomes the
    /// default), otherwise it is appended.
    static func adding(path: String, alpha: Double? = nil, to vectors: [GlpVector]) -> [GlpVectorRequest] {
        requests(from: vectors) + [GlpVectorRequest(path: path, alpha: alpha)]
    }

    static func removing(path: String, from vectors: [GlpVector]) -> [GlpVectorRequest] {
        requests(from: vectors.filter { $0.path != path })
    }

    /// The chosen entry moves to the front, which is what makes it the default.
    static func makingDefault(path: String, in vectors: [GlpVector]) -> [GlpVectorRequest] {
        guard let chosen = vectors.first(where: { $0.path == path }) else {
            return requests(from: vectors)
        }
        return [GlpVectorRequest(path: chosen.path, alpha: chosen.alpha)]
            + requests(from: vectors.filter { $0.path != path })
    }

    static func body(model: String, vectors: [GlpVectorRequest]) -> [String: Any] {
        ["model": model, "vectors": vectors.map { request -> [String: Any] in
            var entry: [String: Any] = ["path": request.path]
            if let alpha = request.alpha { entry["alpha"] = alpha }
            return entry
        }]
    }
}
