import Foundation

/// The Loops section's decisions (story qwen4-loop-ui): the gate that shows the section, the
/// enablement of its depth/ω/ref rows, the reason row, ω validation, the ref picker's values
/// and the `loopcd` object's shape. The sheet renders; this decides.
extension ModelSettingsApply {
    /// The section shows when the server's row advertises the loop adapter, or — when the row has
    /// no capability (an older server, an unloaded stub) — the model is a Qwen4.
    static func loopGate(capabilities: [String], modelType: String?) -> Bool {
        capabilities.contains("loop_adapter") || modelType?.hasPrefix("qwen4") == true
    }

    /// The default location the `loop` setting auto-detects: `<model>/loop/loop_adapter_mlx.json`.
    /// Fallback for rows from a pre-feature server; the row's `loop_sidecar` is the primary signal.
    static func loopSidecarPresent(modelDir: String) -> Bool {
        FileManager.default.fileExists(atPath: (modelDir as NSString).appendingPathComponent("loop/loop_adapter_mlx.json"))
    }

    /// Depth, ω and ref load against a sidecar: the default location's, or a custom folder the
    /// user set (the server validates it at load). "auto" with no sidecar finds nothing to load.
    static func loopControlsEnabled(sidecar: Bool, loopSetting: String?) -> Bool {
        sidecar || (loopSetting != nil && loopSetting != "off" && loopSetting != "auto")
    }

    /// The "Map effort to loop count" row: like the depth/ω/ref rows, but an explicit "off"
    /// disables it too — with the loop off there is no depth for effort to map to.
    static func loopEffortControlsEnabled(sidecar: Bool, loopSetting: String?) -> Bool {
        loopSetting != "off" && loopControlsEnabled(sidecar: sidecar, loopSetting: loopSetting)
    }

    /// The reason row's text, shown only while the depth/ω/ref rows are inert.
    static func loopDisabledReason(sidecar: Bool, loopSetting: String?) -> String? {
        loopControlsEnabled(sidecar: sidecar, loopSetting: loopSetting) ? nil
            : "No sidecar detected — loop stays off. Add loop/loop_adapter_mlx.json to the model folder, or set a custom path. Depth and LoopCD need a sidecar."
    }

    /// The ω field: blank = manifest default, a finite number ≥ 0 = the value (0 = off), anything
    /// else cannot be stored and blocks the save.
    enum LoopOmegaEdit: Equatable { case clear, set(Double), keep }

    static func loopOmegaEdit(_ text: String) -> LoopOmegaEdit {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return .clear }
        guard let v = Double(trimmed), v.isFinite, v >= 0 else { return .keep }
        return .set(v)
    }

    static func loopOmegaRejection(_ text: String) -> String? {
        loopOmegaEdit(text) != .keep ? nil : "LoopCD ω must be a number ≥ 0, or blank for the manifest default."
    }

    /// The ref picker's values: the server's strict `{"ref": …}` strings.
    enum LoopRefChoice: String, CaseIterable {
        case first
        case prev

        var label: String { self == .first ? "First pass" : "Previous pass" }
    }

    /// The `loopcd` object the sheet writes: only the keys the fields set — the server's parser is
    /// strict, unknown keys and `mode` beside ω/ref are refused. nil = nothing set, so a stored
    /// shape (hand-edited included) stays as written.
    static func loopCdObject(omega: Double?, ref: String?) -> [String: Any]? {
        var out: [String: Any] = [:]
        if let omega { out["omega"] = omega }
        if let ref { out["ref"] = ref }
        return out.isEmpty ? nil : out
    }

    /// The stored `loopcd` read back into the sheet's fields: a mode name, garbage, or a shape the
    /// Qwen4 UI does not model leaves them blank.
    static func loopCdFields(_ stored: Any?) -> (omegaText: String, ref: String) {
        guard let cd = stored as? [String: Any] else { return ("", "") }
        let omega = (cd["omega"] as? Double).map { String($0) } ?? ""
        let ref = cd["ref"] as? String ?? ""
        return (omega, LoopRefChoice(rawValue: ref) != nil ? ref : "")
    }
}