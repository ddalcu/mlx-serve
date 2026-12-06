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

}