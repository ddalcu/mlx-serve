import Foundation

/// One "best model of this type for your Mac" entry on the welcome screen: a
/// category label, the model, and one (very short) sentence on what it's good
/// at.
struct WelcomeModelPick: Equatable, Identifiable {
    let category: String
    let pick: RecommendedModelPick
    /// One sentence — what this kind of model is really good at.
    let strength: String
    var id: String { pick.id }
}

/// The welcome screen's rows: what this Mac is offered (`RecommendedModelPick.picks`), best first.
enum WelcomeModelPicks {
    static func forMemory(_ memory: SystemMemoryInfo) -> [WelcomeModelPick] {
        RecommendedModelPick.picks(for: memory).map {
            let category = switch $0.family {
            case .qwen: "Coding & agents"
            case .largest: "Frontier"
            default: "General"
            }
            return WelcomeModelPick(category: category, pick: $0, strength: $0.tagline)
        }
    }
}
