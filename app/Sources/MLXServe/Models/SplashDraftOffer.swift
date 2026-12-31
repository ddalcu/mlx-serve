import AppKit

/// `splash_draft` on a `/v1/models` row: a download is all that keeps this pack on MLX. The server decides that
/// (hardware, family, engine, memory) and states the draft's license.
struct SplashDraftOffer: Equatable {
    let repo: String
    let license: String
    let bytes: Int

    static func parse(_ value: Any?) -> SplashDraftOffer? {
        guard let o = value as? [String: Any], let repo = o["repo"] as? String, !repo.isEmpty,
              let license = o["license"] as? String, let bytes = (o["bytes"] as? NSNumber)?.intValue else { return nil }
        return SplashDraftOffer(repo: repo, license: license, bytes: bytes)
    }

    /// Fetched like any drafter Model Settings offers: into `draftersRoot`, where the server looks.
    var gem: DrafterGem { DrafterGem(kind: .dflash2, repo: repo, subfolder: nil, sizeGB: Double(bytes) / 1e9) }

    /// The resident model to ask about. A LAN peer downloads for itself.
    static func row(toAskAbout rows: [ModelInfo], skipping: Set<String>) -> ModelInfo? {
        rows.first { $0.loaded && $0.lanPeer == nil && $0.splashDraft != nil && !skipping.contains($0.name) }
    }

    func prompt(model: String) -> (title: String, body: String) {
        (L10n.format("Run %@ on Splash?", ModelDisplayName.pretty(model)),
         L10n.format("Splash, a second engine for Apple Silicon, needs the DFlash2 draft model %@ (%@ download).\n\nDraft license: %@.\n\nUntil then this model runs on MLX. Model Settings can switch it back to MLX at any time.",
                     repo, SystemMemoryInfo.preciseGB(gem.sizeGB), license))
    }

    /// True to download.
    @MainActor
    static func ask(model: String, offer: SplashDraftOffer) -> Bool {
        let (title, body) = offer.prompt(model: model)
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = body
        alert.addButton(withTitle: L10n.text("Download"))
        alert.addButton(withTitle: L10n.text("Keep MLX"))
        AppActivation.focus()
        return alert.runModal() == .alertFirstButtonReturn
    }
}
