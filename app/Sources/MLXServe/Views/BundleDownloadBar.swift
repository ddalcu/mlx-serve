import SwiftUI

/// Inline "this model needs downloading" gate for the media-gen panes. Shows a
/// Download button (with the bundle's total size) when the model isn't on disk,
/// live progress while downloading (which component / file), a Retry on
/// failure, or nothing when the bundle is fully present. Bundles pull only the
/// files the engine reads, and LTX's bundle also pulls its Gemma-3 text
/// encoder — all surfaced here as one action.
struct BundleDownloadBar: View {
    let bundle: MediaBundle
    /// When false the bar reports progress and failures but offers no START
    /// button — the Create panes moved that onto the model row itself
    /// (`MediaModelChooser`), so having one here too put two ways to fetch the
    /// same model on screen at once, one of them beside Generate.
    var showsStartButton: Bool = true
    @EnvironmentObject var downloads: DownloadManager
    @EnvironmentObject var appState: AppState

    var body: some View {
        if downloads.bundleReady(bundle) {
            EmptyView()
        } else if let active = downloads.activeBundleComponent(bundle) {
            if active.state.status == .failed {
                failedRow(active.state)
            } else {
                downloadingRow(active)
            }
        } else {
            notStartedRow
        }
    }

    @ViewBuilder
    private var notStartedRow: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(L10n.text(
                 showsStartButton
                 ? "This model isn't downloaded yet."
                 : "This model isn't downloaded yet — use Download above."
))
                // With its own button it sits in Settings, among help text.
                .font(showsStartButton ? .app(.explainer) : .app(.caption)).foregroundStyle(.secondary)
            if showsStartButton {
            Button {
                downloads.startBundle(bundle) { appState.refreshModels() }
            } label: {
                Label("Download (\(bundle.approxSizeLabel))", systemImage: "arrow.down.circle").font(.app(.body))
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            }
            if bundle.components.count > 1 {
                Text(L10n.format("Includes %lld models (e.g. the text encoder).",
                                 Int64(bundle.components.count)))
                    .font(.app(.caption2)).foregroundStyle(.tertiary)
            }
        }
    }

    private func downloadingRow(_ a: (repo: String, index: Int, count: Int, state: DownloadManager.DownloadState)) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                ProgressView(value: a.state.progress).frame(maxWidth: .infinity)
                Text("\(a.state.percentFormatted) \(a.state.speedFormatted)")
                    .font(.app(.caption2).monospacedDigit()).foregroundStyle(.secondary)
                TransferControls(paused: a.state.status == .paused,
                                 cancelWarning: downloads.cancelWarning(bundle),
                                 onPause: { downloads.pauseBundle(bundle) },
                                 onResume: { downloads.startBundle(bundle) { appState.refreshModels() } },
                                 onCancel: { downloads.cancelBundle(bundle) })
            }
            let label = a.state.status == .paused ? L10n.text("Paused: ") : a.count > 1
                ? L10n.format("Downloading model %lld/%lld: ", Int64(a.index), Int64(a.count))
                : L10n.text("Downloading: ")
            Text(label + (a.state.currentFile.isEmpty ? a.state.statusText : a.state.currentFile))
                .font(.app(.caption2)).foregroundStyle(.secondary)
                .lineLimit(1).truncationMode(.middle)
        }
    }

    private func failedRow(_ state: DownloadManager.DownloadState) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(state.error ?? "Download failed")
                .font(.app(.caption2)).foregroundStyle(.red).lineLimit(2)
            Button {
                downloads.startBundle(bundle) { appState.refreshModels() }
            } label: { Text("Retry")
                .font(.app(.body)) }
            .buttonStyle(.bordered).controlSize(.small)
        }
    }
}
