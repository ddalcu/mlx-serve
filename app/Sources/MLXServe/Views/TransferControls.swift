import SwiftUI

/// Pause (or Resume) and Cancel beside a transfer's progress: every download surface offers the same pair.
struct TransferControls: View {
    let paused: Bool
    let onPause: () -> Void
    let onResume: () -> Void
    let onCancel: () -> Void

    var body: some View {
        HStack(spacing: 4) {
            Button(action: paused ? onResume : onPause) {
                Image(systemName: paused ? "play.circle.fill" : "pause.circle.fill")
                    .foregroundStyle(paused ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
            }
            .buttonStyle(.plain)
            .help(paused ? "Resume download" : "Pause download")
            Button(action: onCancel) {
                Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Cancel download")
        }
    }
}
