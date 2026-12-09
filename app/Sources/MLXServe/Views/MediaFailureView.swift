import SwiftUI

/// Failure state shared by the Image and Video generation panes.
struct MediaFailureView: View {
    let notice: MediaErrorNotice
    let onUnloadAndRetry: () -> Void
    let onShowLog: () -> Void

    var body: some View {
        ContentUnavailableView {
            Label(
                notice.isMemoryFailure ? L10n.text("Not enough memory") : L10n.text("Failed"),
                systemImage: "exclamationmark.triangle"
            )
            .font(.app(.body))
        } description: {
            Text(notice.displayMessage)
                .font(.app(.body))
        } actions: {
            VStack(spacing: 8) {
                if notice.canUnloadAndRetry {
                    Button(action: onUnloadAndRetry) {
                        Text("Unload other models and retry")
                            .font(.app(.body))
                    }
                    .buttonStyle(.borderedProminent)
                }
                Button(action: onShowLog) {
                    Text("Show log")
                        .font(.app(.body))
                }
            }
        }
    }
}
