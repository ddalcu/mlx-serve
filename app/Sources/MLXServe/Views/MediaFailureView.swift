import SwiftUI

/// Failure state shared by the Image and Video generation panes.
struct MediaFailureView: View {
    let notice: MediaErrorNotice
    let onUnloadAndRetry: () -> Void
    let onShowLog: () -> Void

    var body: some View {
        ContentUnavailableView {
            Label(notice.canUnloadAndRetry ? "Not enough memory" : "Failed",
                  systemImage: "exclamationmark.triangle")
                .font(.app(.body))
        } description: {
            Text(notice.displayMessage)
                .font(.app(.body))
        } actions: {
            if notice.canUnloadAndRetry {
                VStack(spacing: 8) {
                    Button(action: onUnloadAndRetry) {
                        Text("Unload other models and retry")
                            .font(.app(.body))
                    }
                    .buttonStyle(.borderedProminent)
                    Button(action: onShowLog) {
                        Text("Show log")
                            .font(.app(.body))
                    }
                }
            } else {
                Button(action: onShowLog) {
                    Text("Show log")
                        .font(.app(.body))
                }
            }
        }
    }
}
