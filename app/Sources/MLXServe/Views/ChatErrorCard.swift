import SwiftUI

/// The transcript's failure row.
///
/// Replaces `[Error: …]` glued onto the assistant's own text, which read as
/// something the model had said and gave the user nothing to do about it. The
/// card states what happened in the app's own voice and — for the one failure
/// that is fixable from here — offers the setting that fixes it.
struct ChatErrorCard: View {
    let notice: ChatErrorNotice
    /// Opens Settings at the context-size control. Passed in rather than reached
    /// for so the card stays renderable outside the chat window.
    let onIncreaseContext: () -> Void
    /// Set only on the latest failure while nothing is running.
    var onRetry: (() -> Void)?

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.circle")
                .font(.app(.title3, weight: .medium))
                .foregroundStyle(.red)
                .padding(.top, 1)

            VStack(alignment: .leading, spacing: 6) {
                Text(L10n.text(notice.headline))
                    .font(.app(.callout).weight(.semibold))
                    .foregroundStyle(.red)
                if notice.kind == .memory, let onRetry {
                    ChatMemoryRecovery(message: notice.detail, onRetry: onRetry)
                } else {
                    Text(L10n.text(notice.detail))
                        .font(.app(.callout))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                    if notice.offersContextAction {
                        pill("Increase Context Size", icon: "arrow.up.forward.square", action: onIncreaseContext)
                            .help("Open Settings → Context size. A larger window needs more memory and takes effect when the server restarts.")
                    } else if let onRetry {
                        pill("Retry", icon: "arrow.clockwise", action: onRetry)
                    }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background(Color.red.opacity(0.10))
        .clipShape(RoundedRectangle(cornerRadius: ChatMetrics.bubbleCornerRadius))
        .overlay(
            RoundedRectangle(cornerRadius: ChatMetrics.bubbleCornerRadius)
                .stroke(Color.red.opacity(0.25), lineWidth: 1)
        )
        .contextMenu {
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(notice.message, forType: .string)
            } label: { Text("Copy Error")
                .font(.app(.body)) }
        }
    }
}

/// The image and video panes' memory recovery, on the chat card: names the other
/// loaded models and unloads them before trying the reply again.
private struct ChatMemoryRecovery: View {
    let message: String
    let onRetry: () -> Void

    @EnvironmentObject var appState: AppState
    @EnvironmentObject var server: ServerManager
    @State private var found: MediaErrorNotice?
    @State private var failure: String?
    @State private var unloading = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(failure ?? found?.displayMessage ?? message)
                .font(.app(.callout))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            if let found, !found.canUnloadAndRetry {
                pill("Retry", icon: "arrow.clockwise", action: onRetry)
            } else if let found {
                Button { unload(found.otherModelIds) } label: {
                    Text("Unload other models and retry")
                        .font(.app(.callout))
                }
                .buttonStyle(.borderedProminent)
                .disabled(unloading)
                .padding(.top, 2)
            }
        }
        .task { found = await lookUp() }
    }

    private func lookUp() async -> MediaErrorNotice {
        let session = appState.chatSessions.first { $0.id == appState.activeChatId }
        let path = appState.agents.agent(id: session?.agentId)?.modelPath ?? appState.selectedModelPath
        let model = server.chatRequestModelId(selectedPath: path) ?? ""
        let live = (try? await server.api.fetchAllModels(port: server.port)) ?? []
        return MediaErrorNotice.resolve(
            message: message, isMemoryFailure: true, models: live,
            requestedRepo: model, requestedDirBasename: URL(fileURLWithPath: model).lastPathComponent,
            loadedModelId: model, isRemote: !server.chatIsLocal)
    }

    private func unload(_ ids: [String]) {
        unloading = true
        Task {
            defer { unloading = false }
            switch await MediaErrorNotice.unloadModels(ids, server: server) {
            case .completed: onRetry()
            case .cancelled: break
            case .skippedBusy(let busy): failure = MediaErrorNotice.busyUnloadMessage(busyIds: busy)
            case .failed(let failed, let detail):
                failure = MediaErrorNotice.unloadFailureMessage(failedIds: failed, detail: detail)
            }
        }
    }
}

private func pill(_ title: LocalizedStringKey, icon: String, action: @escaping () -> Void) -> some View {
    Button(action: action) {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.app(.subheadline, weight: .medium))
            Text(title)
                .font(.app(.callout).weight(.medium))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .contentShape(Capsule())
    }
    .buttonStyle(.plain)
    .background(Color.primary.opacity(0.08))
    .clipShape(Capsule())
    .overlay(Capsule().stroke(Color.primary.opacity(0.15), lineWidth: 1))
    .padding(.top, 2)
}
