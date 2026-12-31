import SwiftUI

struct UndoDeleteBar: View {
    @EnvironmentObject var appState: AppState

    var body: some View {
        if let deleted = appState.deletedChats {
            HStack(spacing: 12) {
                Text(deleted.ids.count == 1 ? L10n.text("Chat deleted.")
                        : L10n.format("%@ chats deleted.", String(deleted.ids.count)))
                    .font(.app(.callout))
                Button { appState.undoDeleteChats() } label: {
                    Text("Undo")
                        .font(.app(.callout).weight(.semibold))
                }
                .buttonStyle(.link)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 9)
            .background(.regularMaterial, in: Capsule())
            .overlay(Capsule().stroke(Color.primary.opacity(0.15), lineWidth: 1))
            .padding(.top, 10)
        }
    }
}
