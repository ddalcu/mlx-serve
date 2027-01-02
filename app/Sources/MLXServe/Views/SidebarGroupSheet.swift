import SwiftUI

/// Renaming a project never renames its folder.
struct SidebarGroupSheet: View {
    @State var name: String
    let onSubmit: (String) -> Void
    @Environment(\.dismiss) private var dismiss

    private var isBlank: Bool { name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Rename Project").font(.app(.sectionTitle))
            TextField("Project Name", text: $name)
                .textFieldStyle(.roundedBorder)
                .font(.app(.body))
                .onSubmit(submit)
            HStack {
                Spacer()
                Button { dismiss() } label: { Text("Cancel")
                    .font(.app(.body)) }
                    .keyboardShortcut(.cancelAction)
                Button { submit() } label: { Text("Rename")
                    .font(.app(.body)) }
                    .keyboardShortcut(.defaultAction)
                    .disabled(isBlank)
            }
        }
        .padding(20)
        .frame(width: 300)
    }

    private func submit() {
        guard !isBlank else { return }
        onSubmit(name)
        dismiss()
    }
}
