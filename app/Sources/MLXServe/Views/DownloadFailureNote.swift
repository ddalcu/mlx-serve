import SwiftUI

/// A failed transfer's whole reason, selectable, with a way to put the row away.
struct DownloadFailureNote: View {
    let repoId: String
    let error: String
    @EnvironmentObject var downloads: DownloadManager

    var body: some View {
        HStack(alignment: .top, spacing: 4) {
            // A long reason scrolls, so it cannot stretch a table row or the menu bar panel.
            HeightCap(limit: 64) {
                ScrollView {
                    Text(error)
                        .font(.app(.caption2))
                        .foregroundStyle(.red)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .scrollBounceBehavior(.basedOnSize)
            }
            Button { downloads.dismissFailure(repoId) } label: {
                Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Dismiss")
        }
    }
}

/// A scroll view takes all the height offered; this gives it its content's height, up to `limit`.
private struct HeightCap: Layout {
    let limit: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let content = subviews[0].sizeThatFits(ProposedViewSize(width: proposal.width, height: nil))
        return CGSize(width: content.width, height: min(content.height, limit))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews[0].place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
    }
}
