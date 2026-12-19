import SwiftUI
import AppKit

/// Vertical list of past generations, shared by the Image and Video panes.
/// Every file the service wrote stays listed (newest first, capped by the
/// service); clicking a row previews it in the pane that owns it.
///
/// Two row shapes off one component: a thumbnail cell for pictures (the file
/// itself is the label) and a plain glyph row for everything else.
struct MediaHistoryShelf: View {
    let paths: [String]
    /// The path the pane is showing — its row is lit.
    var currentPath: String? = nil
    /// Draw a downsampled picture instead of `icon` (the image shelf).
    var showsThumbnail: Bool = false
    /// Leading glyph when there is no thumbnail.
    var icon: String = "film"
    let onSelect: (String) -> Void

    var body: some View {
        Group {
            if !paths.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.text("History"))
                        .font(.app(.caption).weight(.semibold))
                        .foregroundStyle(.secondary)
                    ScrollView {
                        VStack(spacing: 2) {
                            ForEach(paths, id: \.self) { path in
                                row(path)
                            }
                        }
                    }
                    .frame(maxHeight: 150)
                }
            }
        }
    }

    private func row(_ path: String) -> some View {
        let current = currentPath == path
        return HStack(spacing: 8) {
            if showsThumbnail {
                ShelfThumbnail(path: path)
            } else {
                Image(systemName: icon)
                    .foregroundStyle(current ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                    .frame(width: 16)
            }
            Text(URL(fileURLWithPath: path).lastPathComponent)
                .font(.app(.caption))
                .lineLimit(1).truncationMode(.middle)
                .help(path)
            Spacer()
            Button {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
            } label: { Image(systemName: "folder") }
            .buttonStyle(.borderless)
            .foregroundStyle(.secondary)
            .help("Reveal in Finder")
        }
        .padding(.vertical, 3)
        .padding(.horizontal, 6)
        .background(
            RoundedRectangle(cornerRadius: 5)
                .fill(current ? Color.accentColor.opacity(0.12) : Color.clear)
        )
        .contentShape(Rectangle())
        .onTapGesture { onSelect(path) }
    }
}

/// One shelf cell's picture: the file downsampled to cell size, decoded off
/// the main thread. A generation is megapixels; sixty full-size decodes for
/// thirty-point squares is hundreds of MB the shelf has no use for.
private struct ShelfThumbnail: View {
    let path: String
    @State private var image: NSImage?

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 4).fill(Color.secondary.opacity(0.10))
            if let image {
                Image(nsImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                Image(systemName: "photo")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 30, height: 30)
        .clipShape(RoundedRectangle(cornerRadius: 4))
        .task(id: path) {
            let loaded = await MediaImage.load(url: URL(fileURLWithPath: path), maxPixel: 60)
            if !Task.isCancelled { image = loaded }
        }
    }
}
