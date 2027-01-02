import SwiftUI

/// ⌘L: the model switcher. A search field over every model this chat can be
/// pointed at — the composer's pill is the same list for the mouse, this is the
/// one for the keyboard: type to narrow, ↑/↓ to move, Return to load, Esc out.
///
/// Every decision it makes is `ModelPalette`'s (rows, filtering, where the
/// selection opens, how the arrows behave); this draws them and reports a pick.
struct ModelPaletteSheet: View {
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var server: ServerManager
    @EnvironmentObject var downloads: DownloadManager

    /// Optional callback so the host (`ChatModelPill`) can close the popover and
    /// present `ModelSettingsSheet` cleanly over the chat window.
    var onOpenSettings: ((ModelSettingsRequest) -> Void)? = nil

    @State private var query = ""
    /// Index into the FILTERED rows. Read through `ModelPalette.clamped`, never
    /// raw: typing shrinks the list under it.
    @State private var selection: Int?
    /// The row the keyboard (or opening) last selected, scrolled into view. The
    /// mouse moves `selection` alone: scrolling under the pointer would move
    /// the hover onto another row, and that one would scroll again.
    @State private var revealed: String?
    /// Cached palette rows, filtered matches, grouped sections, and settings file
    /// so pointer hover only flips the two affected rows instead of rebuilding
    /// 100+ rows on every mouse move.
    @State private var allRows: [ModelPaletteRow] = []
    @State private var matches: [ModelPaletteRow] = []
    @State private var groupedSections: [ModelPaletteSection] = []
    @State private var settingsFile = ModelSettingsFile()
    @State private var fallbackSettings: ModelSettingsRequest?
    @FocusState private var searchFocused: Bool

    /// The row the chat is on right now, so it opens on the model already
    /// answering and ⌘L + Return is a no-op.
    private var currentTag: String {
        appState.chatModelTag
    }

    var body: some View {
        let clampedSelection = ModelPalette.clamped(selection, count: matches.count)
        let activeTag = currentTag
        let customRoot = downloads.customRoot
        VStack(spacing: 0) {
            searchField
            Divider()
            if matches.isEmpty {
                emptyState
            } else {
                list(clampedSelection: clampedSelection, activeTag: activeTag, customRoot: customRoot)
            }
            Divider()
            footer
        }
        .frame(width: 520, height: 420)
        // Esc closes. The sheet is not blocking — it configures the next
        // message, it does not gate it — so SwiftUI's own dismissal is the
        // right behaviour and nothing intercepts the binding.
        .onExitCommand { close() }
        .sheet(item: $fallbackSettings, onDismiss: { settingsFile = ModelSettingsFile.load() }) { req in
            ModelSettingsSheet(request: req)
                .environmentObject(appState)
                .environmentObject(server)
                .environmentObject(downloads)
        }
        .onAppear {
            settingsFile = ModelSettingsFile.load()
            rebuildRows()
            select(ModelPalette.selection(in: matches, current: currentTag))
            // Async so the focus lands after the sheet becomes key — the same
            // turn the quick launcher's field needs.
            DispatchQueue.main.async { searchFocused = true }
            // The list is read from `localModels`; a model that landed while
            // another window was up must be in it.
            appState.refreshModels()
        }
        .onChange(of: query) { _, _ in
            rebuildMatches()
            // A new filter re-aims at the current model when it survived the
            // narrowing, and at the top row otherwise — never at whatever
            // index the old list happened to be on.
            select(ModelPalette.selection(in: matches, current: currentTag))
        }
        .onReceive(appState.$localModels.dropFirst()) { rebuildRows(local: $0) }
        .onReceive(server.$allModels.dropFirst()) { rebuildRows(served: $0) }
        .onChange(of: server.status) { _, _ in rebuildRows() }
        .onChange(of: appState.selectedModelPath) { _, _ in rebuildRows() }
    }

    // MARK: - Pieces

    private var searchField: some View {
        HStack(spacing: 10) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(.secondary)
            TextField("Search models…", text: $query)
                .textFieldStyle(.plain)
                .font(.app(.title2))
                .focused($searchFocused)
                .onSubmit { pickSelected() }
                .onKeyPress(.upArrow) { moveSelection(-1) }
                .onKeyPress(.downArrow) { moveSelection(1) }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
    }

    private func list(clampedSelection: Int?, activeTag: String, customRoot: String?) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0, pinnedViews: [.sectionHeaders]) {
                    ForEach(groupedSections) { group in
                        Section {
                            // Identity is the row's tag ONLY: an index `.id` here
                            // makes the lazy stack draw the row it cached for that
                            // index before the filter changed.
                            ForEach(group.entries) { entry in
                                let path = entry.row.localPath
                                let hasOverrides = path.map { settingsFile.hasSettings(for: $0) } ?? false
                                ModelPaletteRowView(
                                    index: entry.index,
                                    row: entry.row,
                                    isCurrent: entry.row.tag == activeTag,
                                    isSelected: clampedSelection == entry.index,
                                    hasOverrides: hasOverrides,
                                    onPick: { pick(entry.row) },
                                    onHoverEnter: { if selection != entry.index { selection = entry.index } },
                                    onOpenSettings: path.map { p in
                                        { openSettings(path: p, title: entry.row.title) }
                                    }
                                )
                                .equatable()
                            }
                        } header: {
                            Text(ModelPalette.heading(group.section, customFolder: customRoot))
                                .font(.app(.caption).weight(.semibold))
                                .foregroundStyle(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 16)
                                .padding(.vertical, 6)
                                .background(.bar)
                        }
                    }
                }
            }
            .onChange(of: revealed) { _, tag in
                // Keyboard movement has to bring its row with it, or ↓ walks
                // the highlight off the bottom of a scrolled list.
                if let tag { proxy.scrollTo(tag) }
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 10) {
            Spacer()
            Text(L10n.text(allRows.isEmpty ? "No chat models on this Mac" : "No models match “\(query)”"))
                .foregroundStyle(.secondary)
            // With nothing to pick, the one useful thing is the way to get a
            // model — the same door the pill's last row opens.
            if allRows.isEmpty {
                Button {
                    close()
                    appState.showModels()
                } label: { Text("Manage Models…")
                    .font(.app(.body)) }
            }
            Spacer()
        }
        .frame(maxWidth: .infinity)
    }

    private var footer: some View {
        HStack(spacing: 12) {
            Text("↑↓ move · ↩ switch · esc close")
                .font(.app(.caption2))
                .foregroundStyle(.tertiary)
            Spacer()
            Button {
                close()
                appState.showModels()
            } label: { Text("Manage Models…")
                .font(.app(.body)) }
            .buttonStyle(.plain)
            .font(.app(.caption))
            .foregroundStyle(Color.accentColor)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }

    // MARK: - Cache

    /// A publisher passes what changed: it fires before its object holds the new value.
    private func rebuildRows(local: [LocalModel]? = nil, served: [ModelInfo]? = nil) {
        let highlighted = ModelPalette.tag(at: selection, in: matches)
        let served = served ?? server.allModels
        // `rows` itself keeps only the LAN peers that advertise chat.
        allRows = ModelPalette.rows(local: local ?? appState.localModels, lan: served, served: served,
                                    selectedPath: appState.selectedModelPath, serverStatus: server.status)
        rebuildMatches()
        if let highlighted {
            selection = ModelPalette.selection(in: matches, current: highlighted)
        }
    }

    private func rebuildMatches() {
        matches = ModelPalette.filtered(allRows, query: query)
        groupedSections = ModelPalette.grouped(matches)
    }

    // MARK: - Actions

    private func moveSelection(_ delta: Int) -> KeyPress.Result {
        let index = ModelPalette.move(ModelPalette.clamped(selection, count: matches.count),
                                      by: delta, count: matches.count)
        select(index)
        if let index, matches.indices.contains(index) {
            AccessibilityNotification.Announcement(matches[index].spokenLabel).post()
        }
        return .handled
    }

    /// Select a row and scroll it into view.
    private func select(_ index: Int?) {
        selection = index
        revealed = ModelPalette.tag(at: index, in: matches)
    }

    private func pickSelected() {
        guard let tag = ModelPalette.tag(at: ModelPalette.clamped(selection, count: matches.count),
                                         in: matches) else { return }
        apply(tag)
    }

    private func pick(_ row: ModelPaletteRow) { apply(row.tag) }

    private func apply(_ tag: String) {
        // What a pick MEANS is `AppState.applyChatModelPick` — the palette
        // decides which row, never what loading it involves.
        appState.applyChatModelPick(tag)
        close()
    }

    private func openSettings(path: String, title: String) {
        let req = ModelSettingsRequest(path: path, title: title)
        if let onOpenSettings {
            onOpenSettings(req)
        } else {
            fallbackSettings = req
        }
    }

    private func close() { appState.modelPalettePresented = false }
}

extension ModelPaletteRow {
    var spokenLabel: String {
        [author, L10n.text(title), L10n.text(detail)].filter { !$0.isEmpty }.joined(separator: ", ")
    }
}

/// Equatable leaf row so moving the pointer only redraws the old and new
/// highlighted rows instead of re-diffing the whole palette.
struct ModelPaletteRowView: View, Equatable {
    /// Position in the filtered list: what hovering selects.
    let index: Int
    let row: ModelPaletteRow
    let isCurrent: Bool
    let isSelected: Bool
    let hasOverrides: Bool
    let onPick: () -> Void
    let onHoverEnter: () -> Void
    let onOpenSettings: (() -> Void)?

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.index == rhs.index
            && lhs.row == rhs.row
            && lhs.isCurrent == rhs.isCurrent
            && lhs.isSelected == rhs.isSelected
            && lhs.hasOverrides == rhs.hasOverrides
            && (lhs.onOpenSettings == nil) == (rhs.onOpenSettings == nil)
    }

    var body: some View {
        // The insets are inside the buttons, so the whole row takes clicks.
        HStack(spacing: 0) {
            Button(action: onPick) {
                HStack(spacing: 10) {
                    // The checkmark says which model is answering NOW; the
                    // highlight says which one Return would load. Two different
                    // facts, so they are two different marks.
                    Image(systemName: isCurrent ? "checkmark" : "cpu")
                        .font(.app(.callout, weight: .medium))
                        .foregroundStyle(isCurrent ? Color.accentColor : .secondary)
                        .frame(width: 16)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        HStack(alignment: .firstTextBaseline, spacing: 5) {
                            if !row.author.isEmpty {
                                Text(row.author)
                                    .font(.app(.caption))
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            Text(L10n.text(row.title))
                                .font(.app(.rowTitle).weight(.medium))
                                .lineLimit(1)
                        }
                        if !row.detail.isEmpty {
                            Text(L10n.text(row.detail))
                                .font(.app(.caption))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                    Spacer(minLength: 0)
                    if row.isLoaded {
                        Circle()
                            .fill(.green)
                            .frame(width: 8, height: 8)
                            .padding(.leading, 6)
                            .accessibilityLabel(L10n.text(ModelPalette.loadedSection))
                            .help(L10n.text(ModelPalette.loadedSection))
                    }
                }
                .padding(.leading, 16)
                .padding(.trailing, onOpenSettings == nil ? 16 : 8)
                .padding(.vertical, 7)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(isCurrent ? .isSelected : [])

            if let onOpenSettings {
                Button(action: onOpenSettings) {
                    Image(systemName: "slider.horizontal.3")
                        .foregroundStyle(hasOverrides ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                        .padding(4)
                        .padding(.trailing, 12)
                        .frame(maxHeight: .infinity)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .font(.app(.callout))
                .help(hasOverrides ? "Model settings (this model has its own context / KV settings)" : "Model settings")
            }
        }
        // The settings button fills the row's height, no more.
        .fixedSize(horizontal: false, vertical: true)
        .background(isSelected ? Color.accentColor.opacity(0.18) : Color.clear)
        .contentShape(Rectangle())
        // The highlight follows the mouse, so Return picks what it points at.
        .onHover { if $0 { onHoverEnter() } }
    }
}
