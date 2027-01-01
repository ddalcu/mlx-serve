import Foundation

/// What a chat's composer holds that has not been sent.
struct ComposerDraft {
    var text = ""
    var images: [PendingImage] = []
    var docs: [PendingTextDoc] = []
    var videos: [ChatVideo] = []
    var audio: [ChatAudio] = []

    var isBlank: Bool { text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    var isEmpty: Bool { isBlank && images.isEmpty && docs.isEmpty && videos.isEmpty && audio.isEmpty }
}

/// One draft per chat. Not observed: the composer reads it only as it comes and goes.
/// The text is kept on disk; attachments last until the app quits.
final class ComposerDrafts {
    private var drafts: [UUID: ComposerDraft] = [:]
    private var savedTexts: [UUID: String] = [:]
    private let url: URL
    /// The composer on screen: true when it took the attachments itself.
    var onScreen: ((ComposerDraft, UUID) -> Bool)?

    init(url: URL = URL(fileURLWithPath: ChatStore.inAppFolder("composer-drafts.json"))) {
        self.url = url
        if let data = try? Data(contentsOf: url),
           let texts = try? JSONDecoder().decode([UUID: String].self, from: data) {
            savedTexts = texts
            drafts = texts.mapValues { ComposerDraft(text: $0) }
        }
    }

    func draft(for id: UUID) -> ComposerDraft { drafts[id] ?? ComposerDraft() }

    func stash(_ draft: ComposerDraft, for id: UUID) {
        drafts[id] = draft.isEmpty ? nil : draft
        save()
    }

    /// Adds `items`' attachments to `id`, whether or not its composer is on screen.
    func attach(_ items: ComposerDraft, to id: UUID) {
        guard onScreen?(items, id) != true else { return }
        var draft = draft(for: id)
        draft.images += items.images
        draft.docs += items.docs
        draft.videos += items.videos
        draft.audio += items.audio
        stash(draft, for: id)
    }

    func forget(_ ids: Set<UUID>) {
        ids.forEach { drafts[$0] = nil }
        save()
    }

    private func save() {
        let texts = drafts.filter { !$0.value.isBlank }.mapValues(\.text)
        guard texts != savedTexts, let data = try? JSONEncoder().encode(texts),
              (try? data.write(to: url, options: .atomic)) != nil else { return }
        savedTexts = texts
    }
}
