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
    /// Where an unreadable store was kept, so the next save cannot destroy it.
    private(set) var unreadableURL: URL?
    /// An unreadable store still sits at `url`: no save may overwrite it yet.
    private var rescuePending = false
    /// A read failed before the store could be loaded: drafts typed since wait
    /// in memory until the store on disk is read back and merged.
    private var needsRecovery = false
    /// The last read or write failure; nil once a save lands.
    private(set) var lastError: Error?
    /// The composer on screen: true when it took the attachments itself.
    var onScreen: ((ComposerDraft, UUID) -> Bool)?

    init(url: URL = URL(fileURLWithPath: ChatStore.inAppFolder("composer-drafts.json"))) {
        self.url = url
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch where Self.isMissing(error) {
            return
        } catch {
            lastError = error
            NSLog("[drafts] %@", "could not read composer drafts: \(error)")
            needsRecovery = true
            return
        }
        decode(data)
    }

    /// Only a file that is not there is an empty store; any other read failure
    /// leaves the existing drafts on disk, so nothing may write over them yet.
    private static func isMissing(_ error: Error) -> Bool {
        let ns = error as NSError
        return (ns.domain == NSCocoaErrorDomain && ns.code == CocoaError.Code.fileReadNoSuchFile.rawValue)
            || (ns.domain == NSPOSIXErrorDomain && ns.code == Int(ENOENT))
    }

    /// A save rewrites the whole file: a store that will not decode must leave
    /// the path first, or the next draft destroys every other chat's text.
    private func decode(_ data: Data, merging: Bool = false) {
        do {
            let texts = try JSONDecoder().decode([UUID: String].self, from: data)
            if merging {
                for (id, text) in texts where drafts[id] == nil {
                    drafts[id] = ComposerDraft(text: text)
                }
            } else {
                drafts = texts.mapValues { ComposerDraft(text: $0) }
            }
            savedTexts = texts
        } catch {
            lastError = error
            NSLog("[drafts] %@", "could not read composer drafts: \(error)")
            quarantineUnreadable()
            rescuePending = unreadableURL == nil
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

    /// Keeps the bytes of a store that would not decode: a move, or a copy when
    /// the move fails. A name already on disk refuses both, so pick a fresh one.
    private func quarantineUnreadable() {
        let stamp = Self.stamp.string(from: Date())
        let dir = url.deletingLastPathComponent()
        var dest = dir.appendingPathComponent("\(url.lastPathComponent).unreadable-\(stamp)")
        var dup = 1
        while FileManager.default.fileExists(atPath: dest.path) {
            dup += 1
            dest = dir.appendingPathComponent("\(url.lastPathComponent).unreadable-\(stamp)-\(dup)")
        }
        do {
            try FileManager.default.moveItem(at: url, to: dest)
        } catch {
            guard (try? FileManager.default.copyItem(at: url, to: dest)) != nil else { return }
        }
        unreadableURL = dest
    }

    private static let stamp: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter
    }()

    /// Reads back a store an earlier read blocked, under the drafts typed since.
    /// False means the store is still out of reach and no save may land.
    private func recoverStoreIfNeeded() -> Bool {
        guard needsRecovery else { return true }
        do {
            decode(try Data(contentsOf: url), merging: true)
        } catch where Self.isMissing(error) {
        } catch {
            lastError = error
            NSLog("[drafts] %@", "could not read composer drafts: \(error)")
            return false
        }
        guard !rescuePending else { return false }
        needsRecovery = false
        return true
    }

    private func save() {
        guard recoverStoreIfNeeded() else { return }
        let texts = drafts.filter { !$0.value.isBlank }.mapValues(\.text)
        guard texts != savedTexts else { return }
        if rescuePending {
            quarantineUnreadable()
            rescuePending = unreadableURL == nil
            guard !rescuePending else { return }
        }
        do {
            let data = try JSONEncoder().encode(texts)
            try data.write(to: url, options: .atomic)
        } catch {
            // savedTexts stays at the last stored state, so the next save retries.
            lastError = error
            NSLog("[drafts] %@", "could not save composer drafts: \(error)")
            return
        }
        savedTexts = texts
        lastError = nil
    }
}
