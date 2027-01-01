import AppKit
import AVFoundation
import UserNotifications

/// Where a notification's click lands.
enum NotificationRoute: String {
    case image, video, speech, song, sound, model3d, models, downloads

    /// The setting that silences this kind: downloads, or finished creations.
    var setting: WritableKeyPath<ServerOptions, Bool> {
        self == .models || self == .downloads ? \.notifyDownloads : \.notifyCreations
    }

    @MainActor func open(in appState: AppState) {
        func audio(_ tab: AudioGenView.Tab) {
            UserDefaults.standard.set(tab.rawValue, forKey: "audioGenTab")
            appState.showCreate(.audio)
        }
        switch self {
        case .image: appState.showCreate(.image)
        case .video: appState.showCreate(.video)
        case .speech: audio(.voice)
        case .song: audio(.music)
        case .sound: audio(.sound)
        case .model3d: appState.showCreate(.model3d)
        case .models: appState.showModels()
        case .downloads: appState.showModels(.downloads)
        }
    }
}

/// What a finished or failed job says.
struct JobNotification: Equatable {
    /// One per kind, so a newer one replaces the older instead of piling up.
    let identifier: String
    let title: String
    let body: String
    var route: NotificationRoute
    /// The result, for the thumbnail and "Show in Finder".
    var file: String? = nil

    static func generation(_ route: NotificationRoute, prompt: String, seconds: TimeInterval,
                           file: String?, failure: String?) -> JobNotification {
        let words: (ready: String, failed: String)
        switch route {
        case .image: words = (L10n.text("Image ready"), L10n.text("Couldn't make the image"))
        case .video: words = (L10n.text("Video ready"), L10n.text("Couldn't make the video"))
        case .speech: words = (L10n.text("Speech ready"), L10n.text("Couldn't make the speech"))
        case .song: words = (L10n.text("Song ready"), L10n.text("Couldn't make the song"))
        case .sound: words = (L10n.text("Sound ready"), L10n.text("Couldn't make the sound"))
        case .model3d, .models, .downloads: words = (L10n.text("3D model ready"), L10n.text("Couldn't make the 3D model"))
        }
        let body = failure.map(firstLine)
            ?? [clipped(prompt, to: 60), duration(seconds)].filter { !$0.isEmpty }.joined(separator: " · ")
        return JobNotification(identifier: "job.\(route.rawValue)",
                               title: failure == nil ? words.ready : words.failed,
                               body: body, route: route, file: failure == nil ? file : nil)
    }

    static func download(name: String, failure: String?) -> JobNotification {
        guard let failure else {
            return JobNotification(identifier: "download.ready", title: L10n.format("%@ is ready to use", name),
                                   body: "", route: .models)
        }
        return JobNotification(identifier: "download.failed",
                               title: L10n.format("%@ didn't finish downloading", name),
                               body: firstLine(failure), route: .downloads)
    }

    private static func firstLine(_ text: String) -> String {
        clipped(text.split(whereSeparator: \.isNewline).first.map(String.init) ?? "", to: 120)
    }

    /// One line, cut at a word where there is one.
    static func clipped(_ text: String, to limit: Int) -> String {
        let line = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard line.count > limit else { return line }
        var cut = line.prefix(limit + 1)
        if let space = cut.lastIndex(of: " "), cut.distance(from: cut.startIndex, to: space) > limit / 2 {
            cut = cut[..<space]
        } else {
            cut = cut.dropLast()
        }
        return cut.trimmingCharacters(in: .punctuationCharacters.union(.whitespaces)) + "…"
    }

    static func duration(_ seconds: TimeInterval) -> String {
        let total = Int(seconds.rounded())
        if total < 60 { return L10n.format("%lld s", total) }
        let minutes = (total + 30) / 60
        if minutes < 60 { return L10n.format("%lld min", minutes) }
        return L10n.format("%lld h %lld min", minutes / 60, minutes % 60)
    }

    /// A thumbnail for an image or video result. The system MOVES an attached file,
    /// so it only ever gets a temporary copy (or a frame).
    static func attachment(for file: URL) async -> UNNotificationAttachment? {
        let fm = FileManager.default
        let temp = fm.temporaryDirectory.appendingPathComponent("notify-\(UUID().uuidString)")
        let copy: URL
        switch file.pathExtension.lowercased() {
        case "png", "jpg", "jpeg":
            copy = temp.appendingPathExtension(file.pathExtension)
            guard (try? fm.copyItem(at: file, to: copy)) != nil else { return nil }
        case "mp4", "mov":
            let frames = AVAssetImageGenerator(asset: AVURLAsset(url: file))
            frames.appliesPreferredTrackTransform = true
            frames.maximumSize = CGSize(width: 640, height: 640)
            copy = temp.appendingPathExtension("jpg")
            guard let frame = try? await frames.image(at: .zero).image,
                  let jpeg = NSBitmapImageRep(cgImage: frame).representation(using: .jpeg, properties: [:]),
                  (try? jpeg.write(to: copy)) != nil else { return nil }
        default:
            return nil
        }
        return try? UNNotificationAttachment(identifier: "", url: copy)
    }
}

/// Times one generation pane's job and says when its end is worth a notification.
/// Only the panes use it: a chat tool or a task reports through its own surface.
struct LongJob {
    var prompt = ""
    /// Where a click lands when that is not the kind's own page.
    var opens: NotificationRoute?
    private var startedAt: Date?

    mutating func running(now: Date = Date()) {
        if startedAt == nil { startedAt = now }
    }

    /// Back to idle or cancelled: nothing to announce.
    mutating func reset() { startedAt = nil }

    /// A cancelled task can still report a failure (URLSession's own), hence `cancelled`.
    @MainActor @discardableResult
    mutating func ended(_ route: NotificationRoute, file: String? = nil, failure: String? = nil,
                        now: Date = Date(), appActive: Bool = NSApp?.isActive ?? true,
                        cancelled: Bool = Task.isCancelled) -> JobNotification? {
        defer { startedAt = nil }
        guard let startedAt, !cancelled,
              LoadProgress.notifiesReady(after: now.timeIntervalSince(startedAt), appActive: appActive)
        else { return nil }
        var notice = JobNotification.generation(route, prompt: prompt, seconds: now.timeIntervalSince(startedAt),
                                                file: file, failure: failure)
        if let opens { notice.route = opens }
        TaskNotifier.shared.post(notice)
        return notice
    }
}
