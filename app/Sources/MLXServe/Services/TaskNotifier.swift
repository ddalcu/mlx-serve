import Foundation
import AppKit
import UserNotifications

/// System-notification surface for scheduled tasks: completion, failure, and the
/// actionable "needs approval" prompt that drives the pause/resume flow. Also the
/// `UNUserNotificationCenterDelegate` so taps deep-link into the Tasks window and
/// the Approve/Deny actions resume a paused run.
///
/// Guarded so it is a no-op outside a real app bundle (UNUserNotificationCenter
/// crashes with no bundle identifier — e.g. under `swift test`).
final class TaskNotifier: NSObject, UNUserNotificationCenterDelegate {
    static let shared = TaskNotifier()

    /// Set at startup so notification taps can route back into the scheduler.
    weak var appState: AppState?

    // Category + action identifiers.
    private static let approvalCategory = "TASK_NEEDS_APPROVAL"
    private static let completedCategory = "TASK_COMPLETED"
    private static let failedCategory = "TASK_FAILED"
    private static let jobCategory = "JOB"
    private static let resultCategory = "JOB_RESULT"
    private static let silenceAction = "DONT_SHOW_AGAIN"
    private static let revealAction = "SHOW_IN_FINDER"
    private static let approveAction = "APPROVE"
    private static let denyAction = "DENY"

    /// The notification center traps outside an app bundle (the xctest host has an id).
    private var available: Bool { Bundle.main.bundleURL.pathExtension == "app" }

    func requestAuthorization() {
        guard available else { return }
        let center = UNUserNotificationCenter.current()
        center.delegate = self
        // No .foreground: turning these off must not bring the app forward.
        let silence = UNNotificationAction(identifier: Self.silenceAction,
                                           title: L10n.text("Don't show these again"), options: [])
        center.setNotificationCategories([
            UNNotificationCategory(identifier: Self.approvalCategory, actions: [
                UNNotificationAction(identifier: Self.approveAction,
                                     title: L10n.text("Approve"),
                                     options: [.authenticationRequired]),
                UNNotificationAction(identifier: Self.denyAction,
                                     title: L10n.text("Deny"),
                                     options: [.destructive]),
            ], intentIdentifiers: [], options: []),
            UNNotificationCategory(identifier: Self.completedCategory, actions: [],
                                   intentIdentifiers: [], options: []),
            UNNotificationCategory(identifier: Self.failedCategory, actions: [],
                                   intentIdentifiers: [], options: []),
            UNNotificationCategory(identifier: Self.jobCategory, actions: [silence],
                                   intentIdentifiers: [], options: []),
            UNNotificationCategory(identifier: Self.resultCategory, actions: [
                UNNotificationAction(identifier: Self.revealAction,
                                     title: L10n.text("Show in Finder"), options: [.foreground]),
                silence,
            ], intentIdentifiers: [], options: []),
        ])
        center.requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    // MARK: - Posting

    func notifyCompleted(task: ScheduledTask, run: TaskRun) {
        post(title: L10n.format("✓ %@", task.title),
             body: run.summary ?? L10n.text("Task completed."),
             category: Self.completedCategory, task: task, run: run)
    }

    func notifyFailed(task: ScheduledTask, run: TaskRun) {
        post(title: L10n.format("⚠ %@ failed", task.title),
             body: run.summary ?? L10n.text("The task run failed."),
             category: Self.failedCategory, task: task, run: run)
    }

    func notifyNeedsApproval(task: ScheduledTask, run: TaskRun) {
        let tool = run.pendingApproval?.toolName ?? L10n.text("a tool")
        // The joining period and the reason slot live INSIDE the key: a
        // sentence terminated outside the catalog keeps an ASCII full stop no
        // translator can change (`想要运行“ls”. …` beside the full-width 。 the
        // rest of the Chinese copy uses).
        let reason = run.pendingApproval?.reason ?? ""
        post(title: L10n.format("%@ needs approval", task.title),
             body: L10n.format("Wants to run “%@”. %@", tool, reason),
             category: Self.approvalCategory, task: task, run: run)
    }

    /// A model that took a while to load is ready (`LoadProgress.notifiesReady`).
    func notifyModelReady(name: String) {
        postPlain(title: L10n.format("%@ is ready", name), body: L10n.text("The model finished loading."))
    }

    /// The server exited on its own and is being restarted (`ServerOptions.restartOnCrash`): once per streak.
    func notifyServerRestarting(reason: String) {
        postPlain(title: L10n.text("mlx-serve exited unexpectedly"), body: L10n.format("Restarting it: %@", reason))
    }

    /// A generation or download ended (`JobNotification`).
    func post(_ job: JobNotification) {
        guard available, ServerOptions.load()[keyPath: job.route.setting] else { return }
        Task {
            let content = UNMutableNotificationContent()
            content.title = job.title
            content.body = job.body
            content.sound = .default
            content.userInfo = ["route": job.route.rawValue]
            content.categoryIdentifier = Self.jobCategory
            if let file = job.file {
                content.userInfo["file"] = file
                content.categoryIdentifier = Self.resultCategory
                if let thumbnail = await JobNotification.attachment(for: URL(fileURLWithPath: file)) {
                    content.attachments = [thumbnail]
                }
            }
            try? await UNUserNotificationCenter.current().add(
                UNNotificationRequest(identifier: job.identifier, content: content, trigger: nil))
        }
    }

    private func postPlain(title: String, body: String) {
        guard available else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = String(body.prefix(240))
        content.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil))
    }

    private func post(title: String, body: String, category: String, task: ScheduledTask, run: TaskRun) {
        guard available else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = String(body.prefix(240))
        content.sound = .default
        content.categoryIdentifier = category
        content.userInfo = ["taskId": task.id.uuidString, "runId": run.id.uuidString]
        let request = UNNotificationRequest(identifier: run.id.uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(request)
    }

    // MARK: - Delegate

    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                willPresent notification: UNNotification,
                                withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void) {
        completionHandler([.banner, .sound])
    }

    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                didReceive response: UNNotificationResponse,
                                withCompletionHandler completionHandler: @escaping () -> Void) {
        let info = response.notification.request.content.userInfo
        let taskId = (info["taskId"] as? String).flatMap(UUID.init)
        let runId = (info["runId"] as? String).flatMap(UUID.init)
        let action = response.actionIdentifier
        Task { @MainActor in
            guard let appState = self.appState else { completionHandler(); return }
            if let route = (info["route"] as? String).flatMap(NotificationRoute.init) {
                if action == Self.silenceAction {
                    appState.serverOptions[keyPath: route.setting] = false
                } else if action == Self.revealAction, let file = info["file"] as? String {
                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: file)])
                } else {
                    route.open(in: appState)
                    NSApplication.shared.activate(ignoringOtherApps: true)
                }
                completionHandler()
                return
            }
            switch action {
            case Self.approveAction:
                if let runId { appState.taskScheduler.resume(runId: runId, approved: true) }
            case Self.denyAction:
                if let runId { appState.taskScheduler.resume(runId: runId, approved: false) }
            default:
                // Tap on the body — deep-link to the task.
                if let taskId {
                    appState.pendingTaskDeepLink = taskId
                    NSApplication.shared.activate(ignoringOtherApps: true)
                }
            }
            completionHandler()
        }
    }
}
