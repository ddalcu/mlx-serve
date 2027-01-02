import AppKit
import SwiftUI

/// What an icon-only control says when the pointer rests on it.
struct HoverCard: Equatable {
    struct OnOff: Equatable {
        var isOn: Bool
        /// The control's own colour while it is on.
        var color: Color
        var text: String { L10n.text(isOn ? "ON" : "OFF") }
    }

    var title: String
    /// Left empty when the title already says it all.
    var body = ""
    /// A runtime fact (the workspace path). Truncates rather than wrapping.
    var detail: String? = nil
    var state: OnOff? = nil
    /// Only a shortcut the app really registers, spelled as the menus do ("⌘N").
    var shortcut: String? = nil
    /// Only when a click deletes or stops something: what is lost.
    var warning: String? = nil

    /// Long enough that crossing a row of icons doesn't flash a card for each.
    static let hoverDelay: TimeInterval = 0.45

    /// What VoiceOver reads after the title.
    var hint: String { [body, detail, warning].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " ") }

    /// The usable area of the screen under the control's middle: a window spread
    /// over two displays counts as being on only one of them.
    static func visibleArea(under control: CGRect, screens: [(frame: CGRect, visible: CGRect)]) -> CGRect? {
        screens.first { $0.frame.contains(CGPoint(x: control.midX, y: control.midY)) }?.visible
    }

    /// The card's bottom-left corner, in screen coordinates (y points up): above
    /// the control and lined up with its left edge, below it when the top of the
    /// screen is too close, and always inside `screen`.
    static func origin(card: CGSize, control: CGRect, screen: CGRect, gap: CGFloat = 8) -> CGPoint {
        let above = control.maxY + gap
        let y = above + card.height <= screen.maxY ? above : control.minY - gap - card.height
        return CGPoint(x: max(screen.minX, min(control.minX, screen.maxX - card.width)),
                       y: max(screen.minY, y))
    }
}

extension HoverCard {
    static var deleteChat: HoverCard {
        HoverCard(title: L10n.text("Delete chat"), warning: L10n.text("Removes the chat and its messages."))
    }

    static var deleteTask: HoverCard {
        HoverCard(title: L10n.text("Delete task"),
                  warning: L10n.text("Removes the task, its past runs and its files."))
    }

    static var pauseSession: HoverCard {
        HoverCard(title: L10n.text("Pause session"),
                  body: L10n.text("Stops it for now. Open it in the sidebar to resume."),
                  warning: L10n.text("Stops whatever is running in it."))
    }

    static func endSession(asksFirst: Bool) -> HoverCard {
        HoverCard(title: L10n.text("End session"),
                  warning: asksFirst ? nil : L10n.text("Stops whatever is running in it."))
    }

    static func stopProcess(_ handle: String) -> HoverCard {
        HoverCard(title: L10n.format("Stop background process %@", handle),
                  warning: L10n.text("Ends the process right away."))
    }

    static var cancelSong: HoverCard {
        HoverCard(title: L10n.text("Cancel generation"), warning: L10n.text("The unfinished track is lost."))
    }

    static func removeAttachment(_ clip: ChatAudio) -> HoverCard {
        HoverCard(title: L10n.text("Remove"),
                  warning: clip.name == ChatAudio.recordingName ? L10n.text("The recording is deleted.") : nil)
    }

    static func clearReference(_ clip: URL) -> HoverCard {
        HoverCard(title: L10n.text("Clear reference"),
                  warning: AudioReference.isRecording(clip) ? L10n.text("The recording is deleted.") : nil)
    }

    static func removeVoiceClip(label: String) -> HoverCard {
        HoverCard(title: L10n.text("Remove the clip"),
                  body: L10n.text("Voice mode falls back to the system voice."),
                  warning: label == AudioReference.recordedLabel ? L10n.text("You'll need to record it again.") : nil)
    }

    static var closePausedSession: HoverCard {
        HoverCard(title: L10n.text("Close"), warning: L10n.text("You can't resume this session afterwards."))
    }

    /// The pager keeps the old reply's text, but not the tool calls that led to it.
    static func regenerateWarning(_ messages: [ChatMessage]) -> String? {
        let turn = messages.reversed().prefix { $0.role != .user }
        return turn.contains { !($0.toolCalls ?? []).isEmpty }
            ? L10n.text("Removes this turn's tool calls and results.") : nil
    }

    static var stopSandbox: HoverCard {
        HoverCard(title: L10n.text("Stop the Agent Sandbox"),
                  body: L10n.text("The next sandboxed command starts it again."),
                  warning: L10n.text("Stops everything running in it, including terminal sessions."))
    }

    static func removeProvider(_ entry: ProviderEntry) -> HoverCard {
        let blank = entry.url.isEmpty && entry.apiKey.isEmpty && entry.apiKeyEnv.isEmpty
        return HoverCard(title: L10n.text("Remove this provider"),
                         warning: blank ? nil : L10n.text("This can't be undone."))
    }
}

/// When the card is up. Every event bumps `token`, so a reveal still waiting out
/// its delay is cancelled by a click, an opened menu or the pointer leaving.
struct HoverCardState: Equatable {
    private(set) var shown = false
    private(set) var token = 0

    mutating func hoverBegan() -> Int {
        token &+= 1
        return token
    }

    mutating func dismiss() {
        token &+= 1
        shown = false
    }

    @discardableResult
    mutating func reveal(token t: Int) -> Bool {
        guard t == token else { return false }
        shown = true
        return true
    }
}

extension View {
    /// Show `card` when the pointer rests on this control, in place of `.help`.
    /// It also names the control for VoiceOver.
    func hoverCard(_ card: HoverCard) -> some View {
        modifier(HoverCardModifier(card: card))
    }

    func hoverCard(_ title: String, _ explainer: String = "", shortcut: String? = nil,
                   warning: String? = nil) -> some View {
        hoverCard(HoverCard(title: L10n.text(title), body: L10n.text(explainer), shortcut: shortcut,
                            warning: warning.map { key in L10n.text(key) }))
    }

    /// For the buttons every app has (Close, Copy, Play, Pause, Stop): the plain
    /// system label, and the same name for VoiceOver.
    func plainLabel(_ title: String) -> some View {
        help(L10n.text(title)).accessibilityLabel(L10n.text(title))
    }
}

private struct HoverCardModifier: ViewModifier {
    let card: HoverCard
    @State private var hovering = false
    @Environment(\.isEnabled) private var isEnabled

    func body(content: Content) -> some View {
        content
            .environment(\.isEnabled, isEnabled)
            // The anchor exists only under the pointer, so an idle control costs
            // nothing and one that disappears takes its card with it.
            .background { if hovering { HoverCardAnchor(card: card).allowsHitTesting(false) } }
            .onHover { hovering = $0 }
            .accessibilityLabel(card.title)
            .accessibilityValue(card.state?.text ?? "", isEnabled: card.state != nil)
            .accessibilityHint(card.hint, isEnabled: !card.hint.isEmpty)
            // `.onHover` is silent on a disabled view. Only the control stays disabled.
            .environment(\.isEnabled, true)
    }
}

private struct HoverCardAnchor: NSViewRepresentable {
    let card: HoverCard

    func makeNSView(context: Context) -> HoverCardAnchorView { HoverCardAnchorView(card: card) }
    func updateNSView(_ view: HoverCardAnchorView, context: Context) { view.card = card }
    static func dismantleNSView(_ view: HoverCardAnchorView, coordinator: ()) { view.end() }
}

/// Sits behind the hovered control: knows where it is on screen and when its card
/// has to go.
final class HoverCardAnchorView: NSView {
    var card: HoverCard {
        didSet { if state.shown, card != oldValue { present() } }
    }
    private(set) var state = HoverCardState()
    private var eventMonitor: Any?

    init(card: HoverCard) {
        self.card = card
        super.init(frame: .zero)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        end()
        guard let window else { return }

        let center = NotificationCenter.default
        // Opening a menu sends no hover exit.
        center.addObserver(self, selector: #selector(dismiss), name: NSMenu.didBeginTrackingNotification, object: nil)
        center.addObserver(self, selector: #selector(dismiss), name: NSWindow.didResignKeyNotification, object: window)
        center.addObserver(self, selector: #selector(dismiss), name: NSApplication.didResignActiveNotification, object: nil)
        eventMonitor = NSEvent.addLocalMonitorForEvents(
            matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel, .keyDown]
        ) { [weak self] event in
            self?.dismiss()
            return event
        }

        let token = state.hoverBegan()
        DispatchQueue.main.asyncAfter(deadline: .now() + HoverCard.hoverDelay) { [weak self] in
            guard let self, self.state.reveal(token: token) else { return }
            self.present()
        }
    }

    func end() {
        dismiss()
        NotificationCenter.default.removeObserver(self)
        if let eventMonitor { NSEvent.removeMonitor(eventMonitor) }
        eventMonitor = nil
    }

    @objc private func dismiss() {
        if state.shown { HoverCardPanel.shared.hide() }
        state.dismiss()
    }

    private func present() {
        guard let window else { return }
        HoverCardPanel.shared.show(card, over: window.convertToScreen(convert(bounds, to: nil)), of: window)
    }
}

/// The one window every card is drawn in. A window of its own is what keeps the
/// card whole at the edge of a list, sheet, popover or the tray panel.
final class HoverCardPanel: NSPanel {
    static let shared = HoverCardPanel()

    private init() {
        super.init(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
        backgroundColor = .clear
        isOpaque = false
        hasShadow = true
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        ignoresMouseEvents = true
        animationBehavior = .none
        collectionBehavior = [.fullScreenAuxiliary, .transient, .ignoresCycle]
        // The control already speaks the same words.
        setAccessibilityElement(false)
        setAccessibilityHidden(true)
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    func show(_ card: HoverCard, over control: CGRect, of owner: NSWindow) {
        let screens = NSScreen.screens.map { (frame: $0.frame, visible: $0.visibleFrame) }
        guard let screen = HoverCard.visibleArea(under: control, screens: screens)
            ?? (owner.screen ?? NSScreen.main)?.visibleFrame else { return }
        let hosting = NSHostingView(rootView: HoverCardView(card: card))
        let size = hosting.fittingSize
        let glass = NSGlassEffectView()
        glass.cornerRadius = 10
        glass.contentView = hosting
        contentView = glass
        appearance = owner.effectiveAppearance
        setFrame(CGRect(origin: HoverCard.origin(card: size, control: control, screen: screen), size: size),
                 display: true)

        guard parent !== owner else { return }
        hide()
        let fades = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        alphaValue = fades ? 0 : 1
        level = owner.level
        // A child window stays above its owner and follows it.
        owner.addChildWindow(self, ordered: .above)
        guard fades else { return }
        NSAnimationContext.runAnimationGroup {
            $0.duration = 0.12
            animator().alphaValue = 1
        }
    }

    func hide() {
        parent?.removeChildWindow(self)
        orderOut(nil)
    }
}

struct HoverCardView: View {
    static let width: CGFloat = 250

    let card: HoverCard

    /// A lone title hugs its text; anything under it gets the full width.
    private var isWide: Bool { !card.hint.isEmpty || card.state != nil }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 7) {
                Text(card.title)
                    .font(.app(.caption).weight(.semibold))
                if isWide { Spacer(minLength: 0) }
                if let state = card.state {
                    Text(state.text)
                        .font(.app(.caption).weight(.semibold))
                        .foregroundStyle(state.isOn ? state.color : .secondary)
                }
                if let shortcut = card.shortcut {
                    Text(verbatim: shortcut)
                        .font(.app(.caption2).weight(.medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(.quaternary, in: .rect(cornerRadius: 4))
                }
            }
            if !card.body.isEmpty {
                Text(card.body)
                    .font(.app(.caption))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let detail = card.detail {
                Text(detail)
                    .font(.app(.caption2).monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            if let warning = card.warning {
                Label(warning, systemImage: "exclamationmark.triangle")
                    .labelIconToTitleSpacing(5)
                    .font(.app(.caption))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .multilineTextAlignment(.leading)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(width: isWide ? Self.width : nil, alignment: .leading)
    }
}
