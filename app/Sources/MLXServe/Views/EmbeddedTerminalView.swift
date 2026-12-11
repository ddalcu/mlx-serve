import SwiftUI

/// A real terminal embedded in SwiftUI, hosting one PTY-backed process that a `Handle` owns.
///
/// THE TERMINAL SEAM: everything else deals in argv + an exit callback. The terminal itself is
/// `TerminalScreen` (parser + grid), `TerminalPTY` (the process) and `CPUTerminalView` (CPU drawing).
///
/// LIFETIME: the process belongs to the `Handle`, not to the view. The view only re-parents the
/// handle's terminal into whatever window is showing it, and dismantling it un-parents — it NEVER
/// terminates (a dismantle used to SIGTERM the ssh, so closing the window killed every live session).
struct EmbeddedTerminalView: NSViewRepresentable {
    let handle: Handle

    func makeNSView(context: Context) -> TerminalHost {
        TerminalHost(handle: handle)
    }

    func updateNSView(_ view: TerminalHost, context: Context) {
        // SwiftUI reuses this view across sibling terminal rows (the detail
        // column shows `.terminal(a)` then `.terminal(b)` — same view type,
        // same position), so makeNSView runs once and the host would keep
        // showing the FIRST session's terminal. Point it at the current handle.
        view.handle = handle
    }

    static func dismantleNSView(_ view: TerminalHost, coordinator: ()) {
        // Only OUR child: SwiftUI dismantles lazily, and by then another host
        // (a "Move Tab to New Window" pop-out) may already have adopted the
        // terminal — removing it here left that window showing bare ground.
        view.release()
    }

    /// The exit code in a raw `waitpid` status (exit 1 arrives as 256; a signal as 128 + it).
    static func exitCode(waitStatus: Int32?) -> Int32? {
        guard let s = waitStatus else { return nil }
        let signal = s & 0x7f
        return signal == 0 ? (s >> 8) & 0xff : 128 + signal
    }

    /// Owns the terminal view and the process it spawned, for as long as the
    /// session lives — independent of any window.
    final class Handle {
        let terminalView: CPUTerminalView
        let screen = TerminalScreen(cols: 80, rows: 24)
        private let pty: TerminalPTY?
        private var syncHeld = 0  // output chunks mode 2026 has held drawing for

        /// - Parameters:
        ///   - executable: absolute path (sandbox sessions spawn `/usr/bin/ssh`).
        ///   - onExit: called on the main thread when the child exits. nil exit
        ///     code = the PTY/IO layer died.
        init(executable: String, args: [String], onExit: @escaping (Int32?) -> Void) {
            terminalView = CPUTerminalView(screen: screen)
            pty = TerminalPTY(executable: executable, args: args, cols: screen.cols, rows: screen.rows)
            guard let pty else {
                DispatchQueue.main.async { onExit(nil) }
                return
            }
            let (screen, view) = (screen, terminalView)
            screen.reply = { [weak pty] in pty?.send($0) }
            screen.onClipboard = { text in
                // Read per write, so the setting applies to live sessions. Default off:
                // anything printed in the pane — a sandbox guest's output included —
                // would otherwise silently replace the host clipboard.
                guard Self.clipboardAllowed() else { return }
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            }
            view.send = { [weak pty] in pty?.send($0) }
            view.onResize = { [weak pty] c, r in pty?.resize(c, r) }
            pty.onOutput = { bytes in screen.feed(bytes) }
            pty.onBurst = { [weak self] in
                guard let self else { return }
                // 2026 holds the draw until the program's frame is whole; one that never clears it must not freeze us
                if screen.sync { syncHeld += 1; if syncHeld <= 8 { return } }
                syncHeld = 0
                view.dirty()
            }
            pty.onExit = { status in onExit(EmbeddedTerminalView.exitCode(waitStatus: status)) }
        }

        /// Whether a program's OSC 52 may set the host clipboard (Settings ▸
        /// Interface ▸ Terminal Clipboard). Unset reads off.
        static func clipboardAllowed(_ defaults: UserDefaults = .standard) -> Bool {
            defaults.bool(forKey: InterfacePrefKey.terminalClipboard)
        }

        /// SIGTERM to the spawned process, which drops the PTY and fires onExit.
        func terminate() { pty?.terminate() }

        var scrollbackLines: Int { TerminalScreen.scrollback }

        /// Paint a theme (the 16 ANSI slots + text) on `background`; the view redraws.
        func apply(theme: TerminalTheme, background: TerminalTheme.RGB) {
            terminalView.ansi = theme.ansi.map(Self.rgb)
            terminalView.fg = Self.rgb(theme.foreground)
            terminalView.bg = Self.rgb(background)
            terminalView.superview?.needsLayout = true
        }

        private static func rgb(_ c: TerminalTheme.RGB) -> UInt32 { UInt32(c.r) << 16 | UInt32(c.g) << 8 | UInt32(c.b) }
    }

    /// Hosts the terminal, painted in its background color.
    ///
    /// ONE terminal view, several possible hosts (the chat window's detail
    /// column, a pop-out window, a stale host SwiftUI has not dismantled
    /// yet): a host adopts the terminal only while it is IN A WINDOW. A
    /// detached host updating itself used to steal the view back from
    /// the pop-out, which then showed bare ground and never repainted.
    final class TerminalHost: NSView {
        var handle: Handle {
            didSet { adoptIfVisible() }
        }
        private var terminal: CPUTerminalView { handle.terminalView }

        init(handle: Handle) {
            self.handle = handle
            super.init(frame: .zero)
            wantsLayer = true
        }

        required init?(coder: NSCoder) { nil }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            adoptIfVisible()
        }

        private func adoptIfVisible() {
            guard window != nil else { return }
            // Drop whatever we were showing (a previous handle's terminal).
            for sub in subviews where sub !== terminal { sub.removeFromSuperview() }
            if terminal.superview !== self {
                terminal.removeFromSuperview()
                addSubview(terminal)
            }
            needsLayout = true
            terminal.needsDisplay = true
            DispatchQueue.main.async { [weak self] in
                guard let self, self.terminal.superview === self else { return }
                self.window?.makeFirstResponder(self.terminal)
            }
        }

        func release() {
            if terminal.superview === self { terminal.removeFromSuperview() }
        }

        override func layout() {
            super.layout()
            terminal.frame = bounds
            layer?.backgroundColor = terminal.backgroundNSColor.cgColor
        }
    }
}
