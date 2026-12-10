import Foundation

/// A child process on a pseudo-terminal (from iTherm, MIT, same author): output arrives on the main queue in chunks,
/// input is queued while the program is not reading, and the exit is reported once with the raw `waitpid` status.
final class TerminalPTY {
    private let fd: Int32
    let pid: pid_t
    private var src: DispatchSourceRead?, exitSrc: DispatchSourceProcess?
    private var out: [UInt8] = [], outSrc: DispatchSourceWrite?
    private var buf = [UInt8](repeating: 0, count: 1 << 16)

    var onOutput: (UnsafeBufferPointer<UInt8>) -> Void = { _ in }
    /// Everything waiting has been read: one burst of output (a program's frame arrives in ~1 KB reads).
    var onBurst: () -> Void = {}
    var onExit: (Int32?) -> Void = { _ in }

    /// Spawns `executable` with `args` on a `cols`x`rows` pty; nil when the pty cannot be made.
    init?(executable: String, args: [String], cols: Int, rows: Int) {
        // Everything the child needs is prepared before fork: it only execs.
        var env = ProcessInfo.processInfo.environment
        for k in ["TERM_PROGRAM", "TERM_PROGRAM_VERSION", "TERM_SESSION_ID"] { env.removeValue(forKey: k) }
        env["TERM"] = "xterm-256color"
        env["COLORTERM"] = "truecolor"
        if !(env["LANG"] ?? "").lowercased().contains("utf-8") { env["LANG"] = "en_US.UTF-8" }
        let path = strdup(executable)
        let argv: [UnsafeMutablePointer<CChar>?] = ([executable] + args).map { strdup($0) } + [nil]
        let envp: [UnsafeMutablePointer<CChar>?] = env.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer { free(path); argv.forEach { free($0) }; envp.forEach { free($0) } }
        var ws = winsize(ws_row: UInt16(rows), ws_col: UInt16(cols), ws_xpixel: 0, ws_ypixel: 0)
        var master: Int32 = -1
        let p = forkpty(&master, nil, nil, &ws)
        if p == 0 {
            argv.withUnsafeBufferPointer { a in envp.withUnsafeBufferPointer { e in _ = execve(path, a.baseAddress, e.baseAddress) } }
            _exit(127)
        }
        guard p > 0 else { return nil }
        fd = master; pid = p
        _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)
        let src = DispatchSource.makeReadSource(fileDescriptor: fd, queue: .main)
        src.setEventHandler { [weak self] in self?.read() }
        src.resume()
        self.src = src
        let exitSrc = DispatchSource.makeProcessSource(identifier: p, eventMask: .exit, queue: .main)
        exitSrc.setEventHandler { [weak self] in
            var status: Int32 = 0
            let r = waitpid(p, &status, 0)
            self?.exitSrc?.cancel()
            self?.finish(r == p ? status : nil)
        }
        exitSrc.resume()
        self.exitSrc = exitSrc
    }

    deinit { src?.cancel(); outSrc?.cancel(); exitSrc?.cancel(); closeFd() }

    /// SIGTERM to the child; its exit is reported through `onExit`.
    func terminate() { if !exited { kill(pid, SIGTERM) } }

    func send(_ b: [UInt8]) {
        guard !closed else { return }
        out += b; flush()
    }

    func resize(_ cols: Int, _ rows: Int) {
        guard !closed else { return }
        var ws = winsize(ws_row: UInt16(rows), ws_col: UInt16(cols), ws_xpixel: 0, ws_ypixel: 0)
        _ = ioctl(fd, 0x8008_7467 /* TIOCSWINSZ */, &ws)
    }

    private var exited = false, closed = false
    private func finish(_ status: Int32?) {
        guard !exited else { return }
        exited = true
        drain()  // what it printed last, before the exit
        src?.cancel(); src = nil; outSrc?.cancel(); outSrc = nil
        closeFd()
        onExit(status)
    }

    /// The fd closes once, with the session: a reused descriptor number must never get our writes.
    private func closeFd() {
        guard !closed else { return }
        closed = true
        Darwin.close(fd)
    }

    private func drain() {
        var any = false
        while readOnce() > 0 { any = true }
        if any { onBurst() }
    }

    /// What is waiting, up to 1 MB a turn so a flood cannot starve the main thread.
    private func read() {
        var total = 0, n = 0
        repeat { n = readOnce(); total += max(n, 0) } while n > 0 && total < 1 << 20
        if total > 0 { onBurst() }
        if n == 0, !exited { src?.cancel(); src = nil }  // EOF: the child closed the pty; its exit follows
    }

    /// Bytes read (0 at EOF or error, -1 when nothing is waiting).
    @discardableResult
    private func readOnce() -> Int {
        guard src != nil else { return 0 }
        let n = buf.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress, $0.count) }
        if n < 0 { return errno == EAGAIN || errno == EINTR ? -1 : 0 }
        if n > 0 { buf.withUnsafeBufferPointer { onOutput(UnsafeBufferPointer(rebasing: $0[0..<n])) } }
        return n
    }

    /// Writes what the pty takes now and queues the rest until it drains: blocking here deadlocks with a program
    /// that is itself blocked writing to us.
    private func flush() {
        while !out.isEmpty {
            let n = out.withUnsafeBytes { write(fd, $0.baseAddress, $0.count) }
            if n > 0 { out.removeFirst(n) } else if n < 0 && errno == EINTR { continue } else if n < 0 && errno == EAGAIN { break } else { out = [] }
        }
        if out.isEmpty { outSrc?.cancel(); outSrc = nil } else if outSrc == nil {
            let s = DispatchSource.makeWriteSource(fileDescriptor: fd, queue: .main)
            s.setEventHandler { [weak self] in self?.flush() }
            s.resume()
            outSrc = s
        }
    }
}
