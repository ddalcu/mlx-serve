import Foundation
import Network

// MARK: - Guest net-report parsing (pure — unit tested)

/// Splits the guest's hvc2 byte stream into complete snapshots. The guest's
/// monitor loop frames each report with a trailing `=EOS=` line; bytes after
/// the last sentinel are buffered until the next feed. Bounded: a runaway
/// unframed stream is dropped past 1 MB rather than growing forever.
final class GuestNetSnapshotSplitter: @unchecked Sendable {
    private let lock = NSLock()
    private var pending = ""

    func feed(_ data: Data) -> [String] {
        lock.lock(); defer { lock.unlock() }
        pending += String(decoding: data, as: UTF8.self)
        var out: [String] = []
        while let r = pending.range(of: "=EOS=") {
            out.append(String(pending[..<r.lowerBound]))
            pending = String(pending[r.upperBound...])
        }
        if pending.count > 1 << 20 { pending = "" }
        return out
    }
}

/// Parses one snapshot: the `=IP=<addr>` line plus raw `/proc/net/tcp` and
/// `/proc/net/tcp6` contents. A port is forwardable when some socket LISTENs
/// (state 0A) on a non-loopback address — a guest server bound to the guest's
/// own 127.0.0.1/::1 is unreachable from the host via the NAT address, so
/// mirroring it would only produce dead listeners.
enum GuestNetParser {
    struct Snapshot: Equatable {
        var ip: String?
        var ports: Set<UInt16> = []
        /// From the guest's /proc/meminfo (kB) — feeds the VM row and the balloon reclaim.
        var memTotalKB: Int?
        var memFreeKB: Int?
        var memAvailableKB: Int?
    }

    // /proc/net/tcp encodes addresses as little-endian hex words.
    private static let v4Loopback = "0100007F" // 127.0.0.1
    private static let v6Loopback = "00000000000000000000000001000000" // ::1

    static func parse(_ text: String) -> Snapshot {
        var snap = Snapshot()
        // hvc2 is a tty: the guest's \n arrives as \r\n, and in Swift "\r\n" is
        // ONE grapheme cluster — split(separator: "\n") would not split at all
        // (the whole snapshot became a single "line" in the live smoke). Split
        // on any newline scalar and trim the \r remnants.
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = Substring(rawLine.trimmingCharacters(in: .whitespacesAndNewlines))
            if line.hasPrefix("=IP=") {
                let addr = String(line.dropFirst(4))
                if !addr.isEmpty { snap.ip = addr }
                continue
            }
            if line.hasPrefix("MemTotal:") {
                snap.memTotalKB = meminfoKB(line)
                continue
            }
            if line.hasPrefix("MemFree:") {
                snap.memFreeKB = meminfoKB(line)
                continue
            }
            if line.hasPrefix("MemAvailable:") {
                snap.memAvailableKB = meminfoKB(line)
                continue
            }
            if let port = listeningPort(line) { snap.ports.insert(port) }
        }
        return snap
    }

    /// "MemTotal:        1010536 kB" → 1010536.
    private static func meminfoKB(_ line: Substring) -> Int? {
        let fields = line.split(separator: " ", omittingEmptySubsequences: true)
        guard fields.count >= 2 else { return nil }
        return Int(fields[1])
    }

    /// One `/proc/net/tcp[6]` row → its port, iff LISTEN on a non-loopback bind.
    static func listeningPort(_ line: Substring) -> UInt16? {
        let fields = line.split(separator: " ", omittingEmptySubsequences: true)
        guard fields.count >= 4, fields[3] == "0A" else { return nil }
        let local = fields[1].split(separator: ":")
        guard local.count == 2,
              let port = UInt16(local[1], radix: 16), port != 0 else { return nil }
        let addr = String(local[0])
        if addr == v4Loopback || addr == v6Loopback { return nil }
        return port
    }
}

// MARK: - Host-side forwarder

/// Mirrors the sandbox guest's listening TCP ports onto the HOST's localhost:
/// when the agent starts a server on guest port 8080, `127.0.0.1:8080` on the
/// Mac transparently reaches it (same port number, live — listeners open and
/// close as the guest's `/proc/net/tcp` changes).
///
/// Bind scope is deliberately loopback only — BOTH 127.0.0.1 and ::1, since
/// `localhost` resolves to ::1 first in modern clients and an IPv4-only
/// listener leaves them refused — for the user's browser/tools on this Mac,
/// not for exposing the sandbox to the LAN.
/// A host port already in use (e.g. the mlx-serve server itself) fails to bind
/// and is skipped with a log line — never an error surfaced to the agent.
final class SandboxPortForwarder: @unchecked Sendable {
    private let queue = DispatchQueue(label: "mlxserve.sandbox.portfwd")
    private let lock = NSLock()
    /// Per port: one listener per loopback family (v4 + v6). The port maps
    /// only while BOTH bind — a partial bind would let `localhost` reach the
    /// guest on one family and a different host service on the other.
    private var listeners: [UInt16: [NWListener]] = [:]
    private var target: NWEndpoint.Host?

    /// Called (on the forwarder queue) whenever the set of mapped ports changes.
    var onMappingsChanged: ((Set<UInt16>) -> Void)?

    /// TEST SEAM: maps a host port to the target-side port (identity in
    /// production — guest port N appears at localhost:N). Hermetic tests can't
    /// bind the fake guest service and the forwarder to the same port on
    /// loopback (NWListener probes both address families), so they forward
    /// P → Q instead; the same-port identity is covered live by SandboxSmoke.
    var targetPortOverride: ((UInt16) -> UInt16)?

    var activePorts: Set<UInt16> {
        lock.lock(); defer { lock.unlock() }
        return Set(listeners.keys)
    }

    /// The guest address to forward to. Ports reported before the address is
    /// known are ignored (update is called again on the next snapshot).
    func setTarget(host: String) {
        lock.lock()
        let changed = target != NWEndpoint.Host(host)
        target = NWEndpoint.Host(host)
        lock.unlock()
        if changed { closeAll() } // stale listeners point at the old address
    }

    /// Reconcile the mapped ports with the guest's current listener set.
    func update(ports: Set<UInt16>) {
        lock.lock()
        guard let host = target else { lock.unlock(); return }
        let current = Set(listeners.keys)
        let toClose = current.subtracting(ports)
        let toOpen = ports.subtracting(current)
        var closed: [NWListener] = []
        for p in toClose {
            if let ls = listeners.removeValue(forKey: p) { closed.append(contentsOf: ls) }
        }
        lock.unlock()
        closed.forEach { $0.cancel() }
        for p in toOpen { open(port: p, host: host) }
        if !toClose.isEmpty || !toOpen.isEmpty { onMappingsChanged?(activePorts) }
    }

    func stop() {
        closeAll()
    }

    private func closeAll() {
        lock.lock()
        let all = listeners
        listeners = [:]
        lock.unlock()
        all.values.forEach { $0.forEach { $0.cancel() } }
        if !all.isEmpty { onMappingsChanged?([]) }
    }

    private func open(port: UInt16, host: NWEndpoint.Host) {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else { return }
        let targetRaw = targetPortOverride?(port) ?? port
        guard let targetPort = NWEndpoint.Port(rawValue: targetRaw) else { return }
        var opened: [NWListener] = []
        for bindAddr in [NWEndpoint.Host("127.0.0.1"), NWEndpoint.Host("::1")] {
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            params.requiredLocalEndpoint = NWEndpoint.hostPort(host: bindAddr, port: nwPort)
            guard let listener = try? NWListener(using: params) else {
                NSLog("[sandbox] port map: could not create listener for \(port) on \(bindAddr)")
                opened.forEach { $0.cancel() }
                return
            }
            listener.newConnectionHandler = { [queue] client in
                Self.relay(client: client, to: host, port: targetPort, on: queue)
            }
            listener.stateUpdateHandler = { [weak self, weak listener] state in
                if case .failed(let err) = state {
                    // Typically addressInUse (something on the host already owns
                    // the port, e.g. mlx-serve itself). Drop the WHOLE mapping —
                    // sibling family included — keep the other ports.
                    NSLog("[sandbox] port map \(port) unavailable on host: \(err)")
                    listener?.cancel()
                    guard let self, let listener else { return }
                    self.lock.lock()
                    let mine = self.listeners[port]?.contains(where: { $0 === listener }) ?? false
                    let siblings = mine ? (self.listeners.removeValue(forKey: port) ?? []) : []
                    self.lock.unlock()
                    siblings.forEach { $0.cancel() }
                }
            }
            opened.append(listener)
        }
        lock.lock()
        listeners[port] = opened
        lock.unlock()
        opened.forEach { $0.start(queue: queue) }
    }

    /// Bidirectional byte pump between an accepted host connection and a fresh
    /// connection into the guest. Either side closing/erroring tears down both.
    fileprivate static func relay(client: NWConnection, to host: NWEndpoint.Host, port: NWEndpoint.Port, on queue: DispatchQueue) {
        let upstream = NWConnection(host: host, port: port, using: .tcp)
        client.start(queue: queue)
        upstream.start(queue: queue)
        pump(from: client, to: upstream)
        pump(from: upstream, to: client)
    }

    private static func pump(from src: NWConnection, to dst: NWConnection) {
        src.receive(minimumIncompleteLength: 1, maximumLength: 128 << 10) { data, _, isComplete, error in
            if let data, !data.isEmpty {
                dst.send(content: data, completion: .contentProcessed { _ in })
            }
            if isComplete || error != nil {
                src.cancel()
                dst.cancel()
                return
            }
            pump(from: src, to: dst)
        }
    }
}

// MARK: - Guest → this Mac

/// The guest dials this Mac at the NAT gateway, where a server bound to this Mac only is not
/// listening. This listens there and forwards to loopback, answering that one guest.
/// The guest reports its own address, so only a VM bridge is ever listened on.
/// A BSD socket, because `NWListener` refuses a port the server already holds on another address.
final class SandboxHostRelay: @unchecked Sendable {
    struct Interface: Equatable {
        var name: String
        var address: String
        var netmask: String
    }

    struct Route: Equatable {
        var address: String
        var port: UInt16
        var guest: String
        var target: String
        var targetPort: UInt16
    }

    private let queue = DispatchQueue(label: "mlxserve.sandbox.hostrelay")
    private var route: Route?                    // guarded by `queue`
    /// A BSD socket: `NWListener` refuses a port that another process holds on any address,
    /// and the server holds this one on loopback.
    private var listener: DispatchSourceRead?    // guarded by `queue`

    deinit { listener?.cancel() }

    /// This Mac's address on the guest's subnet. vmnet's bridges are `bridge100` and up
    /// (`bridge0` is the Thunderbolt Bridge).
    static func gateway(forGuest guest: String, among interfaces: [Interface]) -> String? {
        func bytes(_ ip: String) -> [UInt8]? { IPv4Address(ip).map { [UInt8]($0.rawValue) } }
        guard let g = bytes(guest) else { return nil }
        return interfaces.first { i in
            guard i.name.hasPrefix("bridge1"), let a = bytes(i.address), let m = bytes(i.netmask),
                  m != [0, 0, 0, 0] else { return false }
            return zip(zip(a, g), m).allSatisfy { $0.0 & $1 == $0.1 & $1 }
        }?.address
    }

    static func route(guest: String, serverPort: UInt16,
                      interfaces: [Interface] = hostInterfaces()) -> Route? {
        gateway(forGuest: guest, among: interfaces).map {
            Route(address: $0, port: serverPort, guest: guest, target: "127.0.0.1", targetPort: serverPort)
        }
    }

    static func hostInterfaces() -> [Interface] {
        var head: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&head) == 0, let first = head else { return [] }
        defer { freeifaddrs(head) }
        // A netmask's sockaddr may be cut short of its zero bytes.
        func dotted(_ sa: UnsafeMutablePointer<sockaddr>) -> String {
            (4..<8).map { $0 < Int(sa.pointee.sa_len) ? String(UnsafeRawPointer(sa).load(fromByteOffset: $0, as: UInt8.self)) : "0" }
                .joined(separator: ".")
        }
        return sequence(first: first, next: { $0.pointee.ifa_next }).compactMap { p in
            guard let addr = p.pointee.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET),
                  let mask = p.pointee.ifa_netmask else { return nil }
            return Interface(name: String(cString: p.pointee.ifa_name), address: dotted(addr), netmask: dotted(mask))
        }
    }

    /// Opens, moves or closes the listener to match `next`; a failed one is retried on the next call.
    func update(_ next: Route?) {
        queue.sync {
            guard next != route else { return }
            listener?.cancel()
            listener = nil
            route = nil
            guard let next else { return }
            guard let fd = Self.socket(to: next.address, next.port, listening: true) else {
                NSLog("[sandbox] the guest cannot reach the server at \(next.address):\(next.port): \(String(cString: strerror(errno)))")
                return
            }
            let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
            source.setEventHandler { Self.accept(on: fd, next) }
            source.setCancelHandler { close(fd) }
            source.resume()
            listener = source
            route = next
        }
    }

    /// A TCP socket listening on `address:port`, or connected to it.
    private static func socket(to address: String, _ port: UInt16, listening: Bool) -> Int32? {
        var hints = addrinfo()
        hints.ai_socktype = SOCK_STREAM
        hints.ai_flags = AI_NUMERICHOST
        var found: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(address, String(port), &hints, &found) == 0, let info = found else { return nil }
        defer { freeaddrinfo(found) }
        let fd = Darwin.socket(info.pointee.ai_family, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        let ok: Bool
        if listening {
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, socklen_t(MemoryLayout<Int32>.size))
            ok = bind(fd, info.pointee.ai_addr, info.pointee.ai_addrlen) == 0 && listen(fd, 16) == 0
                && fcntl(fd, F_SETFL, O_NONBLOCK) == 0
        } else {
            ok = connect(fd, info.pointee.ai_addr, info.pointee.ai_addrlen) == 0
        }
        if ok { return fd }
        let why = errno
        close(fd)
        errno = why
        return nil
    }

    private static func accept(on listener: Int32, _ route: Route) {
        var peer = sockaddr_in()
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let client = withUnsafeMutablePointer(to: &peer) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.accept(listener, $0, &length) }
        }
        guard client >= 0 else { return }
        // Anyone who can route to the gateway address is not the guest.
        guard IPv4Address(Data(bytes: &peer.sin_addr, count: 4))?.rawValue == IPv4Address(route.guest)?.rawValue,
              let server = socket(to: route.target, route.targetPort, listening: false) else {
            close(client)
            return
        }
        _ = fcntl(client, F_SETFL, 0) // accepted sockets inherit the listener's O_NONBLOCK
        var on: Int32 = 1
        setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        pump(client, server)
    }

    /// Copies both ways until either side closes, then drops both.
    private static func pump(_ a: Int32, _ b: Int32) {
        let both = DispatchGroup()
        for (source, sink) in [(a, b), (b, a)] {
            both.enter()
            Thread.detachNewThread {
                var buffer = [UInt8](repeating: 0, count: 64 << 10)
                copy: while true {
                    let count = read(source, &buffer, buffer.count)
                    guard count > 0 else { break }
                    var sent = 0
                    while sent < count {
                        let n = buffer.withUnsafeBytes { write(sink, $0.baseAddress! + sent, count - sent) }
                        guard n > 0 else { break copy }
                        sent += n
                    }
                }
                shutdown(a, SHUT_RDWR)
                shutdown(b, SHUT_RDWR)
                both.leave()
            }
        }
        both.notify(queue: .global()) {
            close(a)
            close(b)
        }
    }

    func stop() { update(nil) }
}
