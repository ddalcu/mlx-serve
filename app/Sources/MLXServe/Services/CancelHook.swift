import Foundation

/// Stops what a blocking tool call started when its task is cancelled, including a
/// cancel that lands before there is anything to stop: `cancel` from
/// `withTaskCancellationHandler`, `arm` once the work exists.
final class CancelHook: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var stop: (@Sendable () -> Void)?

    var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }

    func arm(_ stop: @escaping @Sendable () -> Void) {
        lock.lock()
        let late = cancelled
        if !late { self.stop = stop }
        lock.unlock()
        if late { stop() }
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let stop = self.stop
        self.stop = nil
        lock.unlock()
        stop?()
    }
}
