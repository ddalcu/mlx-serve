import Foundation

/// Whether to relaunch a server that exited on its own (`ServerOptions.restartOnCrash`), and after how long.
/// Only a server that was serving is retried: a failed load or a memory failure fails again at once, so those
/// keep the crash alert.
struct CrashRestartPolicy: Equatable {
    static let delays: [TimeInterval] = [1, 2, 4, 8, 16]
    /// A run that stayed up this long was healthy, so its crash starts a new streak.
    static let healthyUptime: TimeInterval = 120

    enum Decision: Equatable {
        case restart(after: TimeInterval, attempt: Int)
        case giveUp
    }

    /// Relaunches made since the last healthy run, give-up or manual start.
    private(set) var streak = 0

    mutating func onExit(enabled: Bool, wasRunning: Bool, log: String, uptime: TimeInterval) -> Decision {
        if uptime >= Self.healthyUptime { streak = 0 }
        guard enabled, wasRunning, !ServerManager.isMemoryFailure(log), streak < Self.delays.count else {
            streak = 0
            return .giveUp
        }
        streak += 1
        return .restart(after: Self.delays[streak - 1], attempt: streak)
    }

    mutating func reset() { streak = 0 }
}
