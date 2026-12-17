import Foundation

/// Hands guest RAM the sandbox no longer uses back to the Mac. VZ keeps every page the guest ever touched and offers
/// no free-page reporting, so a guest that peaked once holds its whole RAM forever. A balloon pulse takes it back:
/// inflate over what the guest can spare (its page cache included, which duplicates the Mac's own file cache), then
/// release, which returns the pages to the guest unbacked until it touches them again.
struct GuestMemoryReclaim {
    let memoryBytes: UInt64
    /// What the guest keeps for itself through a pulse.
    var keepBytes: UInt64 = 512 << 20
    /// Smaller than this is not worth a pulse.
    var minStepBytes: UInt64 = 256 << 20
    var cooldown: TimeInterval = 60
    /// Release even if the guest never reports the balloon full.
    var holdTimeout: TimeInterval = 10

    private var inflatedAt: Date?
    private var balloonBytes: UInt64 = 0
    private var lastPulse: Date?
    /// Pages in use (total − free) right after the last pulse, or at the first report.
    private var baselineInUse: UInt64?
    private var peakInUse: UInt64 = 0

    init(memoryBytes: UInt64) { self.memoryBytes = memoryBytes }

    /// A new balloon target for this report, or nil to leave the balloon as it is.
    mutating func next(totalKB: Int, freeKB: Int, availableKB: Int, now: Date) -> UInt64? {
        let total = UInt64(max(totalKB, 0)) << 10
        let inUse = total - min(UInt64(max(freeKB, 0)) << 10, total)
        let available = UInt64(max(availableKB, 0)) << 10

        if let started = inflatedAt {
            // DEFLATE_ON_OOM keeps balloon pages counted in MemTotal, so "full" reads as nothing left to spare.
            let full = available <= keepBytes + minStepBytes
            guard full || now.timeIntervalSince(started) >= holdTimeout else { return nil }
            inflatedAt = nil
            lastPulse = now
            // A balloon let go on the timeout holds an unknown share of `inUse`: subtracting the whole target would
            // read a near-empty guest and pulse it again every minute, so count all of it as the guest's own.
            baselineInUse = inUse - (full ? min(balloonBytes, inUse) : 0)
            peakInUse = baselineInUse ?? 0
            return memoryBytes
        }

        guard let baseline = baselineInUse else {
            baselineInUse = inUse
            peakInUse = inUse
            return nil
        }
        peakInUse = max(peakInUse, inUse)
        if let last = lastPulse, now.timeIntervalSince(last) < cooldown { return nil }
        // Pages the guest has not touched since the last pulse are not held by the Mac.
        guard peakInUse >= baseline + minStepBytes, available >= keepBytes + minStepBytes else { return nil }
        let take = (available - keepBytes) & ~UInt64((1 << 20) - 1)
        inflatedAt = now
        balloonBytes = take
        return memoryBytes - take
    }
}

/// The guest's RAM as the sidebar's VM row draws it: used (total − available) in tenths of a GiB, so a guest whose
/// usage jitters publishes only when the label moves.
struct GuestMemory: Equatable {
    let usedTenths: Int
    let totalGiB: Double

    init(totalKB: Int, availableKB: Int) {
        let gib = 1024.0 * 1024.0
        usedTenths = Int((Double(max(0, totalKB - availableKB)) / gib * 10).rounded())
        totalGiB = Double(totalKB) / gib
    }

    var percent: Double { totalGiB > 0 ? Double(usedTenths) / 10 / totalGiB * 100 : 0 }
    var label: String { String(format: "%.1f/%.0fG", Double(usedTenths) / 10, totalGiB) }
}
