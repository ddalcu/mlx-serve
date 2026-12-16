import Foundation

/// A pack's routed experts as its `/v1/models` row reports them (`stream_experts`): with `rows` per layer in RAM the
/// server bills `scratchBytes + rows * rowBytes` in place of the `experts * rowBytes` they take on disk.
struct ExpertBank: Equatable {
    let experts: Int
    let rowBytes: UInt64
    let scratchBytes: UInt64

    /// nil on a row without the field: an older server, or a pack whose experts cannot stream.
    static func parse(_ value: Any?) -> ExpertBank? {
        guard let o = value as? [String: Any],
              let experts = (o["experts"] as? NSNumber)?.intValue, experts > 0,
              let row = (o["row_bytes"] as? NSNumber)?.uint64Value, row > 0,
              let scratch = (o["scratch_bytes"] as? NSNumber)?.uint64Value else { return nil }
        return ExpertBank(experts: experts, rowBytes: row, scratchBytes: scratch)
    }
}

/// One pack's weights under expert streaming on this Mac: what sits in RAM, what stays on SSD, and the setting to
/// recommend. `rows` nil is Off, the whole pack in RAM.
struct ExpertStreamPlan {
    let bank: ExpertBank
    /// The pack's weights on disk (the row's `bytes_on_disk`).
    let packBytes: UInt64
    let memory: SystemMemoryInfo

    enum Advice: Equatable {
        /// The whole pack fits: load it whole.
        case off
        case rows(Int)
        /// Not even the model without its experts fits.
        case tooLarge

        var setting: StreamExperts? {
            if case .rows(let n) = self { return .rows(n) }
            return nil
        }
    }

    var expertBytes: UInt64 { UInt64(bank.experts) * bank.rowBytes }
    /// Everything but the routed experts, always in RAM.
    var trunkBytes: UInt64 { packBytes - min(packBytes, expertBytes) }

    /// The experts' share of RAM: the slot rows and their scratch, or every expert when Off.
    func expertRamBytes(rows: Int?) -> UInt64 {
        rows.map { bank.scratchBytes + UInt64($0) * bank.rowBytes } ?? expertBytes
    }

    func residentBytes(rows: Int?) -> UInt64 { trunkBytes + expertRamBytes(rows: rows) }

    /// The experts left on SSD, read when a token routes to them.
    func ssdBytes(rows: Int?) -> UInt64 { rows.map { UInt64(bank.experts - $0) * bank.rowBytes } ?? 0 }

    func fit(rows: Int?) -> MemoryFit {
        memory.fit(neededGB: Double(residentBytes(rows: rows)) / SystemMemoryInfo.bytesPerGiB)
    }

    /// The most experts per layer whose weights stay within the comfortable share of the GPU limit, the rest of it
    /// left for context and working memory (`SystemMemoryInfo.fit`'s band).
    var advice: Advice {
        let budget = memory.comfortableBytes
        if packBytes <= budget { return .off }
        let fixed = residentBytes(rows: 0)
        guard budget >= fixed + bank.rowBytes else { return .tooLarge }
        return .rows(Int((budget - fixed) / bank.rowBytes))
    }

    /// Where turning streaming on starts: the recommendation, else the server's own default for `true`.
    var startRows: Int {
        if case .rows(let n) = advice { return n }
        return StreamExperts.quarter.rows(of: bank.experts)
    }

    var adviceLine: String {
        let limit = memory.usableLabel
        switch advice {
        case .off:
            return L10n.format("Recommended: Off. The whole model (%@) fits in the %@ GPU limit.", Self.gb(packBytes), limit)
        case .rows(let n):
            return L10n.format("Recommended: %lld of %lld experts per layer in RAM, %@ of the %@ GPU limit.",
                               n, bank.experts, Self.gb(residentBytes(rows: n)), limit)
        case .tooLarge:
            return L10n.format("Too large for this Mac: the model without its experts needs %@ of the %@ GPU limit.",
                               Self.gb(residentBytes(rows: 0)), limit)
        }
    }

    static func gb(_ bytes: UInt64) -> String { SystemMemoryInfo.preciseGB(Double(bytes) / SystemMemoryInfo.bytesPerGiB) }
}
