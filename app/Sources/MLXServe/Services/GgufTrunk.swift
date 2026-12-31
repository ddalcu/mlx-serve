import Foundation

/// Tells a whole model from an MTP draft head by a GGUF's tensor directory. Mirrors the Zig `engine_pick.blockZero`
/// and `files.setHoldsTrunk`, so the app lists what the server loads.
enum GgufTrunk {
    /// What one file's header says: `trunk` lists a language model's block 0, `head` marks a draft head, `neither`
    /// what one shard of a set may hold.
    enum BlockZero { case neither, trunk, head }

    /// Whether the GGUF at `path`, or its whole split set, is a language model: a shard lists block 0 and none marks a
    /// head. False when a file cannot be read, nil when a shard is missing: a download may still bring it.
    static func isHeld(byFileAt path: String) -> Bool? {
        guard let set = path.range(of: "-[0-9]{5}-of-[0-9]{5}\\.gguf$", options: .regularExpression),
              let count = Int(path.dropLast(5).suffix(5)), count > 1 else { return blockZero(byFileAt: path) == .trunk }
        var trunk = false, missing = false
        for n in 1...count {
            let shard = String(path[..<set.lowerBound]) + String(format: "-%05d-of-%05d.gguf", n, count)
            guard FileManager.default.fileExists(atPath: shard) else {
                missing = true
                continue
            }
            switch blockZero(byFileAt: shard) {
            case .neither: continue
            case .trunk: trunk = true
            case .head, nil: return false
            }
        }
        return missing ? nil : trunk
    }

    private static func blockZero(byFileAt path: String) -> BlockZero? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped) else { return nil }
        return blockZero(data)
    }

    /// A model that carries its own MTP head has block 0; a head alone has none, numbers its blocks past the trunk's, or
    /// marks its block 0 `nextn`. An `-assistant` arch is a drafter with blocks of its own.
    static func blockZero(_ data: Data) -> BlockZero? {
        data.withUnsafeBytes { raw in
            var r = Reader(raw: raw)
            guard r.string(4) == "GGUF", let version: UInt32 = r.int(), version == 2 || version == 3,
                  let tensors: UInt64 = r.int(), let keys: UInt64 = r.int() else { return nil }
            var i: UInt64 = 0
            while i < keys {
                guard let key = r.string(), let type: UInt32 = r.int() else { return nil }
                if key == "general.architecture", type == 8 {
                    guard let arch = r.string() else { return nil }
                    if arch.hasSuffix("-assistant") { return .head }
                } else if !r.skipValue(type) {
                    return nil
                }
                i += 1
            }
            var found = BlockZero.neither
            i = 0
            while i < tensors {
                guard let name = r.string() else { return nil }
                if name.hasPrefix("blk.0.") {
                    if name.hasPrefix("blk.0.nextn.") { return .head }
                    found = .trunk
                }
                guard let dims: UInt32 = r.int(), r.skip(UInt64(dims) * 8 + 12) else { return nil }  // dims, type, offset
                i += 1
            }
            return found
        }
    }

    private struct Reader {
        let raw: UnsafeRawBufferPointer
        var at = 0

        init(raw: UnsafeRawBufferPointer) { self.raw = raw }

        mutating func skip(_ n: UInt64) -> Bool {
            guard n <= UInt64(raw.count - at) else { return false }
            at += Int(n)
            return true
        }

        mutating func int<T: FixedWidthInteger>() -> T? {
            let start = at
            guard skip(UInt64(MemoryLayout<T>.size)) else { return nil }
            return T(littleEndian: raw.loadUnaligned(fromByteOffset: start, as: T.self))
        }

        /// A key, a name or an arch: 1 KiB at most, as on the server.
        mutating func string(_ fixed: UInt64? = nil) -> String? {
            guard let n = fixed ?? int(), n <= 1024 else { return nil }
            let start = at
            guard skip(n) else { return nil }
            return String(decoding: raw[start..<at], as: UTF8.self)
        }

        mutating func skipValue(_ type: UInt32) -> Bool {
            let sizes: [UInt32: UInt64] = [0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8]
            if let size = sizes[type] { return skip(size) }
            if type == 8 {
                guard let n: UInt64 = int() else { return false }
                return skip(n)
            }
            guard type == 9, let element: UInt32 = int(), element != 9, let count: UInt64 = int() else { return false }
            if let size = sizes[element] {
                let (bytes, overflow) = count.multipliedReportingOverflow(by: size)
                return !overflow && skip(bytes)
            }
            var i: UInt64 = 0
            while i < count {
                guard skipValue(element) else { return false }
                i += 1
            }
            return true
        }
    }
}
