import Foundation
import CryptoKit

/// `Result` needs an Error failure; parse failures are plain text for display.
struct GlpFileError: Error { let message: String }

extension Result {
    var successValue: Success? { if case .success(let v) = self { return v }; return nil }
    var failureMessage: String? { if case .failure(let e) = self { return (e as? GlpFileError)?.message ?? String(describing: e) }; return nil }
}

/// Read-only GLP metadata parsed straight from a `.gguf` vector file, plus a
/// content-hash verification. This is the file's identity: the settings UI
/// displays it and never edits it (GLP.md "Settings-surface contract").
///
/// Parser is the stdlib GGUF walk (little-endian): magic(4) version(u32)
/// n_tensors(u64) n_kv(u64), then KVs, then tensor infos
/// (name, n_dims, dims, type, data-relative offset), then 32-byte-aligned
/// tensor data. Verified byte-for-byte against the reference container reader
/// on qwen4-perlayer-glp.gguf (39 tensors, exact tensor match).
///
/// Every read is bounds-checked and every u64 -> Int conversion is checked, so
/// a truncated or hostile file returns `.failure` instead of trapping.
struct GlpFileMetadata: Equatable {
    let mode: String
    let hookPoint: String
    let specVersion: Int
    let alphaDefault: Double?
    let rank: Int
    let orthonormal: Bool
    let baseURL: String?
    let baseRevision: String?
    let declaredContentSHA256: String?
    let layerIDs: [Int]
    let directionWidth: Int

    enum VerifyState: Equatable {
        case verified
        case mismatch(expected: String)
        case notDeclared
        case failed(String)
    }

    /// Recomputes the content hash over the direction tensors (sorted layer
    /// order, raw fp32 bytes) and compares against `glp.content_sha256`.
    var verifyState: VerifyState

    /// Parse errors are surfaced as text; the UI shows them instead of guessing.
    static func load(path: String) -> Result<GlpFileMetadata, GlpFileError> {
        guard FileManager.default.fileExists(atPath: path) else {
            return .failure(GlpFileError(message: "file not found"))
        }
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
            return .failure(GlpFileError(message: "unreadable file"))
        }
        guard data.count >= 24, data[0..<4] == Data("GGUF".utf8) else {
            return .failure(GlpFileError(message: "not a GGUF file"))
        }
        guard let nKV = readU64(data, at: 16), let nTensors = readU64(data, at: 8) else {
            return .failure(GlpFileError(message: "truncated header"))
        }
        var pos = 24
        var meta: [String: MetaValue] = [:]
        for _ in 0..<nKV {
            guard let key = readString(data, at: &pos) else { return .failure(GlpFileError(message: "bad kv key at \(pos)")) }
            guard let rawType = readU32(data, at: pos) else { return .failure(GlpFileError(message: "truncated kv type for \(key)")) }
            let type = Int(rawType); pos += 4
            switch type {
            case 4, 5:
                guard let v = readU32(data, at: pos) else { return .failure(GlpFileError(message: "truncated kv value for \(key)")) }
                meta[key] = .int(Int(v)); pos += 4
            case 6:
                guard let bits = readU32(data, at: pos) else { return .failure(GlpFileError(message: "truncated kv value for \(key)")) }
                meta[key] = .double(Double(Float32(bitPattern: bits))); pos += 4
            case 7:
                guard pos < data.count else { return .failure(GlpFileError(message: "truncated kv value for \(key)")) }
                meta[key] = .bool(data[pos] != 0); pos += 1
            case 8:
                guard let s = readString(data, at: &pos) else { return .failure(GlpFileError(message: "bad string for \(key)")) }
                meta[key] = .string(s)
            default:
                return .failure(GlpFileError(message: "unsupported kv type \(type) for \(key)"))
            }
        }
        struct TensorInfo { let name: String; let dims: [Int]; let type: Int; let offset: Int }
        var infos: [TensorInfo] = []
        for _ in 0..<nTensors {
            guard let name = readString(data, at: &pos) else { return .failure(GlpFileError(message: "bad tensor name")) }
            guard let rawNDim = readU32(data, at: pos) else { return .failure(GlpFileError(message: "truncated tensor info for \(name)")) }
            let ndim = Int(rawNDim); pos += 4
            var dims: [Int] = []
            for _ in 0..<ndim {
                guard let dim = readInt(data, at: pos) else { return .failure(GlpFileError(message: "truncated or oversized tensor dims for \(name)")) }
                dims.append(dim); pos += 8
            }
            guard let rawType = readU32(data, at: pos) else { return .failure(GlpFileError(message: "truncated tensor info for \(name)")) }
            let type = Int(rawType); pos += 4
            guard let offset = readInt(data, at: pos) else { return .failure(GlpFileError(message: "truncated or oversized tensor offset for \(name)")) }
            pos += 8
            infos.append(TensorInfo(name: name, dims: dims, type: type, offset: offset))
        }
        let dataStart = (pos + 31) & ~31

        // direction.N tensors only; layer ids and width from dims
        var layers: [Int] = []
        var width = 0
        for info in infos where info.name.hasPrefix("direction.") {
            let tail = info.name.dropFirst("direction.".count)
            if let n = Int(tail), !tail.contains(".") {
                layers.append(n)
                if let d = info.dims.last { width = max(width, d) }
            }
        }
        layers.sort()

        // content_sha256: hash the direction tensors' raw bytes in sorted
        // layer order — the same construction the writer used.
        var verify: VerifyState = .notDeclared
        if case .string(let declared)? = meta["glp.content_sha256"], !layers.isEmpty {
            var hasher = SHA256()
            var ok = true
            for info in infos.sorted(by: { lhs, rhs in layerSortKey(lhs.name) < layerSortKey(rhs.name) })
            where info.name.hasPrefix("direction.") && !info.name.dropFirst("direction.".count).contains(".") {
                var n = info.type == 0 ? 4 : 2
                var overflow = false
                for d in info.dims {
                    let (product, didOverflow) = n.multipliedReportingOverflow(by: d)
                    if didOverflow { overflow = true; break }
                    n = product
                }
                let (start, startOverflow) = dataStart.addingReportingOverflow(info.offset)
                guard !overflow, !startOverflow, start >= 0, n >= 0,
                      start <= data.count, n <= data.count - start else {
                    ok = false; break
                }
                hasher.update(data: data[start..<(start + n)])
            }
            if ok {
                let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                verify = hex == declared ? .verified : .mismatch(expected: declared)
            } else {
                verify = .failed("truncated tensor data")
            }
        }

        let m = GlpFileMetadata(
            mode: meta["glp.mode"]?.stringValue ?? "",
            hookPoint: meta["glp.hook_point"]?.stringValue ?? "",
            specVersion: meta["glp.spec_version"]?.intValue ?? 1,
            alphaDefault: meta["glp.alpha_default"]?.doubleValue,
            rank: meta["glp.rank"]?.intValue ?? 1,
            orthonormal: meta["glp.orthonormal"]?.boolValue ?? false,
            baseURL: meta["glp.base_model"]?.stringValue,
            baseRevision: meta["glp.base_revision"]?.stringValue,
            declaredContentSHA256: meta["glp.content_sha256"]?.stringValue,
            layerIDs: layers,
            directionWidth: width,
            verifyState: verify)
        return .success(m)
    }

    private enum MetaValue {
        case string(String)
        case int(Int)
        case double(Double)
        case bool(Bool)
        var stringValue: String? { if case .string(let s) = self { return s }; return nil }
        var intValue: Int? { if case .int(let i) = self { return i }; return nil }
        var doubleValue: Double? {
            switch self { case .double(let d): return d; case .int(let i): return Double(i); default: return nil }
        }
        var boolValue: Bool? { if case .bool(let b) = self { return b }; return nil }
    }

    private static func layerSortKey(_ name: String) -> Int {
        guard name.hasPrefix("direction.") else { return Int.max }
        let tail = name.dropFirst("direction.".count)
        return tail.contains(".") ? Int.max : (Int(tail) ?? Int.max - 1)
    }

    private static func readU32(_ d: Data, at o: Int) -> UInt32? {
        guard o >= 0, d.count - o >= 4 else { return nil }
        return d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) }
    }

    private static func readU64(_ d: Data, at o: Int) -> UInt64? {
        guard o >= 0, d.count - o >= 8 else { return nil }
        return d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt64.self) }
    }

    /// u64 -> Int with the range check the stdlib initializer would trap on.
    private static func readInt(_ d: Data, at o: Int) -> Int? {
        guard let v = readU64(d, at: o), v <= UInt64(Int.max) else { return nil }
        return Int(v)
    }

    private static func readString(_ d: Data, at pos: inout Int) -> String? {
        guard let rawLen = readU64(d, at: pos), rawLen <= UInt64(Int.max) else { return nil }
        let len = Int(rawLen)
        let start = pos + 8
        guard len <= d.count - start else { return nil }
        defer { pos = start + len }
        return String(data: d[start..<(start + len)], encoding: .utf8)
    }
}
