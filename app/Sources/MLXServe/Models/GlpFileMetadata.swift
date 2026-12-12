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
        var pos = 24
        var meta: [String: MetaValue] = [:]
        let nKV = readU64(data, at: 16)
        for _ in 0..<nKV {
            guard let key = readString(data, at: &pos) else { return .failure(GlpFileError(message: "bad kv key at \(pos)")) }
            guard pos + 4 <= data.count else { return .failure(GlpFileError(message: "truncated kv")) }
            let type = Int(readU32(data, at: pos)); pos += 4
            switch type {
            case 4, 5: meta[key] = .int(Int(readU32(data, at: pos))); pos += 4
            case 6:
                let f = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: pos, as: Float32.self) }
                meta[key] = .double(Double(f)); pos += 4
            case 7: meta[key] = .bool(data[pos] != 0); pos += 1
            case 8:
                guard let s = readString(data, at: &pos) else { return .failure(GlpFileError(message: "bad string for \(key)")) }
                meta[key] = .string(s)
            default:
                return .failure(GlpFileError(message: "unsupported kv type \(type) for \(key)"))
            }
        }
        let nTensors = readU64(data, at: 8)
        struct TensorInfo { let name: String; let dims: [Int]; let type: Int; let offset: Int }
        var infos: [TensorInfo] = []
        for _ in 0..<nTensors {
            guard let name = readString(data, at: &pos) else { return .failure(GlpFileError(message: "bad tensor name")) }
            guard pos + 4 <= data.count else { return .failure(GlpFileError(message: "truncated tensor info")) }
            let ndim = Int(readU32(data, at: pos)); pos += 4
            var dims: [Int] = []
            for _ in 0..<ndim { dims.append(Int(readU64(data, at: pos))); pos += 8 }
            let type = Int(readU32(data, at: pos)); pos += 4
            let offset = Int(readU64(data, at: pos)); pos += 8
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
                let n = info.dims.reduce(1, *) * (info.type == 0 ? 4 : 2)
                let start = dataStart + info.offset
                guard start + n <= data.count else { ok = false; break }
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

    private static func readU32(_ d: Data, at o: Int) -> UInt32 {
        d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) }
    }

    private static func readU64(_ d: Data, at o: Int) -> UInt64 {
        d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt64.self) }
    }

    private static func readString(_ d: Data, at pos: inout Int) -> String? {
        guard pos + 8 <= d.count else { return nil }
        let len = Int(readU64(d, at: pos)); pos += 8
        guard pos + len <= d.count else { return nil }
        defer { pos += len }
        return String(data: d[pos..<(pos + len)], encoding: .utf8)
    }
}
