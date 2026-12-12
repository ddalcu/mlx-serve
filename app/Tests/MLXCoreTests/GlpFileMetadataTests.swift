import XCTest
import CryptoKit
@testable import MLXCore

/// GlpFileMetadata: the stdlib GGUF walk behind the read-only identity block.
/// The fixture is a real (minimal) GGUF built with the writer's conventions —
/// the n_kv offset bug (reading byte 12 instead of 16) shipped because there
/// was no test walking a real header; this is that test.
final class GlpFileMetadataTests: XCTestCase {

    private struct Writer {
        var d = Data()
        mutating func u8(_ v: UInt8) { d.append(v) }
        mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        mutating func str(_ s: String) { u64(UInt64(s.utf8.count)); d.append(contentsOf: Data(s.utf8)) }
        mutating func kvStr(_ k: String, _ v: String) { str(k); u32(8); str(v) }
        mutating func kvU32(_ k: String, _ v: UInt32) { str(k); u32(4); u32(v) }
        mutating func kvF32(_ k: String, _ v: Float32) { str(k); u32(6); withUnsafeBytes(of: v.bitPattern.littleEndian) { d.append(contentsOf: $0) } }
        mutating func kvBool(_ k: String, _ v: Bool) { str(k); u32(7); u8(v ? 1 : 0) }
    }

    /// rank-1 GLP with one or two direction tensors, fp32, width 4 for a tiny hash.
    private func fixture(layers: [Int]) -> Data {
        let width = 4
        var kv = Writer()
        kv.kvStr("glp.mode", "project")
        kv.kvStr("glp.hook_point", "residual_stream_post_layer")
        kv.kvU32("glp.spec_version", 1)
        kv.kvF32("glp.alpha_default", 1.25)
        kv.kvU32("glp.rank", 1)
        kv.kvBool("glp.orthonormal", true)
        kv.kvStr("glp.base_model", "Test/Test-1B")
        kv.kvStr("glp.base_revision", "0123456789abcdef0123456789abcdef01234567")

        var tensors: [(layer: Int, bytes: [UInt8])] = layers.map { layer in
            (layer, (0..<width).map { UInt8(truncatingIfNeeded: 0xAA + layer + $0) })
        }
        tensors.sort { $0.layer < $1.layer }

        // content hash over sorted direction bytes
        // hash what the file STORES: fp32-expanded bytes in sorted layer order
        var hashInput = Data()
        for t in tensors {
            for b in t.bytes { withUnsafeBytes(of: UInt32(b).littleEndian) { hashInput.append(contentsOf: $0) } }
        }
        let sha = SHA256Hex(hashInput)
        kv.kvStr("glp.content_sha256", sha)
        kv.kvStr("glp.layer_ids_zero_based", layers.map(String.init).joined(separator: ","))

        var out = Writer()
        out.d.append(contentsOf: Data("GGUF".utf8))
        out.u32(3)
        out.u64(UInt64(tensors.count))
        out.u64(10) // n_kv — the field the shipped bug misread at offset 12
        out.d.append(kv.d)

        var dataSection = Data()
        for t in tensors {
            out.str("direction.\(t.layer)")
            out.u32(1)                 // n_dims
            out.u64(UInt64(width))     // dim
            out.u32(0)                 // fp32
            out.u64(UInt64(dataSection.count)) // data-relative offset
            var raw = [UInt8]()
            for b in t.bytes { withUnsafeBytes(of: UInt32(b).littleEndian) { raw.append(contentsOf: $0) } }
            dataSection.append(contentsOf: raw)
        }
        while out.d.count % 32 != 0 { out.u8(0) }
        out.d.append(dataSection)
        return out.d
    }

    /// Bare GGUF header with the given counts and no payload.
    private func header(nTensors: UInt64, nKV: UInt64) -> Data {
        var w = Writer()
        w.d.append(contentsOf: Data("GGUF".utf8))
        w.u32(3)
        w.u64(nTensors)
        w.u64(nKV)
        return w.d
    }

    private func SHA256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func write(_ data: Data) -> String {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glp-test-\(UUID().uuidString).gguf")
        try! data.write(to: url)
        return url.path
    }

    private func failureMessage(_ data: Data, file: StaticString = #filePath, line: UInt = #line) -> String? {
        let result = GlpFileMetadata.load(path: write(data))
        guard case .failure(let e) = result else {
            XCTFail("expected failure, got \(result)", file: file, line: line)
            return nil
        }
        return e.message
    }

    func testParsesIdentityAndVerifiesHash() {
        let path = write(fixture(layers: [1, 2]))
        let result = GlpFileMetadata.load(path: path)
        guard case .success(let m) = result else {
            return XCTFail("expected success, got \(result)")
        }
        XCTAssertEqual(m.mode, "project")
        XCTAssertEqual(m.hookPoint, "residual_stream_post_layer")
        XCTAssertEqual(m.specVersion, 1)
        XCTAssertEqual(m.rank, 1)
        XCTAssertTrue(m.orthonormal)
        XCTAssertEqual(m.alphaDefault, 1.25)
        XCTAssertEqual(m.baseURL, "Test/Test-1B")
        XCTAssertEqual(m.layerIDs, [1, 2])
        XCTAssertEqual(m.directionWidth, 4)
        XCTAssertEqual(m.verifyState, .verified)
    }

    func testHashMismatchIsReportedNotSilent() {
        var bytes = fixture(layers: [3])
        // corrupt one tensor byte in the data section (last byte of the file)
        bytes[bytes.count - 1] ^= 0xFF
        let path = write(bytes)
        let result = GlpFileMetadata.load(path: path)
        guard case .success(let m) = result else {
            return XCTFail("parse should succeed; only the hash differs, got \(result)")
        }
        guard case .mismatch = m.verifyState else {
            return XCTFail("expected mismatch, got \(m.verifyState)")
        }
    }

    func testNotAGGUFRefuses() {
        let path = write(Data("not a gguf at all".utf8))
        guard case .failure(let e) = GlpFileMetadata.load(path: path) else {
            return XCTFail("expected failure")
        }
        XCTAssertTrue(e.message.contains("GGUF"), e.message)
    }

    // MARK: - Truncation

    func testTruncatedKVStringValueFails() {
        var w = Writer()
        w.kvStr("glp.mode", "project")
        var bytes = header(nTensors: 0, nKV: 1)
        bytes.append(w.d)
        bytes = Data(bytes.prefix(bytes.count - 3)) // value length says 7, only 4 bytes present
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("glp.mode") == true, message ?? "nil")
    }

    func testTruncatedNumericKVValueFails() {
        var w = Writer()
        w.str("glp.rank"); w.u32(4); w.u32(1)
        var bytes = header(nTensors: 0, nKV: 1)
        bytes.append(w.d)
        bytes = Data(bytes.prefix(bytes.count - 2)) // half a u32 value
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("glp.rank") == true, message ?? "nil")
    }

    func testTruncatedBoolKVValueFails() {
        var w = Writer()
        w.str("glp.orthonormal"); w.u32(7); w.u8(1)
        var bytes = header(nTensors: 0, nKV: 1)
        bytes.append(w.d)
        bytes = Data(bytes.prefix(bytes.count - 1)) // bool byte missing
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("glp.orthonormal") == true, message ?? "nil")
    }

    func testTruncatedTensorNameFails() {
        var w = Writer()
        w.str("direction.0")
        var bytes = header(nTensors: 1, nKV: 0)
        bytes.append(w.d)
        bytes = Data(bytes.prefix(bytes.count - 2))
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("tensor name") == true, message ?? "nil")
    }

    func testTruncatedTensorDimsFails() {
        var w = Writer()
        w.str("direction.0"); w.u32(1); w.u64(4)
        var bytes = header(nTensors: 1, nKV: 0)
        bytes.append(w.d)
        bytes = Data(bytes.prefix(bytes.count - 4)) // half a dim u64
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("direction.0") == true, message ?? "nil")
    }

    func testTruncatedTensorInfoFails() {
        var w = Writer()
        w.str("direction.0"); w.u32(1); w.u64(4) // dims complete, type/offset missing
        var bytes = header(nTensors: 1, nKV: 0)
        bytes.append(w.d)
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("direction.0") == true, message ?? "nil")
    }

    // MARK: - Oversized conversions

    func testOversizedKVKeyLengthFails() {
        var w = Writer()
        w.u64(UInt64.max) // key length that cannot fit Int
        var bytes = header(nTensors: 0, nKV: 1)
        bytes.append(w.d)
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("kv key") == true, message ?? "nil")
    }

    func testOversizedKVStringLengthFails() {
        var w = Writer()
        w.str("glp.mode"); w.u32(8); w.u64(UInt64.max)
        var bytes = header(nTensors: 0, nKV: 1)
        bytes.append(w.d)
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("glp.mode") == true, message ?? "nil")
    }

    func testOversizedTensorDimensionFails() {
        var w = Writer()
        w.str("direction.0"); w.u32(1); w.u64(UInt64.max)
        var bytes = header(nTensors: 1, nKV: 0)
        bytes.append(w.d)
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("direction.0") == true, message ?? "nil")
    }

    func testOversizedTensorOffsetFails() {
        var w = Writer()
        w.str("direction.0"); w.u32(1); w.u64(4); w.u32(0); w.u64(UInt64.max)
        var bytes = header(nTensors: 1, nKV: 0)
        bytes.append(w.d)
        let message = failureMessage(bytes)
        XCTAssertTrue(message?.contains("direction.0") == true, message ?? "nil")
    }

    func testHugeCountsFailWithoutHanging() {
        let kv = header(nTensors: 0, nKV: UInt64.max)
        let kvMessage = failureMessage(kv)
        XCTAssertTrue(kvMessage?.contains("kv key") == true, kvMessage ?? "nil")

        let tensors = header(nTensors: UInt64.max, nKV: 0)
        let tensorMessage = failureMessage(tensors)
        XCTAssertTrue(tensorMessage?.contains("tensor name") == true, tensorMessage ?? "nil")
    }
}
