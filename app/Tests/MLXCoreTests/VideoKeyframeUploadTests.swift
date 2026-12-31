import AppKit
import XCTest
@testable import MLXCore

final class VideoKeyframeUploadTests: XCTestCase {
    func testKeyframeConvertsMacOnlyImageFormatsAndPreservesPngBytes() throws {
        let bitmap = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: 2, pixelsHigh: 2, bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        for y in 0..<2 { for x in 0..<2 { bitmap.setColor(.red, atX: x, y: y) } }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("keyframe.tiff")
        try XCTUnwrap(bitmap.representation(using: .tiff, properties: [:])).write(to: path)
        let encoded = try XCTUnwrap(VideoGenService.imageFileToBase64(path: path.path))
        let data = try XCTUnwrap(Data(base64Encoded: encoded))
        XCTAssertEqual(AttachmentStore.sniffedExt(for: data), "png")
        let decoded = try XCTUnwrap(NSBitmapImageRep(data: data))
        XCTAssertEqual(decoded.pixelsWide, 2)
        XCTAssertEqual(decoded.pixelsHigh, 2)
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        try png.write(to: path)
        XCTAssertEqual(VideoGenService.imageFileToBase64(path: path.path), png.base64EncodedString())
        try Data("not an image".utf8).write(to: path)
        XCTAssertNil(VideoGenService.imageFileToBase64(path: path.path))
        XCTAssertThrowsError(try VideoGenService.keyframeToBase64(path: path.path))
        XCTAssertNil(try VideoGenService.keyframeToBase64(path: nil))
        XCTAssertNil(VideoGenService.imageFileToBase64(path: dir.appendingPathComponent("missing.png").path))
    }
}
