import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import MLXCore

final class ViewImageTests: XCTestCase {

    private enum FixtureError: Error {
        case imageEncodeFailed
        case pdfCreationFailed
    }

    private let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!

    private func makeWorkspace() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("viewimage-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeImage(width: Int, height: Int, pixels: [UInt8]) -> CGImage {
        precondition(pixels.count == width * height * 4)
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        )
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: sRGB, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )!
    }

    private func makeGrayImage(width: Int, height: Int, values: [UInt8]) -> CGImage {
        precondition(values.count == width * height)
        let provider = CGDataProvider(data: Data(values) as CFData)!
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
            bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )!
    }

    private func writeImage(_ image: CGImage, to url: URL, type: UTType, orientation: Int? = nil) throws {
        guard let destination = CGImageDestinationCreateWithURL(
            url as CFURL, type.identifier as CFString, 1, nil
        ) else { throw FixtureError.imageEncodeFailed }
        let properties: CFDictionary? = orientation.map {
            [kCGImagePropertyOrientation: $0] as CFDictionary
        }
        CGImageDestinationAddImage(destination, image, properties)
        guard CGImageDestinationFinalize(destination) else { throw FixtureError.imageEncodeFailed }
    }

    private func writePDF(to url: URL) throws {
        var box = CGRect(x: 0, y: 0, width: 16, height: 16)
        guard let consumer = CGDataConsumer(url: url as CFURL),
              let context = CGContext(consumer: consumer, mediaBox: &box, nil) else {
            throw FixtureError.pdfCreationFailed
        }
        context.beginPDFPage(nil)
        context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        context.fill(box)
        context.endPDFPage()
        context.closePDF()
    }

    private func rgbaPixels(_ image: CGImage) -> (width: Int, height: Int, pixels: [UInt8]) {
        var pixels = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        )
        pixels.withUnsafeMutableBytes { buffer in
            let context = CGContext(
                data: buffer.baseAddress, width: image.width, height: image.height,
                bitsPerComponent: 8, bytesPerRow: image.width * 4,
                space: sRGB, bitmapInfo: bitmapInfo.rawValue
            )!
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        return (image.width, image.height, pixels)
    }

    private func decodePNG(_ data: Data) throws -> (width: Int, height: Int, pixels: [UInt8]) {
        let source = try XCTUnwrap(CGImageSourceCreateWithData(data as CFData, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        return rgbaPixels(image)
    }

    private func pixel(_ image: (width: Int, height: Int, pixels: [UInt8]), x: Int, y: Int) -> [UInt8] {
        let offset = (y * image.width + x) * 4
        return Array(image.pixels[offset..<(offset + 4)])
    }

    private func assertColor(
        _ actual: [UInt8], _ expected: [UInt8], tolerance: Int = 3,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        for channel in 0..<4 {
            XCTAssertLessThanOrEqual(
                abs(Int(actual[channel]) - Int(expected[channel])), tolerance,
                "RGBA \(actual) != \(expected) at channel \(channel)", file: file, line: line
            )
        }
    }

    private func fill(width: Int, height: Int, color: [UInt8]) -> [UInt8] {
        Array(repeating: color, count: width * height).flatMap { $0 }
    }

    private func setPixel(_ pixels: inout [UInt8], width: Int, x: Int, y: Int, color: [UInt8]) {
        let offset = (y * width + x) * 4
        pixels.replaceSubrange(offset..<(offset + 4), with: color)
    }

    // MARK: - Pixels and ordering

    func testCropsBeforeScalingAndReportsCaptionAndOrder() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        var primaryPixels = fill(width: 1000, height: 500, color: [0, 255, 0, 255])
        for y in 10..<210 {
            for x in 20..<420 {
                setPixel(&primaryPixels, width: 1000, x: x, y: y, color: [255, 0, 0, 255])
            }
        }
        for y in 0..<16 {
            for x in 0..<16 {
                setPixel(&primaryPixels, width: 1000, x: 20+x, y: 10+y, color: [255, 255, 0, 255])
                setPixel(&primaryPixels, width: 1000, x: 419-x, y: 209-y, color: [0, 0, 255, 255])
            }
        }

        var comparePixels = fill(width: 1000, height: 500, color: [255, 0, 255, 255])
        for y in 10..<210 {
            for x in 20..<420 {
                setPixel(&comparePixels, width: 1000, x: x, y: y, color: [0, 255, 255, 255])
            }
        }

        let primaryURL = root.appendingPathComponent("primary.png")
        let compareURL = root.appendingPathComponent("compare.png")
        try writeImage(makeImage(width: 1000, height: 500, pixels: primaryPixels), to: primaryURL, type: .png)
        try writeImage(makeImage(width: 1000, height: 500, pixels: comparePixels), to: compareURL, type: .png)

        let result = try ViewImageHandler().read(parameters: [
            "path": primaryURL.path,
            "comparePath": compareURL.path,
            "region": "20, 10, 400, 200",
            "maxEdge": "200",
        ], workingDirectory: root.path)

        let images = try XCTUnwrap(result.images)
        XCTAssertEqual(images.count, 2)
        let first = try decodePNG(images[0].data)
        let second = try decodePNG(images[1].data)
        XCTAssertTrue(images[0].data.starts(with: [0x89, 0x50, 0x4E, 0x47]))

        XCTAssertEqual(first.width, 200)
        XCTAssertEqual(first.height, 100)
        XCTAssertEqual(second.width, 200)
        XCTAssertEqual(second.height, 100)
        assertColor(pixel(first, x: 6, y: 6), [255, 255, 0, 255])
        assertColor(pixel(first, x: 195, y: 95), [0, 0, 255, 255])
        assertColor(pixel(first, x: 100, y: 50), [255, 0, 0, 255])
        assertColor(pixel(second, x: 100, y: 50), [0, 255, 255, 255])

        let caption = result.caption
        XCTAssertTrue(caption.contains("1. primary"))
        XCTAssertTrue(caption.contains("2. compare"))
        XCTAssertTrue(caption.contains("1000x500"))
        XCTAssertTrue(caption.contains("x=20, y=10, width=400, height=200"))
        XCTAssertTrue(caption.contains("200x100"))
        XCTAssertLessThan(
            try XCTUnwrap(caption.range(of: "1. primary")?.lowerBound),
            try XCTUnwrap(caption.range(of: "2. compare")?.lowerBound)
        )
    }

    func testCropDecodeUsesTheScaleThePreviewNeeds() {
        let region = ViewImageRegion(x: 0, y: 0, width: 1000, height: 500)
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 4000, orientedHeight: 3000, region: region, maxEdge: 200
            ),
            800
        )
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 4000, orientedHeight: 3000, region: nil, maxEdge: 200
            ),
            200
        )
        let small = ViewImageRegion(x: 0, y: 0, width: 100, height: 100)
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 4000, orientedHeight: 3000, region: small, maxEdge: 200
            ),
            2309
        )
        XCTAssertEqual(
            ViewImageHandler.scaledCropRect(
                region,
                orientedWidth: 4000, orientedHeight: 3000,
                decodedWidth: 800, decodedHeight: 600
            ),
            CGRect(x: 0, y: 0, width: 200, height: 100)
        )
    }

    func testDecodeSizeStaysInsideTheFourMegapixelBudget() {
        let smallCrop = ViewImageRegion(x: 100, y: 100, width: 100, height: 100)
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 10000, orientedHeight: 10000,
                region: smallCrop, maxEdge: 1280
            ),
            2000, "a 100 MP source must not decode at full resolution for a small crop"
        )
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 10000, orientedHeight: 10000, region: nil, maxEdge: 2048
            ),
            2000
        )
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 100_000_000, orientedHeight: 1, region: nil, maxEdge: 2048
            ),
            2048
        )
        XCTAssertEqual(
            ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: 100_000_000, orientedHeight: 1,
                region: ViewImageRegion(x: 0, y: 0, width: 1, height: 1), maxEdge: 2048
            ),
            ViewImageHandler.maxDecodePixels,
            "an extreme panorama still caps at the pixel budget instead of decoding the source"
        )
        let cap = ViewImageHandler.decodeMaxPixelSize(
            orientedWidth: 100_000_000, orientedHeight: 1,
            region: ViewImageRegion(x: 0, y: 0, width: 1, height: 1), maxEdge: 2048
        )
        XCTAssertLessThanOrEqual(cap, ViewImageHandler.maxDecodePixels)

        let bounded = ViewImageHandler.scaledCropRect(
            ViewImageRegion(x: 9999, y: 9999, width: 1, height: 1),
            orientedWidth: 10000, orientedHeight: 10000,
            decodedWidth: 2000, decodedHeight: 2000
        )
        XCTAssertEqual(bounded, CGRect(x: 1999, y: 1999, width: 1, height: 1))
    }

    func testLargeSourceSmallCropRendersActualPreviewWithinBudget() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let width = 2200
        let height = 2200
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        pixels.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for index in 0..<(width * height) {
                words[index] = 0xFF00FF00 // green outside the crop
            }
            for y in 1000..<1512 {
                for x in 1000..<1512 {
                    words[y * width + x] = x < 1256 ? 0xFF0000FF : 0xFFFF0000 // red | blue
                }
            }
        }
        let url = root.appendingPathComponent("large.png")
        try writeImage(makeImage(width: width, height: height, pixels: pixels), to: url, type: .png)

        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let decoded = try XCTUnwrap(CGImageSourceCreateThumbnailAtIndex(source, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: ViewImageHandler.decodeMaxPixelSize(
                orientedWidth: width, orientedHeight: height,
                region: ViewImageRegion(x: 1000, y: 1000, width: 512, height: 512),
                maxEdge: 1024
            ),
            kCGImageSourceShouldCacheImmediately: true,
        ] as CFDictionary))
        XCTAssertLessThanOrEqual(
            Int64(decoded.width) * Int64(decoded.height),
            Int64(ViewImageHandler.maxDecodePixels)
        )

        let result = try ViewImageHandler().read(parameters: [
            "path": url.path,
            "region": "1000,1000,512,512",
            "maxEdge": "1024",
        ], workingDirectory: root.path)
        let preview = try decodePNG(try XCTUnwrap(result.images)[0].data)
        XCTAssertEqual(preview.width, 512)
        XCTAssertEqual(preview.height, 512)
        assertColor(pixel(preview, x: 32, y: 32), [255, 0, 0, 255], tolerance: 12)
        assertColor(pixel(preview, x: 480, y: 480), [0, 0, 255, 255], tolerance: 12)
        assertColor(pixel(preview, x: 32, y: 480), [255, 0, 0, 255], tolerance: 12)
        assertColor(pixel(preview, x: 480, y: 32), [0, 0, 255, 255], tolerance: 12)
    }

    func testHandlerReturnsCaptionAndImages() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("pixel.png")
        try writeImage(
            makeImage(width: 2, height: 2, pixels: fill(width: 2, height: 2, color: [10, 20, 30, 255])),
            to: url, type: .png
        )

        let result = try await ViewImageHandler().execute(
            parameters: ["path": url.path], workingDirectory: root.path
        )

        XCTAssertTrue(result.caption.contains("Preview dimensions: 2x2"))
        XCTAssertEqual(result.images?.count, 1)
    }

    @MainActor
    func testAgentDispatcherReturnsViewImagePixels() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("pixel.png")
        try writeImage(
            makeImage(width: 2, height: 2, pixels: fill(width: 2, height: 2, color: [10, 20, 30, 255])),
            to: url, type: .png
        )
        var workingDirectory: String? = root.path
        let call = APIClient.ToolCall(
            id: "view-1", name: "viewImage",
            arguments: ["path": url.path], rawArguments: ""
        )

        let result = await AgentEngine.executeToolCall(
            call,
            workingDirectory: &workingDirectory,
            repetition: AgentEngine.RepetitionTracker(),
            iteration: 0,
            agentMemory: AgentMemory(),
            allowedTools: [.viewImage]
        )

        XCTAssertTrue(result.output.contains("Preview dimensions: 2x2"))
        XCTAssertEqual(result.images?.count, 1)
    }

    func testRedMaskOverlayOnlyTouchesFirstImage() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let primaryURL = root.appendingPathComponent("primary.png")
        let compareURL = root.appendingPathComponent("compare.png")
        let maskURL = root.appendingPathComponent("mask.png")
        try writeImage(
            makeImage(width: 2, height: 2, pixels: fill(width: 2, height: 2, color: [255, 255, 255, 255])),
            to: primaryURL, type: .png
        )
        try writeImage(
            makeImage(width: 1, height: 1, pixels: [0, 0, 255, 255]),
            to: compareURL, type: .png
        )
        try writeImage(
            makeGrayImage(width: 2, height: 2, values: [255, 0, 0, 255]),
            to: maskURL, type: .png
        )

        let result = try ViewImageHandler().read(parameters: [
            "path": primaryURL.path,
            "comparePath": compareURL.path,
            "maskPath": maskURL.path,
            "maxEdge": "128",
        ], workingDirectory: root.path)

        let images = try XCTUnwrap(result.images)
        XCTAssertEqual(images.count, 2)
        let first = try decodePNG(images[0].data)
        let second = try decodePNG(images[1].data)
        let tinted = pixel(first, x: 0, y: 0)
        XCTAssertGreaterThan(tinted[0], 250)
        XCTAssertTrue((120...135).contains(Int(tinted[1])), "masked white should be translucent red: \(tinted)")
        XCTAssertTrue((120...135).contains(Int(tinted[2])), "masked white should be translucent red: \(tinted)")
        assertColor(pixel(first, x: 1, y: 0), [255, 255, 255, 255])
        assertColor(pixel(first, x: 0, y: 1), [255, 255, 255, 255])
        let lowerTinted = pixel(first, x: 1, y: 1)
        XCTAssertTrue((120...135).contains(Int(lowerTinted[1])))
        assertColor(pixel(second, x: 0, y: 0), [0, 0, 255, 255])

        XCTAssertTrue(result.caption.contains("Mask overlay:"))
        XCTAssertTrue(result.caption.contains("red"))
        XCTAssertTrue(result.caption.contains("mask.png"))
    }

    func testRedMaskUsesPremultipliedSourceOverOnTransparentPixels() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let primaryURL = root.appendingPathComponent("alpha.png")
        let maskURL = root.appendingPathComponent("mask.png")
        try writeImage(
            makeImage(width: 2, height: 1, pixels: [0, 0, 0, 0, 128, 128, 128, 128]),
            to: primaryURL, type: .png
        )
        try writeImage(
            makeGrayImage(width: 2, height: 1, values: [255, 255]),
            to: maskURL, type: .png
        )

        let result = try ViewImageHandler().read(parameters: [
            "path": primaryURL.path,
            "maskPath": maskURL.path,
        ], workingDirectory: root.path)
        let preview = try decodePNG(try XCTUnwrap(result.images)[0].data)

        assertColor(pixel(preview, x: 0, y: 0), [128, 0, 0, 128])
        assertColor(pixel(preview, x: 1, y: 0), [192, 64, 64, 192])
    }

    func testEXIFOrientationAppliesToMainCompareAndMask() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let colors: [[UInt8]] = [
            [255, 0, 0, 255], [0, 255, 0, 255],
            [0, 0, 255, 255], [255, 255, 0, 255],
            [0, 255, 255, 255], [255, 0, 255, 255],
        ]
        let raw = makeImage(width: 2, height: 3, pixels: colors.flatMap { $0 })
        let maskRaw = makeImage(
            width: 2, height: 3,
            pixels: fill(width: 2, height: 2, color: [0, 0, 0, 255])
                + fill(width: 2, height: 1, color: [255, 255, 255, 255])
        )

        let primaryURL = root.appendingPathComponent("primary.tiff")
        let compareURL = root.appendingPathComponent("compare.tiff")
        let maskURL = root.appendingPathComponent("mask.tiff")
        try writeImage(raw, to: primaryURL, type: .tiff, orientation: 6)
        try writeImage(raw, to: compareURL, type: .tiff, orientation: 6)
        try writeImage(maskRaw, to: maskURL, type: .tiff, orientation: 6)

        let source = try XCTUnwrap(CGImageSourceCreateWithURL(primaryURL as CFURL, nil))
        let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
        XCTAssertEqual((props[kCGImagePropertyOrientation] as? NSNumber)?.intValue, 6)

        let result = try ViewImageHandler().read(parameters: [
            "path": primaryURL.path,
            "comparePath": compareURL.path,
            "maskPath": maskURL.path,
            "maxEdge": "128",
        ], workingDirectory: root.path)

        let images = try XCTUnwrap(result.images)
        let first = try decodePNG(images[0].data)
        let second = try decodePNG(images[1].data)
        XCTAssertEqual(first.width, 3)
        XCTAssertEqual(first.height, 2)
        XCTAssertEqual(second.width, 3)
        XCTAssertEqual(second.height, 2)

        let maskedCyan = pixel(first, x: 0, y: 0)
        XCTAssertTrue((125...131).contains(Int(maskedCyan[0])))
        XCTAssertTrue((90...185).contains(Int(maskedCyan[1])), "masked cyan: \(maskedCyan)")
        XCTAssertTrue((90...185).contains(Int(maskedCyan[2])), "masked cyan: \(maskedCyan)")
        let red = pixel(first, x: 2, y: 0)
        XCTAssertGreaterThan(red[0], 180)
        XCTAssertLessThan(red[1], 80)
        XCTAssertLessThan(red[2], 80)
        let green = pixel(first, x: 2, y: 1)
        XCTAssertLessThan(green[0], 80)
        XCTAssertGreaterThan(green[1], 180)
        XCTAssertLessThan(green[2], 80)

        let compareCyan = pixel(second, x: 0, y: 0)
        XCTAssertLessThan(compareCyan[0], 80)
        XCTAssertGreaterThan(compareCyan[1], 180)
        XCTAssertGreaterThan(compareCyan[2], 180)
    }

    // MARK: - Parameter and resource limits

    func testMaxEdgeClampsAndRegionRejectsMalformedOrOutOfBounds() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let wideURL = root.appendingPathComponent("wide.png")
        let smallURL = root.appendingPathComponent("small.png")
        let tinyCompareURL = root.appendingPathComponent("tiny.png")
        let maskURL = root.appendingPathComponent("mask.png")
        try writeImage(
            makeImage(width: 2500, height: 100, pixels: fill(width: 2500, height: 100, color: [20, 40, 60, 255])),
            to: wideURL, type: .png
        )
        try writeImage(
            makeImage(width: 10, height: 10, pixels: fill(width: 10, height: 10, color: [20, 40, 60, 255])),
            to: smallURL, type: .png
        )
        try writeImage(
            makeImage(width: 8, height: 8, pixels: fill(width: 8, height: 8, color: [20, 40, 60, 255])),
            to: tinyCompareURL, type: .png
        )
        try writeImage(
            makeImage(width: 9, height: 10, pixels: fill(width: 9, height: 10, color: [255, 255, 255, 255])),
            to: maskURL, type: .png
        )

        let maximum = try ViewImageHandler().read(
            parameters: ["path": wideURL.path, "maxEdge": "9999"], workingDirectory: root.path
        )
        let maxPreview = try decodePNG(try XCTUnwrap(maximum.images)[0].data)
        XCTAssertEqual(maxPreview.width, 2048)
        XCTAssertEqual(maxPreview.height, 82)

        let minimum = try ViewImageHandler().read(
            parameters: ["path": wideURL.path, "maxEdge": "1"], workingDirectory: root.path
        )
        let minPreview = try decodePNG(try XCTUnwrap(minimum.images)[0].data)
        XCTAssertEqual(minPreview.width, 128)
        XCTAssertEqual(minPreview.height, 5)

        for region in ["0,0,11,10", "-1,0,2,2", "0,0,0,2", "0,0,2", "nope", "0,0,2,2x"] {
            XCTAssertThrowsError(try ViewImageHandler().read(
                parameters: ["path": smallURL.path, "region": region], workingDirectory: root.path
            ), "region must be rejected: \(region)")
        }
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": smallURL.path, "comparePath": tinyCompareURL.path, "region": "0,0,9,9"],
            workingDirectory: root.path
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("compare"))
        }
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": smallURL.path, "maskPath": maskURL.path], workingDirectory: root.path
        )) { error in
            XCTAssertTrue(error.localizedDescription.lowercased().contains("mask"))
            XCTAssertTrue(error.localizedDescription.contains("dimensions"))
        }
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": smallURL.path, "maxEdge": "large"], workingDirectory: root.path
        ))
    }

    func testRejectsOversizedFilesPixelCountsAndMalformedInput() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let largeURL = root.appendingPathComponent("large.png")
        XCTAssertTrue(FileManager.default.createFile(atPath: largeURL.path, contents: nil))
        let handle = try FileHandle(forWritingTo: largeURL)
        try handle.truncate(atOffset: UInt64(64 * 1024 * 1024 + 1))
        try handle.close()
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": largeURL.path], workingDirectory: root.path
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("64 MiB"))
        }

        let malformedURL = root.appendingPathComponent("malformed.png")
        try Data("not an image".utf8).write(to: malformedURL)
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": malformedURL.path], workingDirectory: root.path
        ))

        XCTAssertTrue(ViewImageHandler.validDimensions(width: 10000, height: 10000))
        XCTAssertFalse(ViewImageHandler.validDimensions(width: 10001, height: 10000))
        XCTAssertFalse(ViewImageHandler.validDimensions(width: Int.max, height: Int.max))
        XCTAssertFalse(ViewImageHandler.validDimensions(width: 1, height: 0))
    }

    // MARK: - Workspace and raster-file constraints

    func testGateWorkspaceSymlinkAndRasterChecksForEveryPath() throws {
        let root = try makeWorkspace()
        let outside = try makeWorkspace()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }

        let insideURL = root.appendingPathComponent("inside.png")
        let outsideURL = outside.appendingPathComponent("outside.png")
        let pixels: [UInt8] = [255, 0, 0, 255]
        try writeImage(makeImage(width: 1, height: 1, pixels: pixels), to: insideURL, type: .png)
        try writeImage(makeImage(width: 1, height: 1, pixels: pixels), to: outsideURL, type: .png)

        let forced = ViewImageHandler(gate: FileToolSandboxGate(forcedRejection: { _ in "__GATE__" }))
        XCTAssertThrowsError(try forced.read(parameters: [:], workingDirectory: root.path)) { error in
            XCTAssertTrue(error.localizedDescription.contains("__GATE__"))
        }
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": insideURL.path], workingDirectory: nil
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("working folder"))
        }
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": "../outside.png"], workingDirectory: root.path
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("Access denied"))
        }

        let linkURL = root.appendingPathComponent("escape.png")
        try FileManager.default.createSymbolicLink(atPath: linkURL.path, withDestinationPath: outsideURL.path)
        for key in ["path", "comparePath", "maskPath"] {
            var parameters = ["path": insideURL.path]
            parameters[key] = linkURL.path
            XCTAssertThrowsError(try ViewImageHandler().read(
                parameters: parameters, workingDirectory: root.path
            ), "\(key) must reject a symlink escape") { error in
                XCTAssertTrue(error.localizedDescription.contains("outside the workspace"))
            }
        }

        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": root.path], workingDirectory: root.path
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("regular file"))
        }

        let pdfURL = root.appendingPathComponent("document.pdf")
        try writePDF(to: pdfURL)
        XCTAssertThrowsError(try ViewImageHandler().read(
            parameters: ["path": pdfURL.path], workingDirectory: root.path
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("PDF"))
        }
    }
}
