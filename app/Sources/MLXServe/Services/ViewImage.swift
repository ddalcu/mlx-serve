import CoreGraphics
import Darwin
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Reads one or two workspace raster images into lossless PNG previews.
struct ViewImageHandler: ToolHandler {
    var gate = FileToolSandboxGate()

    private static let maxFileBytes: Int64 = 64 * 1024 * 1024
    private static let maxPixels = 100_000_000
    /// Whole-image decode size cap for every preview input. Crops scale their
    /// coordinates into this decoded image instead of forcing a full-size decode.
    static let maxDecodePixels = 4_000_000
    private static let defaultMaxEdge = 1280
    private static let minMaxEdge = 128
    private static let maxMaxEdge = 2048

    func execute(parameters: [String: String], workingDirectory: String?) async throws -> ToolOutput {
        let gate = self.gate
        return try await Task.detached(priority: .userInitiated) {
            try ViewImageHandler(gate: gate).read(
                parameters: parameters, workingDirectory: workingDirectory
            )
        }.value
    }

    func read(
        parameters: [String: String], workingDirectory: String?
    ) throws -> ToolOutput {
        try gate.check(workingDirectory: workingDirectory)

        guard let path = parameters["path"],
              !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ToolError.missingParameter("path")
        }
        let comparePath = Self.optionalPath(parameters["comparePath"])
        let maskPath = Self.optionalPath(parameters["maskPath"])
        let region = try Self.parseRegion(parameters["region"])
        let maxEdge = try Self.parseMaxEdge(parameters["maxEdge"])

        let primary = try Self.prepareInput(path, workingDirectory: workingDirectory)
        let compare = try comparePath.map {
            try Self.prepareInput($0, workingDirectory: workingDirectory)
        }
        let mask = try maskPath.map {
            try Self.prepareInput($0, workingDirectory: workingDirectory)
        }

        if let region {
            try Self.validate(region: region, for: primary, label: "primary")
            if let compare {
                try Self.validate(region: region, for: compare, label: "compare")
            }
        }
        if let mask,
           mask.orientedWidth != primary.orientedWidth
            || mask.orientedHeight != primary.orientedHeight {
            throw ToolError.executionFailed(
                "Mask dimensions \(mask.orientedWidth)x\(mask.orientedHeight) do not match primary image dimensions \(primary.orientedWidth)x\(primary.orientedHeight) after EXIF orientation"
            )
        }

        let primaryPreview = try Self.render(
            primary, mask: mask, region: region, maxEdge: maxEdge
        )
        var previews: [(label: String, input: ViewImageInput, preview: ViewImagePreview)] = [
            ("primary", primary, primaryPreview),
        ]
        var images = [ChatImage(data: primaryPreview.data)]
        if let compare {
            let preview = try Self.render(
                compare, mask: nil, region: region, maxEdge: maxEdge
            )
            previews.append(("compare", compare, preview))
            images.append(ChatImage(data: preview.data))
        }

        let caption = Self.caption(
            previews: previews, region: region, maskPath: maskPath
        )
        return ToolOutput(caption, images: images)
    }

    // MARK: - Parameters

    private static func optionalPath(_ raw: String?) -> String? {
        guard let raw,
              !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        return raw
    }

    private static func parseMaxEdge(_ raw: String?) throws -> Int {
        guard let raw else { return defaultMaxEdge }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return defaultMaxEdge }
        guard let value = Int(trimmed) else {
            throw ToolError.executionFailed(
                "Invalid maxEdge '\(raw)': expected an integer between \(minMaxEdge) and \(maxMaxEdge)"
            )
        }
        return min(maxMaxEdge, max(minMaxEdge, value))
    }

    private static func parseRegion(_ raw: String?) throws -> ViewImageRegion? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return nil }
        let parts = trimmed.split(separator: ",", omittingEmptySubsequences: false)
        guard parts.count == 4 else {
            throw ToolError.executionFailed(
                "Invalid region '\(raw)': expected x,y,width,height"
            )
        }
        let values = parts.compactMap {
            Int($0.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        guard values.count == 4 else {
            throw ToolError.executionFailed(
                "Invalid region '\(raw)': expected four integers x,y,width,height"
            )
        }
        let region = ViewImageRegion(
            x: values[0], y: values[1], width: values[2], height: values[3]
        )
        guard region.x >= 0, region.y >= 0, region.width > 0, region.height > 0 else {
            throw ToolError.executionFailed(
                "Invalid region '\(raw)': x/y must be non-negative and width/height must be positive"
            )
        }
        return region
    }

    private static func validate(
        region: ViewImageRegion, for input: ViewImageInput, label: String
    ) throws {
        guard region.width <= input.orientedWidth,
              region.height <= input.orientedHeight,
              region.x <= input.orientedWidth - region.width,
              region.y <= input.orientedHeight - region.height else {
            throw ToolError.executionFailed(
                "Region x=\(region.x), y=\(region.y), width=\(region.width), height=\(region.height) is outside \(label) image dimensions \(input.orientedWidth)x\(input.orientedHeight)"
            )
        }
    }

    // MARK: - Input validation

    static func validDimensions(width: Int, height: Int) -> Bool {
        width > 0 && height > 0 && width <= maxPixels / height
    }

    private static func prepareInput(
        _ requestedPath: String, workingDirectory: String?
    ) throws -> ViewImageInput {
        let resolved = try resolveAndConfine(
            requestedPath, workingDirectory: workingDirectory
        )

        let fd = resolved.withCString {
            Darwin.open($0, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        }
        guard fd >= 0 else {
            throw ToolError.executionFailed("Cannot read image file: \(requestedPath)")
        }
        defer { Darwin.close(fd) }

        var info = stat()
        guard Darwin.fstat(fd, &info) == 0 else {
            throw ToolError.executionFailed("Cannot read image file: \(requestedPath)")
        }
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw ToolError.executionFailed("Not a regular file: \(requestedPath)")
        }
        let fileSize = Int64(info.st_size)
        guard fileSize > 0 else {
            throw ToolError.executionFailed("Image file is empty or unreadable: \(requestedPath)")
        }
        guard fileSize <= maxFileBytes else {
            throw ToolError.executionFailed(
                "Image file exceeds the 64 MiB limit: \(requestedPath)"
            )
        }
        let data = try readBoundedData(fd: fd, size: Int(fileSize), requestedPath: requestedPath)

        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(source) > 0 else {
            throw ToolError.executionFailed(
                "Not a valid raster image: \(requestedPath)"
            )
        }
        guard let typeIdentifier = CGImageSourceGetType(source) as String?,
              let type = UTType(typeIdentifier) else {
            throw ToolError.executionFailed(
                "Could not determine image type: \(requestedPath)"
            )
        }
        if type == .pdf || type.conforms(to: .pdf) {
            throw ToolError.executionFailed(
                "PDF files are not supported; provide a raster image: \(requestedPath)"
            )
        }
        guard type.conforms(to: .image), !type.conforms(to: .svg) else {
            throw ToolError.executionFailed(
                "Unsupported non-raster file: \(requestedPath)"
            )
        }

        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let rawWidth = integer(properties[kCGImagePropertyPixelWidth]),
              let rawHeight = integer(properties[kCGImagePropertyPixelHeight]),
              rawWidth > 0, rawHeight > 0 else {
            throw ToolError.executionFailed(
                "Image has missing or invalid dimensions: \(requestedPath)"
            )
        }
        guard validDimensions(width: rawWidth, height: rawHeight) else {
            throw ToolError.executionFailed(
                "Image exceeds the 100-megapixel limit: \(requestedPath)"
            )
        }
        let orientation = integer(properties[kCGImagePropertyOrientation]) ?? 1
        guard (1...8).contains(orientation) else {
            throw ToolError.executionFailed(
                "Image has invalid EXIF orientation \(orientation): \(requestedPath)"
            )
        }
        let swapsAxes = orientation >= 5
        return ViewImageInput(
            requestedPath: requestedPath,
            source: source,
            orientedWidth: swapsAxes ? rawHeight : rawWidth,
            orientedHeight: swapsAxes ? rawWidth : rawHeight
        )
    }

    private static func readBoundedData(
        fd: Int32, size: Int, requestedPath: String
    ) throws -> Data {
        var data = Data(count: size)
        var offset = 0
        try data.withUnsafeMutableBytes { buffer in
            guard let base = buffer.baseAddress else { return }
            while offset < size {
                let count = Darwin.read(fd, base.advanced(by: offset), size - offset)
                if count > 0 {
                    offset += count
                } else if count == 0 {
                    break
                } else if errno != EINTR {
                    throw ToolError.executionFailed("Cannot read image file: \(requestedPath)")
                }
            }
        }
        return offset == size ? data : Data(data.prefix(offset))
    }

    private static func integer(_ value: Any?) -> Int? {
        if let value = value as? Int { return value }
        if let value = value as? NSNumber { return value.intValue }
        return nil
    }

    // MARK: - Image rendering

    private static func render(
        _ input: ViewImageInput, mask: ViewImageInput?, region: ViewImageRegion?, maxEdge: Int
    ) throws -> ViewImagePreview {
        let size = previewDimensions(width: region?.width ?? input.orientedWidth,
                                     height: region?.height ?? input.orientedHeight, maxEdge: maxEdge)
        func pixels(_ item: ViewImageInput) throws -> [UInt8] {
            try autoreleasepool {
                let image = try thumbnail(item, maxPixelSize: decodeMaxPixelSize(
                    orientedWidth: item.orientedWidth,
                    orientedHeight: item.orientedHeight,
                    region: region,
                    maxEdge: maxEdge
                ))
                let selected: CGImage
                if let r = region {
                    let scaled = scaledCropRect(
                        r,
                        orientedWidth: item.orientedWidth,
                        orientedHeight: item.orientedHeight,
                        decodedWidth: image.width,
                        decodedHeight: image.height
                    )
                    guard let crop = image.cropping(to: scaled) else {
                        throw ToolError.executionFailed("Could not crop image: \(item.requestedPath)")
                    }
                    selected = crop
                } else {
                    selected = image
                }
                return try renderRGBA(selected, targetWidth: size.width, targetHeight: size.height)
            }
        }
        var base = try pixels(input)
        if let mask { try overlayRedMask(base: &base, mask: pixels(mask)) }
        let data = try encodePNG(pixels: base, width: size.width, height: size.height)
        return ViewImagePreview(data: data, width: size.width, height: size.height)
    }

    static func decodeMaxPixelSize(
        orientedWidth: Int, orientedHeight: Int,
        region: ViewImageRegion?, maxEdge: Int
    ) -> Int {
        let longest = max(orientedWidth, orientedHeight)
        let shortest = min(orientedWidth, orientedHeight)
        guard longest > 0, shortest > 0 else { return max(1, maxEdge) }
        let desired: Int
        if let region {
            let cropLongest = max(region.width, region.height)
            let needed = Int64(maxEdge) * Int64(longest) / Int64(cropLongest)
            desired = Int(min(Int64(longest), needed))
        } else {
            desired = min(longest, maxEdge)
        }
        guard desired > 0 else { return 1 }
        if decodedPixelCount(longest: longest, shortest: shortest, maxPixelSize: desired)
            <= Int64(maxDecodePixels) {
            return desired
        }
        var low = 1
        var high = desired
        var best = 1
        while low <= high {
            let mid = low + (high - low) / 2
            if decodedPixelCount(longest: longest, shortest: shortest, maxPixelSize: mid)
                <= Int64(maxDecodePixels) {
                best = mid
                low = mid + 1
            } else {
                high = mid - 1
            }
        }
        return best
    }

    /// Upper bound for the decoded image, rounding the short side up like a
    /// thumbnail generator may. Keeps the fixed pixel budget true for both
    /// ordinary photographs and near-1D panoramas.
    private static func decodedPixelCount(longest: Int, shortest: Int, maxPixelSize: Int) -> Int64 {
        let shortSide = max(
            1,
            Int((Int64(shortest) * Int64(maxPixelSize) + Int64(longest) - 1) / Int64(longest))
        )
        return Int64(maxPixelSize) * Int64(shortSide)
    }

    static func scaledCropRect(
        _ region: ViewImageRegion,
        orientedWidth: Int, orientedHeight: Int,
        decodedWidth: Int, decodedHeight: Int
    ) -> CGRect {
        guard orientedWidth > 0, orientedHeight > 0,
              decodedWidth > 0, decodedHeight > 0 else { return .zero }
        let scaleX = Double(decodedWidth) / Double(orientedWidth)
        let scaleY = Double(decodedHeight) / Double(orientedHeight)
        let minX = max(0, min(decodedWidth - 1, Int(floor(Double(region.x) * scaleX))))
        let minY = max(0, min(decodedHeight - 1, Int(floor(Double(region.y) * scaleY))))
        let maxX = max(minX + 1, min(decodedWidth, Int(ceil(Double(region.x + region.width) * scaleX))))
        let maxY = max(minY + 1, min(decodedHeight, Int(ceil(Double(region.y + region.height) * scaleY))))
        return CGRect(
            x: minX,
            y: minY,
            width: maxX - minX,
            height: maxY - minY
        )
    }

    private static func thumbnail(
        _ input: ViewImageInput, maxPixelSize: Int
    ) throws -> CGImage {
        let source = input.source
        let longest = max(input.orientedWidth, input.orientedHeight)
        let requested = min(longest, maxPixelSize)
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: requested,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(
            source, 0, options as CFDictionary
        ) else {
            throw ToolError.executionFailed(
                "Could not decode image: \(input.requestedPath)"
            )
        }
        guard image.width > 0, image.height > 0,
              max(image.width, image.height) <= requested,
              Int64(image.width) * Int64(image.height) <= Int64(maxDecodePixels) else {
            throw ToolError.executionFailed(
                "Could not create a bounded preview for: \(input.requestedPath)"
            )
        }
        return image
    }

    private static func previewDimensions(
        width: Int, height: Int, maxEdge: Int
    ) -> (width: Int, height: Int) {
        let scale = min(1.0, Double(maxEdge) / Double(max(width, height)))
        return (max(1, Int((Double(width) * scale).rounded())), max(1, Int((Double(height) * scale).rounded())))
    }

    private static func renderRGBA(
        _ image: CGImage, targetWidth: Int, targetHeight: Int
    ) throws -> [UInt8] {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw ToolError.executionFailed("Could not create sRGB color space")
        }
        var pixels = [UInt8](repeating: 0, count: targetWidth * targetHeight * 4)
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue
        )
        let didRender = pixels.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress,
                width: targetWidth,
                height: targetHeight,
                bitsPerComponent: 8,
                bytesPerRow: targetWidth * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo.rawValue
            ) else { return false }

            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
            return true
        }
        guard didRender else {
            throw ToolError.executionFailed("Could not allocate preview bitmap")
        }
        return pixels
    }

    private static func overlayRedMask(base: inout [UInt8], mask: [UInt8]) throws {
        guard base.count == mask.count else {
            throw ToolError.executionFailed("Mask preview size does not match primary image")
        }
        for offset in stride(from: 0, to: base.count, by: 4) {
            let maskAlpha = Int(mask[offset + 3])
            guard maskAlpha > 0 else { continue }
            let luminance = (
                54 * Int(mask[offset]) + 183 * Int(mask[offset + 1])
                    + 19 * Int(mask[offset + 2]) + 128
            ) >> 8
            // The RGB channels are already premultiplied by mask alpha.
            let overlay = (luminance * 128 + 127) / 255
            guard overlay > 0 else { continue }
            let inverse = 255 - overlay
            let baseAlpha = Int(base[offset + 3])
            let red = overlay + (Int(base[offset]) * inverse + 127) / 255
            let green = (Int(base[offset + 1]) * inverse + 127) / 255
            let blue = (Int(base[offset + 2]) * inverse + 127) / 255
            let alpha = overlay + (baseAlpha * inverse + 127) / 255
            base[offset] = UInt8(min(255, red))
            base[offset + 1] = UInt8(min(255, green))
            base[offset + 2] = UInt8(min(255, blue))
            base[offset + 3] = UInt8(min(255, alpha))
        }
    }

    private static func encodePNG(
        pixels: [UInt8], width: Int, height: Int
    ) throws -> Data {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(pixels) as CFData) else {
            throw ToolError.executionFailed("Could not encode preview PNG")
        }
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue
        )
        guard let image = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ), let output = CFDataCreateMutable(nil, 0),
           let destination = CGImageDestinationCreateWithData(
               output, UTType.png.identifier as CFString, 1, nil
           ) else {
            throw ToolError.executionFailed("Could not encode preview PNG")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw ToolError.executionFailed("Could not encode preview PNG")
        }
        return output as Data
    }

    // MARK: - Caption

    private static func caption(
        previews: [(label: String, input: ViewImageInput, preview: ViewImagePreview)],
        region: ViewImageRegion?, maskPath: String?
    ) -> String {
        var lines = ["Image order:"]
        for (index, entry) in previews.enumerated() {
            lines.append("\(index + 1). \(entry.label): \(entry.input.requestedPath)")
            lines.append(
                "   Source dimensions (EXIF-oriented): \(entry.input.orientedWidth)x\(entry.input.orientedHeight)"
            )
            if let region {
                lines.append(
                    "   Crop: x=\(region.x), y=\(region.y), width=\(region.width), height=\(region.height)"
                )
            } else {
                lines.append("   Crop: none (full image)")
            }
            lines.append(
                "   Preview dimensions: \(entry.preview.width)x\(entry.preview.height) PNG (lossless)"
            )
            if entry.label == "primary", let maskPath {
                lines.append(
                    "   Mask overlay: \(maskPath) (red, up to 50% opacity)"
                )
            }
        }
        return lines.joined(separator: "\n")
    }
}

struct ViewImageRegion {
    let x: Int
    let y: Int
    let width: Int
    let height: Int
}

private struct ViewImageInput {
    let requestedPath: String
    let source: CGImageSource
    let orientedWidth: Int
    let orientedHeight: Int
}

private struct ViewImagePreview {
    let data: Data
    let width: Int
    let height: Int
}
