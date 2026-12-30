import Accelerate
import CoreImage
import Foundation

extension GNMPortrait {
    static func read(_ url: URL) async throws -> GNMPortrait {
        try Task.checkCancellation()
        guard installed else { throw GNMError.invalidRig }
        guard let image = CIImage(contentsOf: url, options: [.applyOrientationProperty: true, .colorSpace: NSNull()]) else {
            throw GNMError.image
        }
        let bounds = image.extent.integral
        guard bounds.width > 0, bounds.height > 0, bounds.width <= 8192, bounds.height <= 8192,
              bounds.width * bounds.height <= 4096 * 4096 else { throw GNMError.image }
        let w = Int(bounds.width), h = Int(bounds.height)
        let context = CIContext(options: [.cacheIntermediates: false, .workingColorSpace: NSNull()])
        guard let source = context.createCGImage(image, from: bounds, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        else { throw GNMError.image }
        var rgba = Data(count: w*h*4), rgb = Data(count: w*h*3)
        try rgba.withUnsafeMutableBytes { bytes in
            context.render(image, toBitmap: bytes.baseAddress!, rowBytes: w*4, bounds: bounds, format: .RGBA8, colorSpace: nil)
            try rgb.withUnsafeMutableBytes { target in
                var src = vImage_Buffer(data: bytes.baseAddress, height: UInt(h), width: UInt(w), rowBytes: w*4)
                var dst = vImage_Buffer(data: target.baseAddress, height: UInt(h), width: UInt(w), rowBytes: w*3)
                guard vImageConvert_RGBA8888toRGB888(&src, &dst, 0) == kvImageNoError else { throw GNMError.image }
            }
        }

        let process = Process(), input = Pipe(), result = Pipe()
        process.executableURL = URL(fileURLWithPath: ServerManager.resolveBinaryPath())
        process.arguments = ["gnm-fit", GNMHead.folder.path, String(w), String(h)]
        process.standardInput = input
        process.standardOutput = result
        process.standardError = FileHandle.nullDevice
        let pipe = input.fileHandleForWriting
        _ = fcntl(pipe.fileDescriptor, F_SETNOSIGPIPE, 1)
        try process.run()
        defer { if process.isRunning { process.terminate() } }
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            try pipe.write(contentsOf: rgb)
            try pipe.close()
            let data = try result.fileHandleForReading.readToEnd() ?? Data()
            process.waitUntilExit()
            try Task.checkCancellation()
            guard process.terminationStatus == 0 else {
                throw GNMError.message("Could not fit \(url.lastPathComponent). Check the GNM pack and use a clear portrait of one person.")
            }
            return try GNMPortrait(data: data, source: source)
        } onCancel: {
            if process.isRunning { process.terminate() }
        }
    }
}
