import Foundation

/// A case-sensitive APFS volume (a sparse bundle the app mounts, hidden) for the guest's root filesystem.
/// A macOS volume folds case, so a Linux tree with two names that differ only in case collapses: ncurses'
/// `N/NCR260VT300WPP -> ../n/ncr260vt300wpp` became a symlink to itself and Hermes could not install (#1409).
enum CaseSensitiveVolume {
    struct Failure: Error, LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// Mount `bundle` at `mountPoint` (creating the bundle first) and return the mount point. A mount point
    /// that is already case-sensitive (mounted earlier, or a case-sensitive boot volume) is used as it is.
    @discardableResult
    static func ensureMounted(bundle: URL, mountPoint: URL) throws -> URL {
        let fm = FileManager.default
        try fm.createDirectory(at: mountPoint, withIntermediateDirectories: true)
        if isCaseSensitive(mountPoint) { return mountPoint }
        if !fm.fileExists(atPath: bundle.path) {
            // Sparse: the bundle holds only what the guest writes, up to the cap.
            try hdiutil(["create", "-quiet", "-size", "1t", "-type", "SPARSEBUNDLE", "-fs", "Case-sensitive APFS",
                         "-volname", "mlx-serve-sandbox", bundle.path])
        }
        try hdiutil(["attach", "-quiet", "-nobrowse", "-noautoopen", "-owners", "on",
                     "-mountpoint", mountPoint.path, bundle.path])
        guard isCaseSensitive(mountPoint) else {
            throw Failure(message: "the sandbox volume at \(mountPoint.path) mounted but is not case-sensitive")
        }
        return mountPoint
    }

    /// Unmount the volume at `mountPoint`, if one is mounted there.
    static func detach(_ mountPoint: URL) {
        guard isMountPoint(mountPoint) else { return }
        try? hdiutil(["detach", "-quiet", "-force", mountPoint.path])
    }

    /// Asks the file system each time: a URL's resource values are cached, and a mount changes the answer.
    static func isCaseSensitive(_ url: URL) -> Bool {
        pathconf(url.path, _PC_CASE_SENSITIVE) == 1
    }

    private static func isMountPoint(_ url: URL) -> Bool {
        var here = stat(), parent = stat()
        guard stat(url.path, &here) == 0, stat(url.deletingLastPathComponent().path, &parent) == 0 else { return false }
        return here.st_dev != parent.st_dev
    }

    private static func hdiutil(_ args: [String]) throws {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
        p.arguments = args
        let err = Pipe()
        p.standardError = err
        p.standardOutput = FileHandle.nullDevice
        try p.run()
        let data = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            let why = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw Failure(message: "hdiutil \(args.first ?? "") failed (\(p.terminationStatus)): \(why)")
        }
    }
}
