import Foundation

/// Opt-in end-to-end diagnostic for the agent sandbox: boots a real Linux guest
/// on Virtualization.framework, runs a handful of commands through the
/// persistent shell, checks output + exit codes, and exits the process. Invoked
/// from `MLXCoreEntryPoint` when `SANDBOX_SMOKE=1` (legacy alias CONTAIN_SMOKE=1).
/// Requires the running binary to be signed with the
/// `com.apple.security.virtualization` entitlement (app/build.sh does this;
/// plain `swift build` binaries can't create VMs).
///
/// Config via env (with dev defaults pointing at the sibling ../contain repo's
/// artifacts. Set SANDBOX_SMOKE_NO_NETWORK=1 to keep both guests offline):
///   SANDBOX_SMOKE_KERNEL — arm64 kernel Image (virtiofs-capable)
///   SANDBOX_SMOKE_ROOTFS — unpacked OCI rootfs dir (must contain /bin/sh)
///   SANDBOX_SMOKE_SHARE  — optional host dir to share at /workspace
///   SANDBOX_SMOKE_REAL_PROVISION=1 — exercise the REAL path (kernel fetch +
///                          anonymous OCI pull) instead of the local artifacts
enum SandboxSmoke {
    static func routedGuest(_ env: [String: String]) -> (network: Bool, realProvision: Bool)? {
        let network = env["SANDBOX_SMOKE_NO_NETWORK"] != "1"
        let realProvision = env["SANDBOX_SMOKE_REAL_PROVISION"] == "1"
            || env["CONTAIN_SMOKE_REAL_PROVISION"] == "1"
        guard network || !realProvision else { return nil }
        return (network, realProvision)
    }

    static func run() -> Never {
        let env = ProcessInfo.processInfo.environment
        let repo = "/Users/david/projects/agents/contain"
        let kernel = env["SANDBOX_SMOKE_KERNEL"] ?? env["CONTAIN_SMOKE_KERNEL"]
            ?? "\(repo)/zig-out/bin/artifacts/kernel-contain-arm64"
        let rootfs = env["SANDBOX_SMOKE_ROOTFS"] ?? env["CONTAIN_SMOKE_ROOTFS"]
            ?? "\(repo)/zig-out/bin/oci-rootfs"
        let share = env["SANDBOX_SMOKE_SHARE"] ?? env["CONTAIN_SMOKE_SHARE"]
        // The rootfs is demand-paged over virtiofs — RAM is workload headroom only.
        let ramGB = UInt64(env["SANDBOX_SMOKE_RAM_GB"].flatMap { UInt64($0) } ?? 1)

        func log(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

        guard let mode = routedGuest(env) else {
            log("[smoke] offline mode requires local artifacts. Unset the real provisioning flag.")
            exit(2)
        }

        guard !kernel.isEmpty, !rootfs.isEmpty else {
            log("[smoke] kernel and rootfs paths cannot be empty")
            exit(2)
        }

        log("[smoke] kernel=\(kernel)")
        log("[smoke] rootfs=\(rootfs)")
        if let share { log("[smoke] share=\(share)") }

        let guest = VzGuest()
        var cfg = VzGuest.Config(kernelPath: kernel, rootfsDir: rootfs)
        cfg.workspacePath = share
        cfg.guestWorkspacePath = "/workspace"
        cfg.workdir = share != nil ? "/workspace" : "/"

        // Pick the transport exactly like production: vsock when the kernel has
        // it AND we have a vz-agent to inject, else the legacy console shell.
        let agentBinary = AgentSandbox.agentBinaryPath()
        let kernelData = try? Data(contentsOf: URL(fileURLWithPath: kernel), options: .mappedIfSafe)
        cfg.transport = AgentSandbox.chooseTransport(kernelData: kernelData, agentBinary: agentBinary)
        cfg.agentBinaryPath = agentBinary
        log("[smoke] transport=\(cfg.transport) agent=\(agentBinary ?? "none")")
        cfg.ramBytes = ramGB * 1024 * 1024 * 1024

        do {
            log("[smoke] booting guest…")
            try guest.boot(cfg, readyTimeout: 45)
            log("[smoke] shell ready ✅")

            let checkTimeout = Double(env["SANDBOX_SMOKE_TIMEOUT"].flatMap { Double($0) } ?? 20)
            let dumpOnStall = env["SANDBOX_SMOKE_DUMP"] == "1"
            var ok = true
            func check(_ cmd: String, expectContains: String? = nil, expectExit: Int32 = 0) {
                do {
                    let r = try guest.exec(cmd, timeout: checkTimeout)
                    let out = r.output.trimmingCharacters(in: .whitespacesAndNewlines)
                    log("[smoke] $ \(cmd)\n\(out)\n  → exit=\(r.exitCode) timedOut=\(r.timedOut)")
                    if dumpOnStall && r.timedOut {
                        log("[smoke] ===== CONSOLE DUMP (first stall) =====")
                        log(guest.consoleSnapshot())
                        log("[smoke] ===== END CONSOLE DUMP =====")
                        guest.shutdown(); exit(2)
                    }
                    if let e = expectContains, !r.output.contains(e) {
                        log("[smoke]   ✗ expected output to contain \"\(e)\""); ok = false
                    }
                    if r.exitCode != expectExit {
                        log("[smoke]   ✗ expected exit \(expectExit), got \(r.exitCode)"); ok = false
                    }
                } catch {
                    log("[smoke]   ✗ exec threw: \(error)"); ok = false
                }
            }

            check("echo HELLO_FROM_SWIFT_$((6*7))", expectContains: "HELLO_FROM_SWIFT_42")
            check("uname -sm", expectContains: "Linux")
            check("sh -c 'exit 7'", expectExit: 7)                     // exit code plumbed
            check("X=hi; echo state_$X", expectContains: "state_hi")   // env within one command
            if cfg.transport == .legacyConsole {
                // Only the legacy persistent shell carries state between execs.
                // Under vsock each command is its own `sh -c` (matches the host
                // path), so this would deliberately NOT persist.
                check("echo persisted_$X", expectContains: "persisted_hi")
            }
            if share != nil {
                check("ls /workspace", expectExit: 0)                  // virtiofs share works
            }

            // Hot-mount: swap the `projects` share on the RUNNING guest and prove
            // a new /projects/<slug> subdir surfaces WITHOUT a reboot — the whole
            // point of per-chat folder mounting (live CLI sessions survive). Uses
            // a fresh temp dir with a marker file; the check mirrors production's
            // in-guest-remount fallback (still no VM reboot).
            let hotDir = (NSTemporaryDirectory() as NSString).appendingPathComponent("smoke-hot-\(getpid())")
            try? FileManager.default.createDirectory(atPath: hotDir, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: (hotDir as NSString).appendingPathComponent("MARKER"),
                                           contents: Data("hi".utf8))
            if guest.setProjectShares(["smoke-hot": hotDir]) {
                let live = (try? guest.exec("test -f /projects/smoke-hot/MARKER && echo LIVE", timeout: checkTimeout))?
                    .output.contains("LIVE") ?? false
                log("[smoke] hot-mount live-swap surfaced=\(live) (fallback = in-guest remount, no reboot)")
                check("test -f /projects/smoke-hot/MARKER && echo HOT_OK || (mount -t virtiofs projects /projects 2>/dev/null; test -f /projects/smoke-hot/MARKER && echo HOT_OK)",
                      expectContains: "HOT_OK")
            } else {
                log("[smoke]   ✗ setProjectShares returned false (projects device missing)"); ok = false
            }
            try? FileManager.default.removeItem(atPath: hotDir)

            guest.shutdown()

            // Phase 2: prove the real integration path — ShellHandler routes to
            // AgentSandbox when enabled, which boots + drives its own guest.
            if ok {
                log("[smoke] phase 2: ShellHandler → AgentSandbox routing…")
                // By default point the provisioner at the same local artifacts
                // (fast, no pull). Set SANDBOX_SMOKE_REAL_PROVISION=1 to exercise
                // the REAL path (kernel fetch + anonymous arm64 OCI pull).
                if !mode.realProvision {
                    guard setenv("SANDBOX_KERNEL", kernel, 1) == 0,
                          setenv("SANDBOX_ROOTFS", rootfs, 1) == 0 else {
                        log("[smoke] failed to select local guest artifacts")
                        exit(2)
                    }
                } else {
                    log("[smoke] (real provisioning: fetch kernel + pull \(Self.guestArchNote))")
                }
                let image = env["SANDBOX_SMOKE_IMAGE"] ?? env["CONTAIN_SMOKE_IMAGE"] ?? ServerOptions.SandboxConfig.baseImage
                AgentSandbox.shared.configure(enabled: true, baseImage: image, network: mode.network)
                let handler = ShellHandler(timeoutSeconds: 40)
                let routed = syncAwait {
                    (try? await handler.execute(
                        parameters: ["command": "echo ROUTED_$((3*4)); uname -s; pwd"],
                        workingDirectory: share)) ?? "<threw>"
                }
                log("[smoke] routed output:\n\(routed)")
                // Clean output (no timeout / escape garbage) proves the sentinel
                // round-trips: exact tokens on their own, no "[timed out]".
                if !routed.contains("ROUTED_12") || !routed.contains("Linux")
                    || routed.contains("timed out") {
                    log("[smoke]   ✗ routed command did not cleanly run in the sandbox"); ok = false
                } else {
                    log("[smoke]   ✓ routed command clean (sentinel round-trips)")
                }
                let projects = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                defer { try? FileManager.default.removeItem(at: projects) }
                for name in ["first", "second"] {
                    let folder = projects.appendingPathComponent(name)
                    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                    try Data(name.utf8).write(to: folder.appendingPathComponent("MARKER"))
                }
                for name in ["first", "second", "first"] {
                    let folder = projects.appendingPathComponent(name)
                    let output = syncAwait {
                        try? await handler.execute(parameters: ["command": "pwd; echo PROJECT_$(cat MARKER)"],
                                                   workingDirectory: folder.path)
                    }
                    guard output?.contains("PROJECT_\(name)") == true else {
                        throw AgentSandbox.SandboxError(message: "Wrong project for \(name): \(output ?? "no output")")
                    }
                }
                let missing = projects.appendingPathComponent("missing").path
                let rejected = syncAwait {
                    do {
                        _ = try await handler.execute(parameters: ["command": "pwd"], workingDirectory: missing)
                        return false
                    } catch { return error.localizedDescription.contains(missing) }
                }
                log("[smoke] project switch first → second → first passed, missing folder rejected=\(rejected)")
                if !rejected { ok = false }
                // Under real provisioning, verify the freshly-pulled image + config:
                // image ENV reaches the guest, and the agent toolchain is present.
                if mode.realProvision {
                    func probe(_ label: String, _ cmd: String, _ needle: String) {
                        let out = syncAwait {
                            (try? await handler.execute(parameters: ["command": cmd], workingDirectory: share)) ?? "<threw>"
                        }
                        // Reject timed-out output — a needle can otherwise match in
                        // the partial garbage of a stalled exec (false positive).
                        if out.contains(needle) && !out.contains("timed out") { log("[smoke]   ✓ \(label)") }
                        else { log("[smoke]   ✗ \(label) (got: \(out.trimmingCharacters(in: .whitespacesAndNewlines).prefix(80)))"); ok = false }
                    }
                    // Dockerfile ENV must reach the guest (image-config sidecar → init script).
                    probe("image ENV applied (PIP_BREAK_SYSTEM_PACKAGES)", "echo PBSP=${PIP_BREAK_SYSTEM_PACKAGES:-unset}", "PBSP=1")
                    // The agentic toolchain the image ships.
                    probe("node present", "node --version", "v")
                    probe("python3 present", "python3 --version", "Python 3")
                    probe("git present", "git --version", "git version")
                    probe("curl present", "curl --version", "curl")
                    // pip is unblocked (EXTERNALLY-MANAGED removed).
                    probe("pip unblocked (no EXTERNALLY-MANAGED)",
                          "ls /usr/lib/python3.*/EXTERNALLY-MANAGED 2>/dev/null || echo PIP_UNBLOCKED", "PIP_UNBLOCKED")
                }

                // Phase 3: runUserCommand + transcript (the transcript store
                // keeps recording; nothing renders it since 2026-09-02).
                log("[smoke] phase 3: Sandbox Terminal (runUserCommand + transcript)…")
                syncAwait { await AgentSandbox.shared.runUserCommand("echo USER_TERMINAL_$((8*8))") }
                // The transcript is published on the main queue; this smoke has no
                // running runloop, so pump it until the entry lands.
                var userHit = false, agentHit = false
                let deadline = Date().addingTimeInterval(3)
                while Date() < deadline {
                    RunLoop.main.run(until: Date().addingTimeInterval(0.1))
                    let entries = AgentSandbox.shared.transcript
                    userHit = entries.contains { $0.source == .user && $0.output.contains("USER_TERMINAL_64") }
                    agentHit = entries.contains { $0.source == .agent }
                    if userHit && agentHit { break }
                }
                log("[smoke] transcript: \(AgentSandbox.shared.transcript.count) entries; user-cmd recorded=\(userHit); agent-cmd recorded=\(agentHit)")
                for e in AgentSandbox.shared.transcript.suffix(4) {
                    let out = e.output.prefix(50).replacingOccurrences(of: "\n", with: "⏎")
                    log("[smoke]   entry src=\(e.source.rawValue) exit=\(e.exitCode.map(String.init) ?? "nil") timedOut=\(e.timedOut) out=[\(out)]")
                }
                if !userHit { log("[smoke]   ✗ user command not executed/recorded"); ok = false }
                if !agentHit { log("[smoke]   ✗ agent command not recorded in transcript"); ok = false }

                // Phase 4: networking + live port map (default-on; skip with
                // SANDBOX_SMOKE_NO_NETWORK=1 for isolated-mode runs).
                if mode.network {
                    log("[smoke] phase 4: guest networking + port map…")
                    // Outbound: kernel-DHCP'd eth0 + resolv.conf → HTTPS works.
                    let curl = syncAwait {
                        (try? await handler.execute(
                            parameters: ["command": "curl -sS -m 15 -o /dev/null -w NET_%{http_code} https://example.com || echo NET_FAIL"],
                            workingDirectory: share)) ?? "<threw>"
                    }
                    if curl.contains("NET_200") { log("[smoke]   ✓ outbound HTTPS from the guest") }
                    else { log("[smoke]   ✗ outbound network failed: \(curl.trimmingCharacters(in: .whitespacesAndNewlines).prefix(120))"); ok = false }

                    // Port map: start a server on a guest port, then fetch it from
                    // the HOST at localhost:<same port> (the forwarder mirrors it
                    // from the guest's /proc/net/tcp within ~1s snapshots).
                    let port = 8123
                    _ = syncAwait {
                        (try? await handler.execute(
                            parameters: ["command": "mkdir -p /tmp/smokeweb && echo PORTMAP_OK > /tmp/smokeweb/index.html && (cd /tmp/smokeweb && (python3 -m http.server \(port) >/tmp/smokeweb.log 2>&1 &)) && echo started"],
                            workingDirectory: share)) ?? "<threw>"
                    }
                    var mapped = false
                    let mapDeadline = Date().addingTimeInterval(15)
                    while Date() < mapDeadline && !mapped {
                        Thread.sleep(forTimeInterval: 0.5)
                        guard let url = URL(string: "http://127.0.0.1:\(port)/") else { break }
                        let body: String? = syncAwait {
                            guard let (data, _) = try? await URLSession.shared.data(from: url) else { return nil }
                            return String(decoding: data, as: UTF8.self)
                        }
                        if body?.contains("PORTMAP_OK") == true { mapped = true }
                    }
                    if mapped { log("[smoke]   ✓ guest :\(port) reachable at localhost:\(port)") }
                    else { log("[smoke]   ✗ port map: localhost:\(port) did not reach the guest server"); ok = false }

                    // `localhost` resolves to ::1 first in modern clients — the
                    // map must answer on BOTH loopback families, or IPv6-first
                    // resolvers see a refused connection (live 2026-07-02).
                    if mapped {
                        let v6Body: String? = syncAwait {
                            guard let url = URL(string: "http://[::1]:\(port)/"),
                                  let (data, _) = try? await URLSession.shared.data(from: url) else { return nil }
                            return String(decoding: data, as: UTF8.self)
                        }
                        if v6Body?.contains("PORTMAP_OK") == true { log("[smoke]   ✓ guest :\(port) reachable at [::1]:\(port)") }
                        else { log("[smoke]   ✗ port map: [::1]:\(port) did not reach the guest server"); ok = false }
                    }
                }

                // Phase 4b: ANSI sanitize — a real tty makes tools emit color +
                // cursor escapes; the recorded transcript must be clean text.
                log("[smoke] phase 4b: terminal control-sequence sanitize…")
                syncAwait { await AgentSandbox.shared.runUserCommand("printf '\\033[31mRED\\033[0m \\033[1mBOLD\\033[0m done\\n'") }
                var sane: Bool?
                let saneDeadline = Date().addingTimeInterval(3)
                while Date() < saneDeadline && sane == nil {
                    RunLoop.main.run(until: Date().addingTimeInterval(0.1))
                    if let e = AgentSandbox.shared.transcript.last(where: { $0.command.contains("printf") }) {
                        sane = e.output.contains("RED BOLD done") && !e.output.contains("\u{1B}") && !e.output.contains("[31m")
                    }
                }
                if sane == true { log("[smoke]   ✓ ANSI escapes stripped (clean transcript text)") }
                else { log("[smoke]   ✗ ANSI sanitize failed (escapes leaked into the transcript)"); ok = false }

                // Phase 5: the ssh transport (issue #89 follow-up) — dropbear
                // baked into the image, the dedicated loopback mirror, and a
                // real /usr/bin/ssh session end to end. SKIPs (does not fail)
                // when the image predates dropbear, so pre-ssh caches still
                // pass the rest of the smoke.
                if mode.network {
                    log("[smoke] phase 5: ssh into the guest…")
                    let hasDropbear = syncAwait { await AgentSandbox.shared.guestHasDropbear() }
                    if !hasDropbear {
                        log("[smoke]   SKIP: image ships no dropbear (pre-ssh image — re-pull to enable)")
                    } else {
                        // The mirror port publishes on the main queue at boot.
                        var sshPort: UInt16?
                        let portDeadline = Date().addingTimeInterval(10)
                        while Date() < portDeadline && sshPort == nil {
                            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
                            sshPort = AgentSandbox.shared.sshPort
                        }
                        if let port = sshPort {
                            log("[smoke]   ssh mirror localhost:\(port) → guest :22")
                            let out = hostSsh(port: port, command: "echo SSH_OK_$((5*5))", timeout: 60)
                            if out.contains("SSH_OK_25") { log("[smoke]   ✓ ssh session round-trips (key auth, no prompts)") }
                            else { log("[smoke]   ✗ ssh failed: \(out.trimmingCharacters(in: .whitespacesAndNewlines).prefix(200))"); ok = false }

                            // Optional: prove an agent CLI installs + runs in-guest
                            // (SANDBOX_SMOKE_AGENT=pi). First run downloads — slow,
                            // network-bound — hence opt-in.
                            if let agentId = env["SANDBOX_SMOKE_AGENT"],
                               let spec = SandboxAgentRegistry.all.first(where: { $0.id == agentId }) {
                                log("[smoke] phase 5b: \(spec.displayName) install + --version in-guest…")
                                let cmd = "export PATH=\"$PATH:/root/.local/bin\"; "
                                    + "if ! command -v \(spec.binaryName) >/dev/null 2>&1; then \(spec.installScript); fi; "
                                    + "\(spec.binaryName) --version"
                                let vout = hostSsh(port: port, command: cmd, timeout: 600)
                                let tail = vout.trimmingCharacters(in: .whitespacesAndNewlines)
                                    .split(separator: "\n").last.map(String.init) ?? ""
                                if !tail.isEmpty && !vout.contains("install failed") {
                                    log("[smoke]   ✓ \(spec.binaryName) --version → \(tail)")
                                } else {
                                    log("[smoke]   ✗ \(spec.displayName) install/version failed:\n\(vout.suffix(400))"); ok = false
                                }
                            }
                        } else {
                            log("[smoke]   ✗ ssh mirror port never published (guest network up?)"); ok = false
                        }
                    }
                }

                // VM row RAM readout: the guest's /proc/meminfo report must have
                // produced a published display string by now (@Published lands
                // on the main queue — pump it like the transcript check above).
                var memText: String?
                let memDeadline = Date().addingTimeInterval(5)
                while Date() < memDeadline && memText == nil {
                    RunLoop.main.run(until: Date().addingTimeInterval(0.1))
                    memText = AgentSandbox.shared.guestMemory?.label
                }
                if let memText { log("[smoke]   ✓ guest RAM readout: \(memText)") }
                else { log("[smoke]   ✗ guest RAM readout never arrived"); ok = false }

                AgentSandbox.shared.teardown()
            }

            if ok { log("[smoke] PASS ✅"); exit(0) }
            log("[smoke] ----- guest console dump -----")
            log(guest.consoleSnapshot())
            log("[smoke] ----- end console dump -----")
            guest.shutdown()
            log("[smoke] FAIL ❌"); exit(1)
        } catch {
            log("[smoke] ERROR: \(error)")
            log("[smoke] ----- guest console dump -----")
            log(guest.consoleSnapshot())
            log("[smoke] ----- end console dump -----")
            guest.shutdown()
            exit(1)
        }
    }

    static var guestArchNote: String {
        let img = ProcessInfo.processInfo.environment["SANDBOX_SMOKE_IMAGE"] ?? ServerOptions.SandboxConfig.baseImage
        return "\(img) (\(AgentSandbox.guestArch))"
    }

    /// One `/usr/bin/ssh` round-trip into the guest via the loopback mirror —
    /// exactly the invocation the embedded terminal uses (`SandboxSSH.sshArgs`)
    /// plus BatchMode so a broken key errors instead of prompting. Returns
    /// merged stdout+stderr.
    private static func hostSsh(port: UInt16, command: String, timeout: TimeInterval) -> String {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: SandboxSSH.sshExecutablePath)
        proc.arguments = ["-o", "BatchMode=yes"]
            + SandboxSSH.sshArgs(port: port,
                                 keyPath: SandboxSSH.privateKeyPath,
                                 knownHostsPath: SandboxSSH.knownHostsPath,
                                 remoteCommand: command)
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        // Drain incrementally: an install's output easily exceeds the 64 KB
        // pipe buffer, and a full pipe would deadlock the wait-for-exit loop.
        let buffer = NSMutableData()
        let bufferLock = NSLock()
        pipe.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            guard !d.isEmpty else { return }
            bufferLock.lock(); buffer.append(d); bufferLock.unlock()
        }
        defer { pipe.fileHandleForReading.readabilityHandler = nil }
        do { try proc.run() } catch { return "<spawn failed: \(error)>" }
        let deadline = Date().addingTimeInterval(timeout)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        if proc.isRunning { proc.terminate(); return "<ssh timed out after \(Int(timeout))s>" }
        Thread.sleep(forTimeInterval: 0.2) // let the last readability callback land
        bufferLock.lock(); defer { bufferLock.unlock() }
        return String(decoding: buffer as Data, as: UTF8.self)
    }

    /// Run an async op to completion from this synchronous entry point. The op
    /// resolves on a background thread (AgentSandbox dispatches off-main), so
    /// blocking this thread on the semaphore can't deadlock it.
    private static func syncAwait<T>(_ op: @escaping () async -> T) -> T {
        let sem = DispatchSemaphore(value: 0)
        var result: T!
        Task { result = await op(); sem.signal() }
        sem.wait()
        return result
    }
}
