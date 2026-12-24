import XCTest
@testable import MLXCore

/// Unit tests for `ServerOptions.toCLIArgs()` — the Settings UI relies on
/// this to translate user choices into the actual `mlx-serve` CLI invocation.
/// A wrong arg here would silently launch the server with the wrong config,
/// so we lock down the contract.
final class ServerOptionsTests: XCTestCase {
    func testSymmetricKvQuantReachesTheServerFlag() {
        var o = ServerOptions()
        o.kvQuant = .sym8
        let args = o.toCLIArgs()
        XCTAssertEqual(args.firstIndex(of: "--kv-quant").map { args[$0 + 1] }, "sym8gs16")
    }

    func testDefaultsProduceCanonicalArgs() {
        let opts = ServerOptions()
        let args = opts.toCLIArgs()

        // Always present.
        XCTAssertEqual(args.first, "--serve")
        XCTAssertTrue(contains(args, flag: "--port", value: "11234"))
        XCTAssertTrue(contains(args, flag: "--host", value: "127.0.0.1"))
        XCTAssertTrue(contains(args, flag: "--log-level", value: "info"))
        // Default `ctxSize == 0` means "Auto" — server picks the memory-bounded
        // safe ceiling at startup. The CLI flag is omitted entirely in that
        // case (the server's own `getEffectiveContextLength` runs).
        XCTAssertFalse(contains(args, flag: "--ctx-size"))

        // Spec-decode: PLD default-on.
        XCTAssertTrue(args.contains("--pld"))
        XCTAssertFalse(args.contains("--no-pld"))
        XCTAssertTrue(contains(args, flag: "--pld-draft-len", value: "5"))
        XCTAssertTrue(contains(args, flag: "--pld-key-len", value: "3"))

        // Off-by-default flags omit themselves.
        XCTAssertFalse(args.contains("--no-vision"))
        XCTAssertFalse(args.contains("--drafter"))
        XCTAssertFalse(contains(args, flag: "--timeout"))   // 300 = default, not emitted
    }

    /// SYNC GUARD (2026-06): every "emit-only-when-non-default" launch flag
    /// assumes a specific SERVER-side default. If the Swift default — or the
    /// emit guard — drifts from it, the flag is omitted and the server silently
    /// runs ITS default. That's exactly the prefix-cache-entries (1-vs-32, OOM)
    /// and llama-cache-entries (1-vs-4) surprises. For a fresh ServerOptions(),
    /// NONE of these flags may appear: the app default must equal the server
    /// default. The comments name the Zig source of truth — change both together.
    /// See CLAUDE.md "ServerOptions defaults must mirror the Zig server defaults".
    func testDefaultsMatchDocumentedServerDefaults() {
        let d = ServerOptions()
        // Each Swift default MUST equal the server default it mirrors. The
        // llama-cache-entries bug was a SILENT one: Swift defaulted to 1, the
        // server to 4, and the flag was omitted (1 != 1 is false), so the
        // server ran 4 while the UI showed 1 — an emit-check alone can't catch
        // that. These value assertions can; update both sides together.
        XCTAssertEqual(d.ctxSize, 0)                  // main.zig ctx_size
        XCTAssertEqual(d.requestTimeout, 300)         // main.zig timeout
        XCTAssertEqual(d.noVision, false)             // main.zig no_vision
        XCTAssertEqual(d.maxConcurrent, 1)            // server.zig max_concurrent
        XCTAssertEqual(d.aneSlots, 1)                 // main.zig ane_slots
        XCTAssertEqual(d.kvQuant, .off)               // server.zig kv-quant
        XCTAssertEqual(d.prefixCacheMem, "")          // server.zig prefix_cache_mem_bytes (auto)
        XCTAssertEqual(d.tokenizeCacheEntries, 4)     // server.zig tokenize_cache_entries
        XCTAssertEqual(d.llamaKvQuant, .off)          // server.zig llama_kv_quant
        XCTAssertEqual(d.llamaCacheEntries, 4)        // scheduler.zig LlamaSettings.seqs
        XCTAssertEqual(d.llamaMtpDrafts, 2)           // scheduler.zig LlamaSettings.mtp_drafts
        XCTAssertEqual(d.llamaUbatch, 0)              // scheduler.zig LlamaSettings.ubatch (libllama default)
        XCTAssertEqual(d.prefillChunk, 0)             // main.zig: no --prefill-chunk = machine-sized width
        XCTAssertEqual(d.skipMemPreflight, false)     // scheduler.zig skip_mem_preflight
        // Deliberate divergence from main.zig's metrics_enabled=false: the tray
        // reads /metrics.json for its throughput rows.
        XCTAssertEqual(d.enableMetrics, true)
        XCTAssertEqual(d.apiKey, "")                  // server.zig g_api_key (null = open)
        XCTAssertEqual(d.apiKeyStrict, false)         // server.zig g_api_key_strict
        XCTAssertEqual(d.enablePrefixCacheDisk, false) // server.zig prefix_cache_disk_bytes (0 = off)
        XCTAssertEqual(d.enableRecall, false)         // mlx.zig Flags.recall
        XCTAssertEqual(d.recallGiB, 0.0625)           // recall.zig cap_bytes (64 MiB)
        XCTAssertEqual(d.recallShared, false)         // mlx.zig Flags.recall_shared
        XCTAssertEqual(d.batchedDecode, true)         // main.zig no_batched_decode = false

        // Corollary: with defaults matching the server, a fresh launch omits
        // every match-default flag (each guard fires only on a real change).
        let args = d.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        for flag in ["--ctx-size", "--timeout", "--no-vision", "--max-concurrent",
                     "--no-batched-decode", "--recall", "--recall-gib", "--recall-shared",
                     "--kv-quant", "--prefix-cache-mem", "--tokenize-cache-entries",
                     "--llama-kv-quant", "--llama-cache-entries", "--skip-mem-preflight",
                     "--mlx-gguf", "--top-k", "--drafter"] {
            XCTAssertFalse(args.contains(flag),
                "\(flag) appeared at default — its Swift default or emit-guard drifted from the server")
        }
        // ALWAYS-emitted flags (authoritative from the app) MUST be present.
        XCTAssertTrue(args.contains("--prefix-cache-entries"))
        // The SSD tier is always emitted so it can't be silently on via a
        // server default; a fresh (toggle-off) launch emits `off`.
        XCTAssertTrue(contains(args, flag: "--prefix-cache-disk", value: "off"))
        // --metrics is ON by default here (the tray reads /metrics.json);
        // --api-key is emit-only-when-set.
        XCTAssertTrue(args.contains("--metrics"))
        XCTAssertFalse(args.contains("--api-key"))
        XCTAssertFalse(args.contains("--api-key-env"))
    }

    func testTheKeyNeverRidesTheServersArgv() {
        var o = ServerOptions()
        o.apiKey = "s3cret"; o.apiKeyStrict = true
        let args = o.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertFalse(args.contains { $0.contains("s3cret") }, "argv is in the world-readable process table")
        XCTAssertTrue(contains(args, flag: "--api-key-env", value: AgentConfigs.keyEnv))
        XCTAssertTrue(args.contains("--api-key-strict"))
    }

    /// 4096 was too low: a single thinking trace + agentic answer routinely
    /// tripped `finish_reason: "length"` and surfaced the truncation notice.
    /// The default per-turn output budget must be generous — the server still
    /// clamps it to the live context window, so a high value can't overflow.
    func testDefaultMaxTokensIsGenerous() {
        XCTAssertGreaterThanOrEqual(ServerOptions().defaultMaxTokens, 16384)
    }

    func testPLDOffUsesNoPldFlag() {
        var opts = ServerOptions()
        opts.enablePLD = false
        let args = opts.toCLIArgs()
        XCTAssertTrue(args.contains("--no-pld"))
        XCTAssertFalse(args.contains("--pld"))
    }

    func testCustomPortAndCtxSizeAreEmitted() {
        var opts = ServerOptions()
        opts.port = 8080
        opts.ctxSize = 65536
        let args = opts.toCLIArgs()
        XCTAssertTrue(contains(args, flag: "--port", value: "8080"))
        XCTAssertTrue(contains(args, flag: "--ctx-size", value: "65536"))
    }

    func testCtxSizeZeroOmitsFlag() {
        var opts = ServerOptions()
        opts.ctxSize = 0
        let args = opts.toCLIArgs()
        XCTAssertFalse(contains(args, flag: "--ctx-size"))
    }

    func testTriStateMaps() {
        XCTAssertNil(ServerOptions.TriState.auto.asOptionalBool)
        XCTAssertEqual(ServerOptions.TriState.on.asOptionalBool, true)
        XCTAssertEqual(ServerOptions.TriState.off.asOptionalBool, false)
    }

    func testRoundTripCodable() throws {
        var opts = ServerOptions()
        opts.port = 9999
        opts.defaultTemperature = 0.42
        opts.perRequestEnableDrafter = .off

        let data = try JSONEncoder().encode(opts)
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: data)
        XCTAssertEqual(opts, decoded)
    }

    /// The voice-clone clip is an app-side setting (voice mode reads it per
    /// utterance): it must round-trip, legacy blobs must decode to "no clone",
    /// and it must never touch the launch flags or the restart detector.
    func testVoiceClonePathRoundTripsLegacyDecodesEmpty() throws {
        var opts = ServerOptions()
        opts.voiceClonePath = "/Users/x/.mlx-serve/voice-clips/voice-clone.wav"
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: try JSONEncoder().encode(opts))
        XCTAssertEqual(decoded.voiceClonePath, opts.voiceClonePath)
        // A blob saved before the field existed decodes to the default (no clone).
        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertEqual(legacy.voiceClonePath, "")
        // NOT a server-launch flag: no CLI change, no restart prompt.
        XCTAssertEqual(opts.toCLIArgs(), ServerOptions().toCLIArgs())
        XCTAssertTrue(opts.serverLaunchEquals(ServerOptions()))
    }

    /// The sandbox image is PINNED (renamed ddalcu/agent-shell → …-mlxserve when
    /// ssh/dropbear was baked in). A settings blob carrying the old default kept
    /// upgraders on the pre-ssh image forever: stale-image dialog on every
    /// session, re-pull "does nothing" (it re-pulls the stored old ref), and
    /// factory reset doesn't help because the setting survives it. The stored
    /// value — legacy default or custom — must decode fine and be IGNORED.
    func testStoredBaseImageIsIgnoredImagePinned() throws {
        for blob in [#"{"baseImage": "ddalcu/agent-shell"}"#,
                     #"{"baseImage": "python:3.12-slim"}"#,
                     "{}"] {
            let cfg = try JSONDecoder().decode(
                ServerOptions.SandboxConfig.self, from: Data(blob.utf8))
            XCTAssertEqual(cfg, ServerOptions.SandboxConfig(), "blob: \(blob)")
        }
        XCTAssertEqual(ServerOptions.SandboxConfig.baseImage, "ddalcu/agent-shell-mlxserve",
                       "the pinned image is the ssh-enabled agent shell (containers/agent-shell-mlxserve)")
    }

    // MARK: - GGUF + common-engine flags

    func testLlamaKvQuantOmittedAtDefault() {
        let args = ServerOptions().toCLIArgs()
        XCTAssertFalse(args.contains("--llama-kv-quant"),
                      "default (.off) must NOT emit the flag so existing CLI invocations stay byte-identical")
    }

    func testLlamaKvQuantQ8EmitsFlag() {
        var opts = ServerOptions()
        opts.llamaKvQuant = .q8
        let args = opts.toCLIArgs()
        XCTAssertTrue(contains(args, flag: "--llama-kv-quant", value: "q8"))
    }

    func testLlamaKvQuantQ4EmitsFlag() {
        var opts = ServerOptions()
        opts.llamaKvQuant = .q4
        let args = opts.toCLIArgs()
        XCTAssertTrue(contains(args, flag: "--llama-kv-quant", value: "q4"))
    }

    func testLlamaCacheEntriesOmittedAtDefault() {
        // Default (4) MUST equal the server's `llama_cache_entries` default so
        // omitting the flag runs the same value — the prior Swift default of 1
        // silently ran the server's 4 (mismatch surprise).
        let args = ServerOptions().toCLIArgs()
        XCTAssertFalse(args.contains("--llama-cache-entries"))
        XCTAssertEqual(ServerOptions().llamaCacheEntries, 4,
                       "must mirror server.zig llama_cache_entries default")
    }

    func testLlamaCacheEntriesEmitsWhenChanged() {
        var opts = ServerOptions()
        opts.llamaCacheEntries = 1   // off the (4) default → must be emitted
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--llama-cache-entries", value: "1"))
        opts.llamaCacheEntries = 8
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--llama-cache-entries", value: "8"))
    }

    func testLlamaMtpDraftsAndUbatchEmitOnlyOffTheirDefaults() {
        let args = ServerOptions().toCLIArgs()
        XCTAssertFalse(args.contains("--llama-mtp-drafts"))
        XCTAssertFalse(args.contains("--llama-ubatch"))
        var opts = ServerOptions()
        opts.llamaMtpDrafts = 0   // off: the server must hear it, its default drafts
        opts.llamaUbatch = 2048
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--llama-mtp-drafts", value: "0"))
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--llama-ubatch", value: "2048"))
    }

    func testPrefillChunkEmitsOnlyAPositiveWidth() {
        XCTAssertFalse(ServerOptions().toCLIArgs().contains("--prefill-chunk"))
        var opts = ServerOptions()
        opts.prefillChunk = 16384
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--prefill-chunk", value: "16384"))
        XCTAssertFalse(opts.serverLaunchEquals(ServerOptions()), "a new width asks for a restart")
        opts.prefillChunk = -1   // a hand-edited settings file: automatic, never a bad flag
        XCTAssertFalse(opts.toCLIArgs().contains("--prefill-chunk"))
    }

    func testTokenizeCacheEntriesOmittedAtDefault() {
        let args = ServerOptions().toCLIArgs()
        XCTAssertFalse(args.contains("--tokenize-cache-entries"),
                      "default (4) must NOT emit — matches server-side default")
    }

    // MARK: - Prefix cache: RAM clamp + always-emit (16 GB OOM fix)

    private static let GiB: UInt64 = 1_073_741_824

    /// Regression: the app only emitted `--prefix-cache-entries` when the value
    /// differed from 1, but the SERVER default is 32 — so the flag was never
    /// sent and a 32-entry cache silently launched, filling 16 GB Macs. The
    /// flag must now ALWAYS be emitted so the server's 32 can't leak.
    /// An explicit "2GB" is a choice, not the default: it must reach the server, which
    /// otherwise sizes an unset budget to one session on long-context hybrid models.
    func testPrefixCacheMemExplicitValueIsSent() {
        var opts = ServerOptions()
        XCTAssertFalse(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--prefix-cache-mem"))
        opts.prefixCacheMem = "2GB"
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB),
                               flag: "--prefix-cache-mem", value: "2GB"))
    }

    func testPleGpuModes() throws {
        var opts = ServerOptions()
        XCTAssertFalse(opts.toCLIArgs(physicalMemoryBytes: 128 * Self.GiB).contains("--no-ple-gpu"))
        XCTAssertFalse(opts.toCLIArgs(physicalMemoryBytes: 128 * Self.GiB).contains("--ple-gpu"))
        for mode in PleGather.allCases {
            opts.pleGather = mode
            let args = opts.toCLIArgs(physicalMemoryBytes: 128 * Self.GiB)
            XCTAssertEqual(args.contains("--no-ple-gpu"), mode == .host)
            XCTAssertEqual(args.contains("--ple-gpu"), mode == .gpu)
            XCTAssertEqual(try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(opts)).pleGather, mode)
        }
    }

    /// Old blobs stored `pleGpu` as an opt-in Bool; both stored values meant "the default", which is now auto.
    func testPleGpuLegacyKeyDecodesToDefault() throws {
        for legacy in ["false", "true"] {
            let blob = Data("{\"pleGpu\":\(legacy)}".utf8)
            let opts = try JSONDecoder().decode(ServerOptions.self, from: blob)
            XCTAssertEqual(opts.pleGather, .auto)
            let previous = Data("{\"pleGpuHostRead\":\(legacy)}".utf8)
            XCTAssertEqual(try JSONDecoder().decode(ServerOptions.self, from: previous).pleGather, legacy == "true" ? .host : .auto)
        }
    }

    /// A blob saved while "2GB" was the default migrates to Auto once; a later "2GB" stays.
    func testLegacyPrefixCacheMemDefaultMigratesToAutoOnce() throws {
        let defaults = UserDefaults(suiteName: "PrefixCacheMemMigration.\(UUID().uuidString)")!
        var opts = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"prefixCacheMem":"2GB"}"#.utf8))
        opts.migrateLegacyPrefixCacheMem(defaults)
        XCTAssertFalse(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--prefix-cache-mem"))

        opts.prefixCacheMem = "2GB"
        opts.migrateLegacyPrefixCacheMem(defaults)
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB),
                               flag: "--prefix-cache-mem", value: "2GB"))
    }

    func testServerListensOnThisMacOnlyUnlessSomethingOpensIt() {
        var o = ServerOptions()
        func bound() -> String {
            let args = o.toCLIArgs()
            return args[args.firstIndex(of: "--host")! + 1]
        }
        o.host = "  "
        XCTAssertEqual(bound(), "127.0.0.1")
        o.apiKey = "secret"
        XCTAssertEqual(bound(), "127.0.0.1", "a key does not open the port")
        o.host = "0.0.0.0"
        XCTAssertEqual(bound(), "0.0.0.0")

        // Sharing models needs the network; a switch with nothing to share does not.
        o.host = "127.0.0.1"
        o.lanShareEnabled = true
        o.lanShareAll = false
        XCTAssertEqual(bound(), "127.0.0.1")
        o.lanSharedModels = ["org/model"]
        XCTAssertEqual(bound(), "0.0.0.0")
        o.host = "192.168.1.20"
        XCTAssertEqual(bound(), "192.168.1.20")
        o.host = "localhost"
        o.lanSharedModels = []
        o.lanShareAll = true
        XCTAssertEqual(bound(), "0.0.0.0")
        o.lanShareEnabled = false
        o.lanDiscoverEnabled = true
        XCTAssertEqual(bound(), "localhost")
    }

    /// Every launch saved the old default, so it moves to this Mac once; a later "0.0.0.0" stays.
    func testLegacyHostDefaultMovesToThisMacOnce() throws {
        let defaults = UserDefaults(suiteName: "HostDefaultMigration.\(UUID().uuidString)")!
        var opts = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"host":"0.0.0.0"}"#.utf8))
        opts.migrateLegacyHostDefault(defaults)
        XCTAssertEqual(opts.host, "127.0.0.1")

        opts.host = "0.0.0.0"
        opts.migrateLegacyHostDefault(defaults)
        XCTAssertEqual(opts.host, "0.0.0.0")

        var specific = ServerOptions()
        specific.host = "192.168.1.20"
        specific.migrateLegacyHostDefault(UserDefaults(suiteName: "HostDefaultMigration.\(UUID().uuidString)")!)
        XCTAssertEqual(specific.host, "192.168.1.20")
    }

    func testHighConcurrencySettingsSurviveReloadAndLaunch() throws {
        var opts = ServerOptions()
        opts.maxConcurrent = ServerOptions.concurrentRequestRange.upperBound
        opts.prefixCacheEntries = ServerOptions.prefixEntryRange.upperBound
        let saved = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(opts))
        let args = saved.toCLIArgs(physicalMemoryBytes: 256 * Self.GiB)
        XCTAssertTrue(contains(args, flag: "--max-concurrent", value: "64"))
        XCTAssertTrue(contains(args, flag: "--prefix-cache-entries", value: "64"))
        let small = saved.toCLIArgs(physicalMemoryBytes: 32 * Self.GiB)
        XCTAssertTrue(contains(small, flag: "--prefix-cache-entries", value: "8"))
    }

    func testPrefixCacheEntriesAlwaysEmitted() {
        let args = ServerOptions().toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertTrue(args.contains("--prefix-cache-entries"),
                      "must always emit so the server's default-32 never leaks through")
    }

    func testPrefixCacheEntriesClampedOnLowRAM() {
        var opts = ServerOptions()
        opts.prefixCacheEntries = 8
        // 16 GB Mac → capped to 1.
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 16 * Self.GiB),
                               flag: "--prefix-cache-entries", value: "1"))
        // 32 GB → capped to 8 (== request here, so unchanged).
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 32 * Self.GiB),
                               flag: "--prefix-cache-entries", value: "8"))
        // 64 GB → uncapped.
        opts.prefixCacheEntries = 16
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB),
                               flag: "--prefix-cache-entries", value: "16"))
    }

    func testRamCappedPrefixCacheEntriesTiers() {
        // ≤18 GB → 1
        XCTAssertEqual(ServerOptions.ramCappedPrefixCacheEntries(8, physicalMemoryBytes: 16 * Self.GiB), 1)
        XCTAssertEqual(ServerOptions.ramCappedPrefixCacheEntries(32, physicalMemoryBytes: 18 * Self.GiB), 1)
        // ≤36 GB → 8
        XCTAssertEqual(ServerOptions.ramCappedPrefixCacheEntries(32, physicalMemoryBytes: 32 * Self.GiB), 8)
        XCTAssertEqual(ServerOptions.ramCappedPrefixCacheEntries(4, physicalMemoryBytes: 32 * Self.GiB), 4,
                       "clamp is a ceiling, never raises a smaller request")
        // big RAM → uncapped
        XCTAssertEqual(ServerOptions.ramCappedPrefixCacheEntries(16, physicalMemoryBytes: 128 * Self.GiB), 16)
        // Entry count is a RAM-cache size; the separate hot-cache toggle owns disable.
        XCTAssertEqual(ServerOptions.ramCappedPrefixCacheEntries(0, physicalMemoryBytes: 16 * Self.GiB), 1)
    }

    func testHotPrefixCacheToggleOwnsDisableInsteadOfTheEntryCount() {
        var opts = ServerOptions()
        opts.prefixCacheEntries = 0
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 16 * Self.GiB),
                               flag: "--prefix-cache-entries", value: "1"))
        opts.hotPrefixCacheEnabled = false
        XCTAssertTrue(opts.toCLIArgs(physicalMemoryBytes: 16 * Self.GiB).contains("--no-prefix-cache-ram"))
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 16 * Self.GiB),
                               flag: "--prefix-cache-entries", value: "1"))
    }

    func testHotPrefixCacheCanBeDisabledWithoutDisablingSSD() {
        var opts = ServerOptions()
        opts.enablePrefixCacheDisk = true
        opts.hotPrefixCacheEnabled = false
        let args = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertTrue(args.contains("--no-prefix-cache-ram"))
        XCTAssertTrue(contains(args, flag: "--prefix-cache-entries", value: "8"))
        XCTAssertTrue(contains(args, flag: "--prefix-cache-disk", value: "10GB"))
    }

    func testHotPrefixCacheToggleIsMigrationSafeAndRequiresRestart() throws {
        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertTrue(legacy.hotPrefixCacheEnabled)
        let disabledBeforeToggle = try JSONDecoder().decode(
            ServerOptions.self, from: Data(#"{"prefixCacheEntries":0}"#.utf8))
        XCTAssertFalse(disabledBeforeToggle.hotPrefixCacheEnabled)
        let disabledWithDisk = try JSONDecoder().decode(
            ServerOptions.self, from: Data(#"{"prefixCacheEntries":0,"enablePrefixCacheDisk":true}"#.utf8))
        XCTAssertFalse(disabledWithDisk.enablePrefixCacheDisk)

        let base = ServerOptions()
        var changed = base
        changed.hotPrefixCacheEnabled = false
        XCTAssertFalse(base.serverLaunchEquals(changed))
    }

    func testTokenizeCacheEntriesEmitsWhenChanged() {
        var opts = ServerOptions()
        opts.tokenizeCacheEntries = 0
        var args = opts.toCLIArgs()
        XCTAssertTrue(contains(args, flag: "--tokenize-cache-entries", value: "0"))
        opts.tokenizeCacheEntries = 16
        args = opts.toCLIArgs()
        XCTAssertTrue(contains(args, flag: "--tokenize-cache-entries", value: "16"))
    }

    func testApiKeyStrictIsSentOnlyWithAKey() {
        var o = ServerOptions()
        o.apiKeyStrict = true
        XCTAssertFalse(o.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--api-key-strict"))
        XCTAssertFalse(o.apiKeyStrictActive)
        o.apiKey = "k"
        XCTAssertTrue(o.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--api-key-strict"))
        XCTAssertTrue(o.apiKeyStrictActive)
        o.apiKeyStrict = false
        XCTAssertFalse(o.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--api-key-strict"))
        var strict = o
        strict.apiKeyStrict = true
        XCTAssertFalse(o.serverLaunchEquals(strict))
        var keyless = ServerOptions()
        keyless.apiKeyStrict = true
        XCTAssertTrue(ServerOptions().serverLaunchEquals(keyless), "strict without a key changes no launch")
    }

    func testAllowedOriginsArePassedOnlyWhenSetAndPersist() throws {
        var o = ServerOptions()
        o.allowOrigins = "  "
        XCTAssertFalse(o.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--allow-origins"))
        o.allowOrigins = " app://obsidian.md, https://a.example "
        let args = o.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        let value = args.firstIndex(of: "--allow-origins").map { args[$0 + 1] }
        XCTAssertEqual(value, "app://obsidian.md, https://a.example")
        XCTAssertFalse(ServerOptions().serverLaunchEquals(o), "a new list needs a restart")
        let stored = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(o))
        XCTAssertEqual(stored.allowOrigins, o.allowOrigins)
    }

    func testServerLaunchEqualsCoversNewFields() {
        var a = ServerOptions()
        var b = ServerOptions()
        // Each new field flipping must trigger a restart.
        b.llamaKvQuant = .q4
        XCTAssertFalse(a.serverLaunchEquals(b))
        b = ServerOptions()
        b.llamaCacheEntries = 2   // off the default (4)
        XCTAssertFalse(a.serverLaunchEquals(b))
        b = ServerOptions()
        b.tokenizeCacheEntries = 0
        XCTAssertFalse(a.serverLaunchEquals(b))
        b = ServerOptions()
        b.idleEvictSecs = 900
        XCTAssertFalse(a.serverLaunchEquals(b))
        // Sanity: untouched defaults are equal.
        a = ServerOptions(); b = ServerOptions()
        XCTAssertTrue(a.serverLaunchEquals(b))
    }

    // MARK: - Log level

    func testLogLevelDefaultIsInfo() {
        let args = ServerOptions().toCLIArgs()
        XCTAssertTrue(contains(args, flag: "--log-level", value: "info"))
    }

    func testCustomLogLevelEmitsCLIFlag() {
        for lvl in ServerOptions.LogLevel.allCases {
            var opts = ServerOptions()
            opts.logLevel = lvl
            XCTAssertTrue(
                contains(opts.toCLIArgs(), flag: "--log-level", value: lvl.rawValue),
                "logLevel=\(lvl.rawValue) must emit --log-level \(lvl.rawValue)"
            )
        }
    }

    func testLogLevelChangeTriggersRestart() {
        var a = ServerOptions()
        var b = ServerOptions()
        b.logLevel = .debug
        XCTAssertFalse(a.serverLaunchEquals(b),
                       "Switching log level must require a server restart")
        a.logLevel = .debug
        XCTAssertTrue(a.serverLaunchEquals(b))
    }

    func testLogLevelHasHumanReadableLabel() {
        // The Settings picker shows these — empty labels would render blank rows.
        for lvl in ServerOptions.LogLevel.allCases {
            XCTAssertFalse(lvl.label.isEmpty,
                           "\(lvl.rawValue) needs a label for the Settings picker")
        }
    }

    // MARK: - Engine inference

    func testEngineFromArchitecture() {
        // The Settings UI hides MLX-only sections when engine != .mlx and
        // surfaces the GGUF section when engine == .llama. The PRIMARY
        // discriminator is `meta.engine` as the server reports it; the
        // `architecture` inference below is the legacy fallback for servers
        // that pre-date the field.
        var info = ModelInfo(name: "x", quantBits: 4, layers: 0,
                             hiddenSize: 0, vocabSize: 0,
                             contextLength: 0, modelMaxTokens: 0,
                             architecture: "gguf")
        XCTAssertEqual(info.engine, .llama)
        info.architecture = "deepseek_v4"
        XCTAssertEqual(info.engine, .mlx)
        info.architecture = "gemma4"
        XCTAssertEqual(info.engine, .mlx)
        info.architecture = "qwen3_5_moe"
        XCTAssertEqual(info.engine, .mlx)
        info.architecture = ""  // older server build that omits the field
        XCTAssertEqual(info.engine, .mlx, "empty arch must default to .mlx (the most common path)")
        // A GGUF on the MLX path is its own engine, and an MLX one for the
        // settings that key on the forward.
        info.engineName = "mlx-gguf"
        XCTAssertEqual(info.engine, .mlxGguf)
        XCTAssertTrue(info.engine.isMlxPath)
        XCTAssertFalse(ServerEngine.llama.isMlxPath)
    }

    func testEngineFromServerReport() {
        // `meta.engine` outranks the architecture inference.
        var info = ModelInfo(name: "ddalcu/DeepSeek-V4-Flash-MLX-Serve",
                             quantBits: 4, layers: 43,
                             hiddenSize: 4096, vocabSize: 129280,
                             contextLength: 0, modelMaxTokens: 0,
                             architecture: "deepseek_v4")
        info.engineName = "mlx"
        XCTAssertEqual(info.engine, .mlx, "native dsv4 must get the MLX Settings profile")
        // A removed engine (an older LAN peer's ds4) reads as unknown.
        info.engineName = "ds4"
        XCTAssertEqual(info.engine, .mlx)
        info.engineName = "llama"
        XCTAssertEqual(info.engine, .llama)
        // Unloaded GGUF stub: engine undetermined until load — treat as the
        // generic GGUF (llama) profile.
        info.engineName = "gguf"
        XCTAssertEqual(info.engine, .llama)
        // Unknown future value: fall back to the architecture inference
        // rather than guessing.
        info.engineName = "quantum"
        info.architecture = "gguf"
        XCTAssertEqual(info.engine, .llama)
    }

    // MARK: helpers

    private func contains(_ args: [String], flag: String, value: String? = nil) -> Bool {
        guard let i = args.firstIndex(of: flag) else { return false }
        guard let value else { return true }
        let next = i + 1
        return next < args.count && args[next] == value
    }
}

extension ServerOptionsTests {
    /// Generation profiles are hot-read rather than pinned into launch flags.
    func testSamplingDefaultsDoNotPinLaunchArgs() {
        var opts = ServerOptions()
        opts.defaultTemperature = 0.7
        opts.defaultTopP = 0.95
        opts.defaultTopK = 0
        let args = opts.toCLIArgs()
        XCTAssertFalse(args.contains("--temp"))
        XCTAssertFalse(args.contains("--top-p"))
        XCTAssertFalse(args.contains("--top-k"))

        opts.defaultTopK = 40
        XCTAssertFalse(opts.toCLIArgs().contains("--top-k"))
    }

    /// Generation settings apply to the next request without restarting.
    func testSamplingDefaultsDoNotAffectRestartDetection() {
        let base = ServerOptions()
        var changed = base
        changed.defaultTemperature = 0.42
        XCTAssertTrue(base.serverLaunchEquals(changed))
    }
}

extension ServerOptionsTests {
    /// CHARACTERIZATION GUARD for the migration-safe `init(from:)`: it decodes
    /// key-by-key with `decodeIfPresent`, so a field added to the struct + CodingKeys
    /// but FORGOTTEN in `init(from:)` would silently never load (decoded = default),
    /// with no compiler error. Setting EVERY field to a non-default and asserting a
    /// full round-trip catches exactly that — a forgotten key makes the decoded
    /// value differ from the encoded one.
    func testEveryFieldRoundTripsThroughCustomDecoder() throws {
        var o = ServerOptions()
        o.host = "127.0.0.1"
        o.port = 9999
        o.ctxSize = 65536
        o.noVision = true
        o.logLevel = .debug
        o.requestTimeout = 600
        o.enablePLD = false
        o.pldDraftLen = 7
        o.pldKeyLen = 4
        o.enableRecall = true
        o.recallGiB = 1
        o.recallShared = true
        o.maxConcurrent = 4
        o.batchedDecode = false
        o.aneSlots = 3
        o.kvQuant = .int8
        o.hotPrefixCacheEnabled = false
        o.prefixCacheEntries = 3   // off the default (8) so the round-trip moves it
        o.prefixCacheMem = "4GB"
        o.skipMemPreflight = true
        o.llamaKvQuant = .q8
        o.llamaCacheEntries = 2   // off the default (4) so the round-trip moves it
        o.llamaMtpDrafts = 4
        o.llamaUbatch = 1024
        o.prefillChunk = 2048
        o.tokenizeCacheEntries = 16
        o.idleEvictSecs = 1800
        o.defaultMaxTokens = 8192
        o.defaultTemperature = 0.42
        o.defaultTopP = 0.5
        o.defaultTopK = 40
        o.defaultRepeatPenalty = 1.2
        o.defaultPresencePenalty = 0.3
        o.defaultReasoningBudget = 2048
        o.defaultEnableThinking = true
        o.perRequestEnablePLD = .on
        o.perRequestEnableDrafter = .off
        o.telegram = .init(enabled: true, botToken: "1:abc", agentMode: true,
                           useMCP: true, enableThinking: true, allowedChatIds: [7, 8])
        o.sandbox = .init(enabled: true, network: false)
        o.toolsOnlyWhenAsked = true
        o.quitKeepsRunning = true
        o.restartOnCrash = true

        XCTAssertNotEqual(o, ServerOptions(), "sanity: every field moved off its default")
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: try JSONEncoder().encode(o))
        XCTAssertEqual(o, decoded, "a field missing from the custom init(from:) would revert to its default here")
    }

    func testSamplingMigrationKeepsNumericPrecision() {
        var opts = ServerOptions()
        opts.defaultTemperature = 0.8 - 0.1
        XCTAssertEqual(GenerationDefaults.legacy(opts).rules["temperature"]?.value, .number(opts.defaultTemperature))
    }
}

extension ServerOptionsTests {
    // MARK: - Skip-memory-preflight CLI flag
    //
    // The MLX loader's free-RAM pre-flight is now toggled by the
    // `--skip-mem-preflight` CLI flag (was the MLX_SERVE_SKIP_MEM_PREFLIGHT env
    // var) — same shape as every other launch knob, so it shows in --help, in
    // `ps`, and in the launch-command echo at the top of the server log.

    func testOsReserveAutoByDefaultAndOmitted() {
        XCTAssertNil(ServerOptions().osReserveGiB, "the OS memory reserve must stay automatic by default")
        XCTAssertFalse(ServerOptions().toCLIArgs().contains("--os-reserve-gib"),
                       "Auto must not emit the flag so the server keeps its automatic reserve")
    }

    func testOsReserveExplicitSizeEmitsItsGiB() throws {
        var opts = ServerOptions()
        for gib in [0, 2, 12] {
            opts.osReserveGiB = gib
            XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--os-reserve-gib", value: "\(gib)"))
            XCTAssertEqual(try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(opts)).osReserveGiB, gib)
        }
    }

    func testLegacyOsMemoryReserveSwitchMigrates() throws {
        let on = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"osMemoryReserve": true}"#.utf8))
        XCTAssertNil(on.osReserveGiB)
        let off = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"osMemoryReserve": false}"#.utf8))
        XCTAssertEqual(off.osReserveGiB, 0)
        let newWins = try JSONDecoder().decode(ServerOptions.self,
                                               from: Data(#"{"osMemoryReserve": false, "osReserveGiB": 3}"#.utf8))
        XCTAssertEqual(newWins.osReserveGiB, 3)
    }

    func testAutoOsReserveMatchesTheServer() {
        let gib: UInt64 = 1 << 30
        XCTAssertEqual(ServerOptions.autoOsReserveGiB(physicalMemoryBytes: 8 * gib), 2)
        XCTAssertEqual(ServerOptions.autoOsReserveGiB(physicalMemoryBytes: 16 * gib), 2)
        XCTAssertEqual(ServerOptions.autoOsReserveGiB(physicalMemoryBytes: 36 * gib), 4.5)
        XCTAssertEqual(ServerOptions.autoOsReserveGiB(physicalMemoryBytes: 48 * gib), 6)
        XCTAssertEqual(ServerOptions.autoOsReserveGiB(physicalMemoryBytes: 128 * gib), 8)
    }

    func testSkipMemPreflightDefaultsOff() {
        XCTAssertFalse(ServerOptions().skipMemPreflight,
                       "the safety check must stay on by default")
    }

    func testSkipMemPreflightOmittedByDefault() {
        XCTAssertFalse(ServerOptions().toCLIArgs().contains("--skip-mem-preflight"),
                       "default (off) must not emit the flag so the pre-flight runs")
    }

    func testSkipMemPreflightEmitsFlagWhenOn() {
        var opts = ServerOptions()
        opts.skipMemPreflight = true
        XCTAssertTrue(opts.toCLIArgs().contains("--skip-mem-preflight"))
    }

    /// It used to be an env var; the clean break makes it a normal CLI flag.
    func testSkipMemPreflightTakesNoValueArg() {
        var opts = ServerOptions()
        opts.skipMemPreflight = true
        let args = opts.toCLIArgs()
        guard let i = args.firstIndex(of: "--skip-mem-preflight") else {
            return XCTFail("flag missing")
        }
        // It's a bare boolean flag — the next token must be another flag (or end),
        // never a value the server would mis-parse as a model path etc.
        if i + 1 < args.count {
            XCTAssertTrue(args[i + 1].hasPrefix("--"),
                          "boolean flag must not be followed by a value token")
        }
    }

    func testSkipMemPreflightChangeTriggersRestart() {
        var a = ServerOptions()
        var b = ServerOptions()
        b.skipMemPreflight = true
        XCTAssertFalse(a.serverLaunchEquals(b),
                       "toggling the memory pre-flight must require a server restart")
        a.skipMemPreflight = true
        XCTAssertTrue(a.serverLaunchEquals(b))
    }
}

extension ServerOptionsTests {
    func testMlxGgufIsOptIn() {
        // Mirrors main.zig `mlx_gguf_enabled = false`: the experimental engine
        // never claims a GGUF unless the user turned it on.
        XCTAssertFalse(ServerOptions().mlxGguf)
        XCTAssertFalse(ServerOptions().toCLIArgs().contains("--mlx-gguf"))
        var opts = ServerOptions()
        opts.mlxGguf = true
        XCTAssertTrue(opts.toCLIArgs().contains("--mlx-gguf"))
    }

    func testSplashDefaultsOnAndEmitsNoSplashWhenOff() throws {
        // Mirrors main.zig `launch().splash = true`: default omits the flag; turning off emits `--no-splash`.
        XCTAssertTrue(ServerOptions().enableSplash)
        XCTAssertFalse(ServerOptions().toCLIArgs().contains("--no-splash"))
        var opts = ServerOptions()
        opts.enableSplash = false
        XCTAssertTrue(opts.toCLIArgs().contains("--no-splash"))
        let data = try JSONEncoder().encode(opts)
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: data)
        XCTAssertFalse(decoded.enableSplash)

        let info = ModelInfo(name: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", quantBits: 4, layers: 40,
                             hiddenSize: 2048, vocabSize: 248320, contextLength: 1048576,
                             modelMaxTokens: 1048576, engineName: "splash")
        XCTAssertEqual(info.engine, .splash)
        XCTAssertEqual(info.engineBadge, "Splash")
        XCTAssertFalse(ServerEngine.splash.isMlxPath)
    }

    func testAStaleSsdStreamingKeyStillDecodes() throws {
        // A settings file saved while the ds4 engine shipped carries the key; it must not fail the load.
        let json = #"{"ssdStreaming": true, "mlxGguf": true}"#.data(using: .utf8)!
        let o = try JSONDecoder().decode(ServerOptions.self, from: json)
        XCTAssertTrue(o.mlxGguf)
        XCTAssertFalse(o.toCLIArgs().contains("--ssd-streaming"))
    }

    // ── Tool-call auto-correct (--no-tool-autocorrect) ──
    func testToolAutocorrectDefaultsOn() {
        // Mirrors the server's `g_tool_autocorrect: bool = true` (defaults-mirror gotcha).
        XCTAssertTrue(ServerOptions().toolAutocorrect,
                      "tool-call auto-correct must default ON, matching the server")
    }

    func testToolAutocorrectOmittedByDefault() {
        XCTAssertFalse(ServerOptions().toCLIArgs().contains("--no-tool-autocorrect"),
                       "default (on) must not emit the disable flag")
    }

    func testToolAutocorrectEmitsFlagWhenOff() {
        var opts = ServerOptions()
        opts.toolAutocorrect = false
        let args = opts.toCLIArgs()
        XCTAssertTrue(args.contains("--no-tool-autocorrect"),
                      "disabling must emit --no-tool-autocorrect")
        // Bare boolean flag — nothing a value token could be mis-parsed from.
        if let i = args.firstIndex(of: "--no-tool-autocorrect"), i + 1 < args.count {
            XCTAssertTrue(args[i + 1].hasPrefix("--"),
                          "boolean flag must not be followed by a value token")
        }
    }

    func testToolAutocorrectChangeTriggersRestart() {
        var a = ServerOptions()
        var b = ServerOptions()
        b.toolAutocorrect = false
        XCTAssertFalse(a.serverLaunchEquals(b),
                       "toggling tool-call auto-correct must require a server restart")
        a.toolAutocorrect = false
        XCTAssertTrue(a.serverLaunchEquals(b))
    }

    func testToolAutocorrectHasSettingsMetadata() {
        guard let field = ServerOptions.serverFlagFields["toolAutocorrect"] else {
            return XCTFail("toolAutocorrect metadata missing — the Settings toggle would silently disappear")
        }
        XCTAssertFalse(field.title.isEmpty)
        XCTAssertFalse(field.explainer.isEmpty)
        XCTAssertTrue(field.needsRestart, "--no-tool-autocorrect is a launch flag — must flag a restart")
    }

    func testToolAutocorrectRoundTripsLegacyDecodesOn() throws {
        // A blob saved before this field must decode with auto-correct ON (the
        // decodeIfPresent + default-seed migration), never silently OFF.
        let legacy = "{\"host\":\"127.0.0.1\",\"port\":11234}"
        let opts = try JSONDecoder().decode(ServerOptions.self, from: Data(legacy.utf8))
        XCTAssertTrue(opts.toolAutocorrect, "legacy blob must decode auto-correct ON")
        // Round-trip preserves an explicit off.
        var off = ServerOptions()
        off.toolAutocorrect = false
        let data = try JSONEncoder().encode(off)
        let back = try JSONDecoder().decode(ServerOptions.self, from: data)
        XCTAssertFalse(back.toolAutocorrect)
    }

    // ── Server log file (--log-file) ──
    func testLogToFileDefaultsOnAndOmitsFlag() {
        // Mirrors the server: the file sink is ON for all serving paths
        // (~/.mlx-serve/logs/mlx-serve-<port>.log), so a default launch stays
        // flag-free (defaults-mirror gotcha).
        let d = ServerOptions()
        XCTAssertTrue(d.logToFile, "file logging must default ON, matching the server")
        XCTAssertFalse(d.toCLIArgs().contains("--log-file"),
                       "default (on) must not emit --log-file")
    }

    func testLogToFileOffEmitsLogFileOff() {
        var opts = ServerOptions()
        opts.logToFile = false
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--log-file", value: "off"),
                      "disabling must emit --log-file off")
    }

    func testLogToFileToggleTriggersRestart() {
        var a = ServerOptions()
        var b = ServerOptions()
        b.logToFile = false
        XCTAssertFalse(a.serverLaunchEquals(b),
                       "toggling file logging must require a server restart")
        a.logToFile = false
        XCTAssertTrue(a.serverLaunchEquals(b))
    }

    func testLogToFileHasSettingsMetadata() {
        guard let field = ServerOptions.serverFlagFields["logToFile"] else {
            return XCTFail("logToFile metadata missing — the Settings toggle would silently disappear")
        }
        XCTAssertFalse(field.title.isEmpty)
        XCTAssertFalse(field.explainer.isEmpty)
        XCTAssertTrue(field.needsRestart, "--log-file is a launch flag — must flag a restart")
    }

    func testLogToFileRoundTripsLegacyDecodesOn() throws {
        // A blob saved before this field must decode with file logging ON.
        let legacy = "{\"host\":\"127.0.0.1\",\"port\":11234}"
        let opts = try JSONDecoder().decode(ServerOptions.self, from: Data(legacy.utf8))
        XCTAssertTrue(opts.logToFile, "legacy blob must decode file logging ON")
        // Round-trip preserves an explicit off.
        var off = ServerOptions()
        off.logToFile = false
        let data = try JSONEncoder().encode(off)
        let back = try JSONDecoder().decode(ServerOptions.self, from: data)
        XCTAssertFalse(back.logToFile)
    }
}

extension ServerOptionsTests {
    // MARK: - Agent sandbox (contain) — app-side setting, NOT a server-launch flag
    //
    // The sandbox routes the agent's shell commands into an isolated Linux guest
    // (the embedded `contain` library) instead of running them on host macOS. It
    // lives on the app side (the tool executor reads it), so — like `telegram` —
    // it must never reach the server CLI or trip the restart banner.

    func testSandboxDefaultsOff() {
        let s = ServerOptions().sandbox
        XCTAssertFalse(s.enabled, "the sandbox must be opt-in (off by default)")
        XCTAssertEqual(ServerOptions.SandboxConfig.baseImage, "ddalcu/agent-shell-mlxserve",
                       "pinned base image must be arm64 — the HVF guest can't run an amd64-only image")
    }

    func testSandboxIsNotAServerLaunchFlag() {
        var opts = ServerOptions()
        opts.sandbox.enabled = true
        XCTAssertTrue(ServerOptions().serverLaunchEquals(opts),
                      "toggling the sandbox is app-side — it must not require a server restart")
        let args = opts.toCLIArgs()
        XCTAssertFalse(args.contains { $0.contains("sandbox") || $0.contains("contain") },
                       "the sandbox setting must never reach the server CLI")
    }

    func testSandboxLegacyBlobDecodesToDefaults() throws {
        // A config.json written before the sandbox field existed must decode with
        // sandbox defaulted (off), never throw and reset the user's whole config.
        let legacy = #"{"host":"0.0.0.0","port":11234}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: legacy)
        XCTAssertFalse(decoded.sandbox.enabled)
    }

    func testSandboxNetworkDefaultsOnAndDecodesLegacyBlobs() throws {
        // Network + live port mapping is the useful default for an agent that
        // builds and runs servers; the toggle exists to opt back into isolation.
        XCTAssertTrue(ServerOptions.SandboxConfig().network)
        // A blob written before the field existed must default it, not throw.
        let legacy = #"{"sandbox":{"enabled":true,"baseImage":"alpine"}}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: legacy)
        XCTAssertTrue(decoded.sandbox.network)
        // And a stored `false` must round-trip.
        var o = ServerOptions()
        o.sandbox.network = false
        let rt = try JSONDecoder().decode(ServerOptions.self, from: try JSONEncoder().encode(o))
        XCTAssertFalse(rt.sandbox.network)
    }

    func testSandboxRoundTripsThroughDecoder() throws {
        var o = ServerOptions()
        o.sandbox = .init(enabled: true, network: false)
        let decoded = try JSONDecoder().decode(ServerOptions.self, from: try JSONEncoder().encode(o))
        XCTAssertEqual(decoded.sandbox, o.sandbox,
                       "a field missing from SandboxConfig.init(from:) would revert to its default here")
    }

    func testSandboxResetToDefaultsClearsIt() {
        // Settings' "Reset to Defaults" assigns ServerOptions(); the sandbox must
        // come back off with the default image.
        var o = ServerOptions()
        o.sandbox = .init(enabled: true)
        o = ServerOptions()
        XCTAssertFalse(o.sandbox.enabled)
    }

    // MARK: - Speed/memory trade-off options must state BOTH sides

    /// Users flip options wanting maximum performance; an explainer that sells
    /// only the RAM win reads as a free upgrade. KV-cache quantization costs
    /// measurable decode speed (dequantize on every step, growing with context
    /// depth — ~10% on Gemma 4 E4B at 2–4K, live-measured 2026-07-10), so its
    /// explainer must say so and steer plenty-of-RAM users to leave it off.
    func testKVQuantExplainersStateTheDecodeCostNotJustTheRAMWin() throws {
        for key in ["kvQuant", "llamaKvQuant"] {
            let field = try XCTUnwrap(ServerOptions.serverFlagFields[key], key)
            let text = field.explainer.lowercased()
            XCTAssertTrue(text.contains("slower") || text.contains("decode speed"),
                          "\(key) explainer must state the decode cost: \(field.explainer)")
            XCTAssertTrue(text.contains("leave") && text.contains("off"),
                          "\(key) explainer must steer plenty-of-RAM users to leave it off")
        }
    }

    /// The voice wake phrase is an app-side setting (like the voice-clone
    /// fields): defaults to "hey loki", survives a legacy config blob that
    /// predates the field, and round-trips a custom value.
    func testWakePhraseDefaultsAndDecodesTolerantly() throws {
        XCTAssertEqual(ServerOptions().wakePhrase, "hey loki")

        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertEqual(legacy.wakePhrase, "hey loki")

        var o = ServerOptions()
        o.wakePhrase = "hey jarvis"
        let back = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(o))
        XCTAssertEqual(back.wakePhrase, "hey jarvis")
    }

    func testVoiceSilenceTimeoutSurvivesSettingsRoundTrip() throws {
        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertEqual(legacy.voiceSilenceTimeout, 1.1)
        var options = legacy
        options.voiceSilenceTimeout = 2.5
        let saved = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(options))
        XCTAssertEqual(saved.voiceSilenceTimeout, 2.5)
        XCTAssertEqual(saved.transcriptAutoStopMinutes, 10)
        XCTAssertTrue(legacy.serverLaunchEquals(saved))
    }

    func testVoiceSilenceTimeoutStaysWithinSliderRange() throws {
        for (input, expected) in [(0, 0.5), (60, 5.0)] {
            let data = Data(#"{"voiceSilenceTimeout":\#(input)}"#.utf8)
            XCTAssertEqual(try JSONDecoder().decode(ServerOptions.self, from: data).voiceSilenceTimeout, expected)
        }
    }

    func testThinkingSoundDefaultsDecodesTolerantlyAndNeedsNoRestart() throws {
        let defaults = ServerOptions()
        XCTAssertTrue(defaults.thinkingSound)

        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertTrue(legacy.thinkingSound)

        var muted = defaults
        muted.thinkingSound = false
        let back = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(muted))
        XCTAssertFalse(back.thinkingSound)
        XCTAssertTrue(defaults.serverLaunchEquals(muted))
        XCTAssertEqual(muted.toCLIArgs(), defaults.toCLIArgs())
    }

    // MARK: - LAN sharing flags

    /// Everything LAN defaults OFF: a default launch must stay flag-free
    /// (mirrors the server, where sharing/discovery only exist when asked).
    func testLanFlagsOmittedByDefault() {
        let args = ServerOptions().toCLIArgs()
        XCTAssertFalse(contains(args, flag: "--lan-share"))
        XCTAssertFalse(args.contains("--lan-discover"))
        XCTAssertFalse(contains(args, flag: "--lan-name"))
    }

    func testLanShareAllEmitsAll() {
        var o = ServerOptions()
        o.lanShareEnabled = true
        XCTAssertTrue(contains(o.toCLIArgs(), flag: "--lan-share", value: "all"))
    }

    func testLanShareSelectedEmitsCsv() {
        var o = ServerOptions()
        o.lanShareEnabled = true
        o.lanShareAll = false
        o.lanSharedModels = ["gemma-4-e4b-it-4bit", "qwen3.6-27b"]
        XCTAssertTrue(contains(o.toCLIArgs(), flag: "--lan-share",
                               value: "gemma-4-e4b-it-4bit,qwen3.6-27b"))
    }

    /// Share ON with nothing picked shares nothing — the flag is omitted
    /// entirely (the server treats an empty set as sharing disabled anyway).
    func testLanShareNothingSelectedOmitsFlag() {
        var o = ServerOptions()
        o.lanShareEnabled = true
        o.lanShareAll = false
        o.lanSharedModels = []
        XCTAssertFalse(contains(o.toCLIArgs(), flag: "--lan-share"))
    }

    func testLanDiscoverAndNameEmission() {
        var o = ServerOptions()
        o.lanName = "Studio"
        // A name with LAN fully off is dead config — never emitted.
        XCTAssertFalse(contains(o.toCLIArgs(), flag: "--lan-name"))
        o.lanDiscoverEnabled = true
        let args = o.toCLIArgs()
        XCTAssertTrue(args.contains("--lan-discover"))
        XCTAssertTrue(contains(args, flag: "--lan-name", value: "Studio"))
    }

    /// LAN fields are server-launch flags — editing any of them must trip
    /// the restart banner.
    func testLanTogglesTriggerRestart() {
        let base = ServerOptions()
        for mutate in [
            { (o: inout ServerOptions) in o.lanShareEnabled = true },
            { (o: inout ServerOptions) in o.lanShareAll = false },
            { (o: inout ServerOptions) in o.lanSharedModels = ["m"] },
            { (o: inout ServerOptions) in o.lanDiscoverEnabled = true },
            { (o: inout ServerOptions) in o.lanName = "Studio" },
        ] {
            var edited = base
            mutate(&edited)
            XCTAssertFalse(base.serverLaunchEquals(edited))
        }
    }

    /// Migration safety: a stored blob that predates the LAN fields decodes
    /// with everything off, and a custom config round-trips.
    func testLanFieldsDecodeTolerantlyAndRoundTrip() throws {
        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertFalse(legacy.lanShareEnabled)
        XCTAssertTrue(legacy.lanShareAll)
        XCTAssertFalse(legacy.lanDiscoverEnabled)

        var o = ServerOptions()
        o.lanShareEnabled = true
        o.lanShareAll = false
        o.lanSharedModels = ["a", "b"]
        o.lanDiscoverEnabled = true
        o.lanName = "Studio"
        let back = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(o))
        XCTAssertEqual(back, o)
    }

    /// Decode attention requant is TRI-STATE (`decodeAttnQuantChoice`): the
    /// server distinguishes the flag's silent default (laguna requant on,
    /// dsv4 comp_in dense) from an EXPLICIT `--decode-attn-quant` (which
    /// also opts dsv4's characterization-gated comp_in requant in), so the
    /// app must too — a plain Bool can't tell "not decided" from "switched
    /// on" (the drafterOptOut class). nil emits nothing, true emits the
    /// positive flag, false emits `--no-decode-attn-quant`.
    func testDecodeAttnQuantTriStateEmitsExplicitChoicesOnly() throws {
        var opts = ServerOptions()
        XCTAssertNil(opts.decodeAttnQuantChoice)  // undecided = server default
        XCTAssertFalse(opts.toCLIArgs().contains("--decode-attn-quant"))
        XCTAssertFalse(opts.toCLIArgs().contains("--no-decode-attn-quant"))

        opts.decodeAttnQuantChoice = false
        XCTAssertTrue(opts.toCLIArgs().contains("--no-decode-attn-quant"))
        XCTAssertFalse(opts.toCLIArgs().contains("--decode-attn-quant"))

        opts.decodeAttnQuantChoice = true
        XCTAssertTrue(opts.toCLIArgs().contains("--decode-attn-quant"))
        XCTAssertFalse(opts.toCLIArgs().contains("--no-decode-attn-quant"))

        // explicit choices round-trip through the NEW storage key
        let back = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(opts))
        XCTAssertEqual(back.decodeAttnQuantChoice, true)
    }

    /// Legacy blobs always stored `decodeAttnQuant` (synthesized encode wrote
    /// the default for every user who saved settings once), so a stored TRUE
    /// is indistinguishable from "never touched" and must decode to nil —
    /// never to an explicit opt-in that would silently enable dsv4's lossy
    /// comp_in requant behind the user. A stored FALSE was a real choice and
    /// survives as explicit off.
    func testLegacyDecodeAttnQuantBlobMigratesWithoutInventingAnOptIn() throws {
        let ambiguous = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"decodeAttnQuant": true}"#.utf8))
        XCTAssertNil(ambiguous.decodeAttnQuantChoice)
        let explicitOff = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"decodeAttnQuant": false}"#.utf8))
        XCTAssertEqual(explicitOff.decodeAttnQuantChoice, false)
        let empty = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertNil(empty.decodeAttnQuantChoice)
    }

    func testAneSlotsAreEmittedOnlyAboveOne() {
        var opts = ServerOptions()
        XCTAssertFalse(opts.toCLIArgs().contains("--ane-slots"))
        opts.aneSlots = 2
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--ane-slots", value: "2"))
    }

    /// The registry's residency cap was reachable only from a hand-launched
    /// server: the app emitted no `--max-resident-mem` and has no extra-args
    /// passthrough, so every GUI launch ran the auto cap (80% of the wired
    /// limit) and a model the auto cap refuses was unloadable at any setting.
    /// `--skip-mem-preflight` does not help — the registry gate runs first.
    func testMaxResidentMemIsEmittedWhenSetAndOmittedOtherwise() {
        var opts = ServerOptions()
        XCTAssertEqual(opts.maxResidentMemGB, 0)  // 0 = Auto (the server's own cap)
        XCTAssertFalse(opts.toCLIArgs().contains("--max-resident-mem"))

        opts.maxResidentMemGB = 48
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--max-resident-mem", value: "48GB"))
    }

    /// The slider's snap points. `main.zig` EXITS on a value it cannot parse,
    /// which is why this is a number picked off a ladder rather than typed
    /// text — there is no unparseable value to guard against. The ladder must
    /// always offer Auto, and must not offer a cap the machine cannot back.
    func testResidentMemPresetsAlwaysOfferAutoAndNeverExceedRAM() {
        for gb in [8, 16, 36, 48, 64, 128, 512] {
            let presets = ServerOptions.residentMemPresets(physicalMemoryBytes: UInt64(gb) * Self.GiB)
            XCTAssertEqual(presets.first, 0, "\(gb) GB Mac: Auto must be reachable")
            XCTAssertEqual(presets, presets.sorted(), "\(gb) GB Mac: snap points must ascend")
            XCTAssertFalse(presets.contains { $0 > gb },
                           "\(gb) GB Mac: offers a cap above physical RAM \(presets)")
            XCTAssertGreaterThan(presets.count, 1, "\(gb) GB Mac: Auto is the only choice")
        }
        // Unknown RAM must still produce a usable ladder, not just [Auto].
        XCTAssertGreaterThan(ServerOptions.residentMemPresets(physicalMemoryBytes: 0).count, 1)
        // A 256 GB Mac holding a 208 GB model needs a step that refuses a second model beside it.
        XCTAssertTrue(ServerOptions.residentMemPresets(physicalMemoryBytes: 256 * Self.GiB).contains(224))
    }

    /// Bar: the flag reaches the server when set, and 0 emits nothing (0 is
    /// the server's own default).
    func testIdleEvictSecsIsEmittedWhenSetAndOmittedOtherwise() {
        var opts = ServerOptions()
        XCTAssertEqual(opts.idleEvictSecs, 0)
        XCTAssertFalse(opts.toCLIArgs().contains("--idle-evict-secs"))

        opts.idleEvictSecs = 900
        XCTAssertTrue(contains(opts.toCLIArgs(), flag: "--idle-evict-secs", value: "900"))
    }

    /// Bar: Off is reachable, the ladder ascends, and the readout is time.
    func testIdleEvictLadderOffersOffAndReadsAsTime() {
        let presets = ServerOptions.idleEvictPresets
        XCTAssertEqual(presets.first, 0, "Off must be reachable")
        XCTAssertEqual(presets, presets.sorted(), "snap points must ascend")
        XCTAssertEqual(Set(presets).count, presets.count, "duplicate snap points")
        XCTAssertGreaterThan(presets.count, 1, "Off is the only choice")
        for secs in presets.dropFirst() {
            XCTAssertEqual(secs % 60, 0, "\(secs)s is not a whole number of minutes")
            if secs >= 3600 { XCTAssertEqual(secs % 3600, 0, "\(secs)s is not a whole number of hours") }
        }
        XCTAssertEqual(ServerOptions.idleEvictLabel(0), "Off")
        XCTAssertEqual(ServerOptions.idleEvictLabel(300), "5 min")
        XCTAssertEqual(ServerOptions.idleEvictLabel(1800), "30 min")
        XCTAssertEqual(ServerOptions.idleEvictLabel(3600), "1 hr")
        XCTAssertEqual(ServerOptions.idleEvictLabel(7200), "2 hr")
    }

    /// Bar: --recall-* flags imply --recall server-side, so sub-options never emit or dirty launch while Recall is off.
    func testRecallFlagsEmitOnlyWhenRecallIsEnabled() throws {
        var opts = ServerOptions()
        opts.recallGiB = 1
        opts.recallShared = true
        let offArgs = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertFalse(offArgs.contains("--recall"))
        XCTAssertFalse(offArgs.contains("--recall-gib"))
        XCTAssertFalse(offArgs.contains("--recall-shared"))
        XCTAssertTrue(ServerOptions().serverLaunchEquals(opts))

        opts.enableRecall = true
        opts.recallGiB = ServerOptions.defaultRecallGiB
        opts.recallShared = false
        let baseOnArgs = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertTrue(baseOnArgs.contains("--recall"))
        XCTAssertFalse(baseOnArgs.contains("--recall-gib"))
        XCTAssertFalse(baseOnArgs.contains("--recall-shared"))
        XCTAssertFalse(ServerOptions().serverLaunchEquals(opts))

        opts.recallGiB = 0.25
        opts.recallShared = true
        let customArgs = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertTrue(customArgs.contains("--recall"))
        XCTAssertTrue(contains(customArgs, flag: "--recall-gib", value: "0.25"))
        XCTAssertTrue(customArgs.contains("--recall-shared"))

        opts.recallGiB = 2
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB),
                               flag: "--recall-gib", value: "2"))

        // Out-of-range stored values must never trap or pass a flag that main.zig exits(1) on.
        for raw in ["-1", "0", "1e-7", "1e20"] {
            let malformed = try JSONDecoder().decode(
                ServerOptions.self, from: Data("{\"enableRecall\":true,\"recallGiB\":\(raw)}".utf8))
            XCTAssertEqual(malformed.recallGiB, ServerOptions.defaultRecallGiB, "raw: \(raw)")
            XCTAssertFalse(malformed.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--recall-gib"))
        }
    }

    /// Bar: presets ascend, cover the 64 MiB default, format humanly, and expose metadata with the disk-record disclosure.
    func testRecallPresetsLabelsAndMetadata() throws {
        let presets = ServerOptions.recallGiBPresets
        XCTAssertTrue(presets.contains(ServerOptions.defaultRecallGiB))
        XCTAssertEqual(presets, presets.sorted())
        XCTAssertEqual(ServerOptions.recallGiBLabel(0.0625), "64 MB")
        XCTAssertEqual(ServerOptions.recallGiBLabel(0.5), "512 MB")
        XCTAssertEqual(ServerOptions.recallGiBLabel(2), "2 GB")
        XCTAssertTrue(ServerOptions.recallGiBChoices(including: 0.75).contains(0.75))

        for key in ["enableRecall", "recallGiB", "recallShared"] {
            let field = try XCTUnwrap(ServerOptions.serverFlagFields[key], key)
            XCTAssertFalse(field.title.isEmpty)
            XCTAssertFalse(field.explainer.isEmpty)
            XCTAssertTrue(field.needsRestart)
        }
        let cost = try XCTUnwrap(ServerOptions.serverFlagFields["enableRecall"]?.cost)
        XCTAssertTrue(cost.lowercased().contains("prompt") && cost.lowercased().contains("token"))
    }

    /// Bar: batchedDecode defaults on (flag omitted), emits --no-batched-decode when off, and decodes legacy blobs on.
    func testBatchedDecodeEmitsOptOutAndTriggersRestart() throws {
        let base = ServerOptions()
        XCTAssertTrue(base.batchedDecode)
        XCTAssertFalse(base.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--no-batched-decode"))

        var serial = base
        serial.batchedDecode = false
        XCTAssertTrue(serial.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--no-batched-decode"))
        XCTAssertFalse(base.serverLaunchEquals(serial))

        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertTrue(legacy.batchedDecode)

        let field = try XCTUnwrap(ServerOptions.serverFlagFields["batchedDecode"])
        XCTAssertFalse(field.title.isEmpty)
        XCTAssertFalse(field.explainer.isEmpty)
        XCTAssertTrue(field.needsRestart)
    }

    /// Bar: Valkey flags omit when off or malformed, strip inline passwords from argv into env, and round-trip.
    func testValkeyFlagsSanitizeCredentialsValidateNamespaceAndRoundTrip() throws {
        var opts = ServerOptions()
        opts.prefixCacheValkey = "192.168.1.50:6379"
        opts.prefixCacheValkeyNamespace = "studio:prod"
        let offArgs = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertFalse(offArgs.contains("--prefix-cache-valkey"))
        XCTAssertFalse(offArgs.contains("--prefix-cache-valkey-namespace"))
        XCTAssertTrue(ServerOptions().serverLaunchEquals(opts))

        opts.enablePrefixCacheValkey = true
        let onArgs = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertTrue(contains(onArgs, flag: "--prefix-cache-valkey", value: "192.168.1.50:6379"))
        XCTAssertTrue(contains(onArgs, flag: "--prefix-cache-valkey-namespace", value: "studio:prod"))
        XCTAssertFalse(ServerOptions().serverLaunchEquals(opts))

        // Default namespace omits --prefix-cache-valkey-namespace; inline passwords leave argv for env.
        opts.prefixCacheValkey = "valkey://alice:s3cr3t@192.168.1.50:6379?ttl=3600"
        opts.prefixCacheValkeyNamespace = "mlx-serve"
        let authArgs = opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB)
        XCTAssertTrue(contains(authArgs, flag: "--prefix-cache-valkey", value: "valkey://alice@192.168.1.50:6379?ttl=3600"))
        XCTAssertFalse(authArgs.joined(separator: " ").contains("s3cr3t"))
        XCTAssertFalse(authArgs.contains("--prefix-cache-valkey-namespace"))
        XCTAssertEqual(opts.effectiveValkeyLaunch?.password, "s3cr3t")

        opts.prefixCacheValkey = "REDIS://:only/pw@192.168.1.50:6379"
        XCTAssertTrue(contains(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB),
                               flag: "--prefix-cache-valkey", value: "redis://192.168.1.50:6379"))
        XCTAssertEqual(opts.effectiveValkeyLaunch?.password, "only/pw")

        for badNs in ["", ":lead", "trail:", "a::b", "studio\n", "glob*"] {
            XCTAssertFalse(ServerOptions.isValidValkeyNamespace(badNs), badNs)
        }

        // Malformed inputs never emit an arg that main.zig exits(1) on.
        var ramOff = opts
        ramOff.hotPrefixCacheEnabled = false
        XCTAssertNil(ramOff.effectiveValkeyLaunch)
        XCTAssertFalse(ramOff.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--prefix-cache-valkey"))

        for bad in ["", "off", "0", "rediss://192.168.1.50:6379", ":6379", "192.168.1.50:+6379", "[::1]:+6379", "192.168.1.50:70000", "192.168.1.50 6379", "valkey://192.168.1.50:6379/0", "valkey://192.168.1.50:6379/2", "valkey://192.168.1.50?ns=foo", "valkey://192.168.1.50?ttl=60&ns=foo"] {
            opts.prefixCacheValkey = bad
            XCTAssertFalse(opts.toCLIArgs(physicalMemoryBytes: 64 * Self.GiB).contains("--prefix-cache-valkey"), bad)
        }

        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertFalse(legacy.enablePrefixCacheValkey)
        XCTAssertEqual(legacy.prefixCacheValkey, "")
        XCTAssertEqual(legacy.prefixCacheValkeyNamespace, "")

        opts.prefixCacheValkey = "192.168.1.50:6379"
        opts.prefixCacheValkeyNamespace = "cluster_a"
        let back = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(opts))
        XCTAssertEqual(back, opts)

        for key in ["enablePrefixCacheValkey", "prefixCacheValkey", "prefixCacheValkeyNamespace"] {
            let field = try XCTUnwrap(ServerOptions.serverFlagFields[key], key)
            XCTAssertFalse(field.title.isEmpty)
            XCTAssertFalse(field.explainer.isEmpty)
            XCTAssertTrue(field.needsRestart)
        }
    }
}
