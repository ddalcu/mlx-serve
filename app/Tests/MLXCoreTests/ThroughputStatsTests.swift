import XCTest
@testable import MLXCore

final class ThroughputStatsTests: XCTestCase {
    private let feed: [String: Any] = [
        "counters": ["generation_tokens_total": 1200, "prefill_tokens_total": 40000],
        "gauges": ["generation_tokens_live": 1250, "prefill_tokens_live": 8192, "requests_prefilling": 1],
        "histograms": [
            "decode_time_seconds": ["count": 4, "sum": 20.0],
            "prefill_time_seconds": ["count": 4, "sum": 100.0],
        ],
    ]

    func testParsesCountersGaugesAndHistogramSums() {
        let s = ThroughputSnapshot.parse(feed, at: 100)
        XCTAssertEqual(s.generatedTokens, 1200)
        XCTAssertEqual(s.prefillTokens, 40000)
        XCTAssertEqual(s.generatedLive, 1250)
        XCTAssertEqual(s.displayedTokens, 1250)   // live, not the finished-request counter
        XCTAssertEqual(s.prefillLive, 8192)
        XCTAssertTrue(s.prefilling)
        XCTAssertEqual(s.avgDecodeTPS ?? 0, 60.0, accuracy: 0.001)
        XCTAssertEqual(s.avgPrefillTPS ?? 0, 400.0, accuracy: 0.001)
    }

    func testPrefillProgressIsTheTokensDoneOverTheOnesExpected() {
        func progress(live: Int, expected: Int, running: Int = 1) -> Double? {
            ThroughputSnapshot.parse(["gauges": ["prefill_tokens_live": live, "prefill_tokens_expected": expected,
                                                 "requests_prefilling": running]], at: 0).prefillProgress
        }
        XCTAssertEqual(progress(live: 8192, expected: 32768), 0.25)
        XCTAssertNil(progress(live: 8192, expected: 32768, running: 0), "no prefill runs: no bar")
        XCTAssertNil(progress(live: 0, expected: 0), "a server that did not say how long it is: no bar")
        XCTAssertEqual(progress(live: 40000, expected: 32768), 1, "never past full")
    }

    func testPerModelUsageRowsParseIntoCumulativeCounters() {
        let json: [String: Any] = [
            "gauges": ["process_start_time_seconds": 1_790_000_000],
            "usage": [
                ["model": "org/a", "requests": 3, "prompt_tokens": 900, "cached_tokens": 400, "generation_tokens": 70,
                 "prefill_ns": 2_000_000_000, "decode_ns": 1_000_000_000],
                ["model": "org/b", "requests": 1, "prompt_tokens": 10, "cached_tokens": 0, "generation_tokens": 5,
                 "prefill_ns": 1, "decode_ns": 2],
            ],
        ]
        let s = ThroughputSnapshot.parse(json, at: 0)
        XCTAssertEqual(s.processStart, 1_790_000_000)
        XCTAssertEqual(s.usage["org/a"], UsageCounters(requests: 3, promptTokens: 900, cachedTokens: 400, generatedTokens: 70,
                                                       prefillNs: 2_000_000_000, decodeNs: 1_000_000_000))
        XCTAssertEqual(s.usage["org/b"]?.generatedTokens, 5)
        XCTAssertTrue(ThroughputSnapshot.parse([:], at: 0).usage.isEmpty, "a server that predates the rows reads as none")
    }

    func testBusyMeansARequestIsRunningOrWaiting() {
        func busy(_ gauges: [String: Any]) -> Bool { ThroughputSnapshot.parse(["gauges": gauges], at: 0).busy }
        XCTAssertFalse(busy(["requests_running": 0, "requests_waiting": 0, "requests_prefilling": 0]))
        XCTAssertTrue(busy(["requests_running": 1]))
        XCTAssertTrue(busy(["requests_waiting": 2]))
        XCTAssertFalse(ThroughputSnapshot.parse([:], at: 0).busy)
    }

    func testMissingFeedIsAllZerosAndNoRates() {
        let s = ThroughputSnapshot.parse([:], at: 0)
        XCTAssertEqual(s.generatedTokens, 0)
        XCTAssertNil(s.generatedLive)
        XCTAssertNil(s.avgDecodeTPS)
        XCTAssertNil(s.avgPrefillTPS)
    }

    func testTokensFallBackToTheCounterWhenTheGaugeIsAbsent() {
        var old = feed
        old["gauges"] = ["requests_prefilling": 0]
        XCTAssertEqual(ThroughputSnapshot.parse(old, at: 0).displayedTokens, 1200)
    }

    func testLiveRateComesFromTheGaugeDelta() {
        let a = ThroughputSnapshot.parse(feed, at: 100)
        var later = feed
        later["gauges"] = ["generation_tokens_live": 1400, "prefill_tokens_live": 8192, "requests_prefilling": 0]
        let b = ThroughputSnapshot.parse(later, at: 103)
        XCTAssertEqual(b.decodeTPS(since: a) ?? 0, 50.0, accuracy: 0.001)
    }

    func testTheRateIsTimedOnTheServersSampleClock() {
        // Polled 1 s apart, but the server sampled the gauge 2 s apart: 100 tokens is 50/s, not 100.
        var first = feed
        first["gauges"] = ["generation_tokens_live": 1300, "live_sampled_ms": 10_000]
        var second = feed
        second["gauges"] = ["generation_tokens_live": 1400, "live_sampled_ms": 12_000]
        let a = ThroughputSnapshot.parse(first, at: 100)
        let b = ThroughputSnapshot.parse(second, at: 101)
        XCTAssertEqual(b.decodeTPS(since: a) ?? 0, 50, accuracy: 0.001)
        XCTAssertFalse(b.sameSample(as: a))
        XCTAssertTrue(ThroughputSnapshot.parse(second, at: 102).sameSample(as: b))
    }

    func testSmoothingEasesHalfwayAndClearsWhenNothingMoves() {
        XCTAssertEqual(ThroughputSnapshot.smoothed(nil, 2048), 2048)
        XCTAssertEqual(ThroughputSnapshot.smoothed(2048, 1024), 1536)
        XCTAssertNil(ThroughputSnapshot.smoothed(2048, nil))
    }

    func testAResetGaugeAndATooShortIntervalYieldNoRate() {
        let a = ThroughputSnapshot.parse(feed, at: 100)
        var restarted = feed
        restarted["gauges"] = ["generation_tokens_live": 0]
        XCTAssertNil(ThroughputSnapshot.parse(restarted, at: 103).decodeTPS(since: a))
        XCTAssertNil(ThroughputSnapshot.parse(feed, at: 100.05).decodeTPS(since: a))
    }

    func testFormatting() {
        XCTAssertEqual(ThroughputSnapshot.formatTPS(nil), "—")
        XCTAssertEqual(ThroughputSnapshot.formatTPS(0), "—")
        XCTAssertEqual(ThroughputSnapshot.formatTPS(62.44), "62.4")
        XCTAssertEqual(ThroughputSnapshot.formatTPS(301.6), "302")
    }

    func testValkeyStatsParseOnlyWhenTierIsEnabled() {
        XCTAssertNil(ThroughputSnapshot.parse(feed, at: 0).valkey)
        XCTAssertNil(ThroughputSnapshot.parse(["gauges": ["valkey_cache_enabled": 0]], at: 0).valkey)

        let armed: [String: Any] = [
            "counters": [
                "valkey_cache_hits_total": 9,
                "valkey_cache_misses_total": 3,
                "valkey_cache_stores_total": 6,
                "valkey_cache_errors_total": 0,
                "valkey_cache_tokens_restored_total": 192_000,
                "valkey_cache_bytes_restored_total": 402_653_184,
                "valkey_cache_bytes_stored_total": 268_435_456,
            ],
            "gauges": [
                "valkey_cache_enabled": 1,
                "valkey_cache_healthy": 1,
                "valkey_cache_staged_bytes": 8192,
            ],
        ]
        let vk = ThroughputSnapshot.parse(armed, at: 0).valkey
        XCTAssertNotNil(vk)
        XCTAssertEqual(vk?.healthy, true)
        XCTAssertEqual(vk?.hits, 9)
        XCTAssertEqual(vk?.misses, 3)
        XCTAssertEqual(vk?.stores, 6)
        XCTAssertEqual(vk?.lookups, 12)
        XCTAssertEqual(vk?.hitRatePercent, 75)
        XCTAssertEqual(vk?.tokensRestored, 192_000)
        XCTAssertEqual(vk?.bytesRestored, 402_653_184)
        XCTAssertEqual(vk?.bytesStored, 268_435_456)
        XCTAssertEqual(vk?.stagedBytes, 8192)
    }
}
