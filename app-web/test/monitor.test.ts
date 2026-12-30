import { describe, expect, it } from "vitest";
import { holdLast, liveRates, makeSample, mergeDocs, modelTotals, rangeRows, rateSeries, trackRequests, windowTotals } from "../src/lib/core/monitor-history";

const feed = (n: number, gauges: Record<string, number> = {}) =>
  ({
    counters: { generation_tokens_total: n, requests_success_total: n, prefill_tokens_total: n },
    gauges: { process_start_time_seconds: 1, generation_tokens_live: n, prefill_tokens_live: 0, requests_running: 1, ...gauges },
    histograms: { prefill_time_seconds: { sum: 2, count: 1 } },
    sessions: [],
  }) as never;
const sample = (t: number, n: number, g: Record<string, number> = {}) => makeSample(t, feed(n, g));

describe("live rates", () => {
  it("use elapsed seconds, active counters and completed prefill time", () => {
    const current = feed(100, { prefill_tokens_forwarded: 300 });
    expect(liveRates([{ t: 0, at: null, live: 20, pre: 100, req: 60 }], current, 4000)).toEqual({
      decode: 20,
      prefill: 50,
      requests: 10,
      averagePrefill: 50,
      live: 100,
      pre: 300,
    });
  });

  it("a page refresh and a live tick agree on idle and prefill completion", () => {
    const old = [{ t: 0, at: null, live: 20, pre: 100, req: 1 }];
    liveRates(old, feed(100, { prefill_tokens_forwarded: 300 }), 4000);
    const idle = feed(100, { requests_running: 0, prefill_tokens_live: 0 });
    for (const samples of [old, []]) {
      const rates = liveRates(samples, idle, 5000);
      expect(rates.decode).toBe(0);
      expect(rates.prefill).toBe(0);
      expect(rates.averagePrefill).toBe(50);
    }
    // A fresh page has no delta baseline for an active decode; unknown is not a remembered rate.
    expect(liveRates([], feed(100), 5000).decode).toBeNull();
    expect(liveRates(old, feed(100), 5000).prefill).toBe(0);
    const history = [sample(0, 0), sample(1000, 10), sample(4000, 40)];
    expect(rateSeries(JSON.parse(JSON.stringify(history)), "generation_tokens_total", 0, 4000, 4)).toEqual(
      rateSeries(history, "generation_tokens_total", 0, 4000, 4),
    );
  });

  it("zero work yields zero; missing samples, zero elapsed and counter reset stay unknown", () => {
    const before = [{ t: 1000, at: null, live: 20, pre: 10, req: 5 }];
    expect(liveRates(before, feed(20), 2000).decode).toBe(0);
    expect(liveRates(before, feed(10), 2000).decode).toBeNull();
    expect(liveRates(before, feed(30), 1000).decode).toBeNull();
    expect(liveRates(before, feed(30), 302000).decode).toBeNull();
    expect(liveRates([], feed(30), 2000).decode).toBeNull();
  });

  it("prefill counts what was read, though no poll saw a prefill's progress", () => {
    const before = [{ t: 0, at: null, live: 0, pre: 50_000, req: 0 }];
    // One-chunk prompts: `prefill_tokens_live` is 0 at every poll, before, during and after them.
    for (const requests_prefilling of [0, 1])
      expect(liveRates(before, feed(0, { requests_prefilling, prefill_tokens_live: 0, prefill_tokens_forwarded: 90_000 }), 10_000).prefill).toBe(4000);
    // A server without the gauge: the completed requests' tokens.
    expect(liveRates([{ t: 0, at: null, live: 0, pre: 100, req: 0 }], feed(500), 10_000).prefill).toBe(40);
  });

  it("the live gauges' change is over the server's clock: a late poll does not bend a steady rate", () => {
    const polls = [0, 1000, 2000, 3000, 4000].map((t) => ({ t, at: 70_000 + t, live: t, pre: t, req: 0 }));
    // Asked at 5 s, answered at 7: the gauges are those of 5 s.
    const rates = liveRates(polls, feed(0, { live_sampled_ms: 75_000, generation_tokens_live: 5000, prefill_tokens_forwarded: 5000 }), 7000);
    expect([rates.decode, rates.prefill]).toEqual([1000, 1000]);
  });
});

describe("the live charts' seconds", () => {
  it("a second without an answer holds the last known value for three seconds; a longer gap stays", () => {
    const _ = null;
    expect(holdLast([5, _, 6, _, _, _, 7], 0)).toEqual([5, 5, 6, 6, 6, 6, 7]);
    expect(holdLast([5, _, _, _, _, _, 7, _], 0)).toEqual([5, 5, 5, 5, _, _, 7, 7]);
    expect(holdLast([_, 0, _], 0)).toEqual([_, 0, 0]);
    // The seconds before the chart's first are only looked at.
    expect(holdLast([5, _, _, _, 8], 3)).toEqual([5, 8]);
  });
});

describe("history", () => {
  it("buckets never interpolate through gaps, restarts or decreases", () => {
    const before = sample(0, 10);
    for (const after of [sample(1000, 20, { process_start_time_seconds: 2 }), sample(1000, 1), sample(301000, 20)]) {
      expect(rateSeries([before, after], "generation_tokens_total", 0, after.t, 1)).toEqual([null]);
      expect(windowTotals([before, after], 0, after.t).generation_tokens_total).toBe(0);
    }
    expect(rateSeries([before, sample(300000, 20)], "generation_tokens_total", 0, 300000, 1)[0]).toBe(10 / 300);
    const missing = sample(1000, 20);
    (missing.c as Record<string, number | null>).generation_tokens_total = null;
    expect(rateSeries([before, missing], "generation_tokens_total", 0, 1000, 1)).toEqual([null]);
  });

  it("rates use counter deltas and measured time, not poll counts", () => {
    const samples = [sample(0, 0), sample(1000, 10), sample(4000, 40)];
    expect(rateSeries(samples, "generation_tokens_total", 0, 4000, 4)).toEqual([10, null, null, 10]);
    expect(windowTotals(samples, 1000, 4000).generation_tokens_total).toBe(30);
  });

  it("merged history deduplicates tabs, retains 24 hours and preserves gap/reset edges", () => {
    const now = 86400000;
    const samples = [sample(-1000, 0), sample(1000, 1), sample(2000, 2), sample(3000, 0), sample(4000, 1), sample(5000, 2), sample(600000, 3), sample(now - 1000, 4), sample(now, 5)];
    const merged = mergeDocs({ samples, rows: [] } as never, { samples: [sample(now, 5)], rows: [] } as never, now);
    expect(merged.samples.map((s) => s.t)).toEqual([1000, 2000, 3000, 5000, 600000, now - 1000, now]);
  });

  it("sessions track observed request ids, close departures, and exclude cached slots", () => {
    const s = { model: "m", phase: "prefill", request_id: 9, client: "codex", context_tokens: 10, context_length: 100, cached_tokens: 0, generated_tokens: 0 };
    let rows = trackRequests([], [s, { ...s, request_id: 0, phase: "cached" }] as never, 1000);
    rows = trackRequests(rows, [{ ...s, phase: "decode", generated_tokens: 5 }] as never, 2000);
    expect(rows.length).toBe(1);
    expect(rows[0]!.generated).toBe(5);
    expect(rows[0]!.endT).toBeNull();
    rows = trackRequests(rows, [], 3000);
    expect(rows[0]!.endT).toBe(3000);
    expect(rangeRows(rows, 1500, 2500).length).toBe(1);
    expect(rangeRows(rows, 3001, 4000).length).toBe(0);
  });

  it("per-model totals attribute completed deltas to the departing model", () => {
    const a = sample(0, 0), b = sample(1000, 10), c = sample(2000, 20);
    a.m = "alpha";
    c.m = "beta";
    expect(modelTotals([a, b, c], 0, 2000).alpha!.generation_tokens_total).toBe(10);
    expect(modelTotals([a, b, c], 0, 2000).beta!.generation_tokens_total).toBe(10);
  });
});
