#!/usr/bin/env python3
"""Fit DSpark GroupCost coefficients from `[dspark-cost]` log lines.

Collect lines from a server started with `MLX_DSPARK_LOG_COST=1`:
  [dspark-cost] states=2 rows=4 n_stage=2 draft_ms=... verify_ms=21.30 kept=... scale=...
Then run:
  scripts/calibrate-dspark-cost.py server.log

Model: verify_ms = scale * (base + per_state * states + per_row * (rows - states)).
The script normalizes each sample by its logged `scale`, then least-squares fits
base/per_state/per_row with pure Python (no dependencies). If the samples do not
cover enough distinct (states, rows - states) pairs the system is rank-deficient
and the script says so instead of inventing values.
"""
import re
import sys

PAT = re.compile(
    r"\[dspark-cost\] states=(\d+) rows=(\d+) n_stage=\d+ draft_ms=([0-9.]+) "
    r"verify_ms=([0-9.]+) kept=\d+ scale=([0-9.]+)"
)


def solve3(a, b):
    m = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(m[r][i]))
        if abs(m[p][i]) < 1e-12:
            return None
        m[i], m[p] = m[p], m[i]
        d = m[i][i]
        for j in range(i, 4):
            m[i][j] /= d
        for r in range(3):
            if r == i:
                continue
            f = m[r][i]
            for j in range(i, 4):
                m[r][j] -= f * m[i][j]
    return [m[0][3], m[1][3], m[2][3]]


def fit(samples):
    # Normal equations for [1, states, rows-states] -> y / scale.
    ata = [[0.0] * 3 for _ in range(3)]
    atb = [0.0] * 3
    for states, rows, verify_ms, scale in samples:
        x = [1.0, float(states), float(rows - states)]
        y = verify_ms / scale
        for i in range(3):
            atb[i] += x[i] * y
            for j in range(3):
                ata[i][j] += x[i] * x[j]
    return solve3(ata, atb)


def main():
    paths = sys.argv[1:] or ["-"]
    samples = []
    for path in paths:
        fh = sys.stdin if path == "-" else open(path, encoding="utf-8", errors="ignore")
        for line in fh:
            m = PAT.search(line)
            if not m:
                continue
            states, rows, verify_ms, scale = int(m.group(1)), int(m.group(2)), float(m.group(4)), float(m.group(5))
            if verify_ms > 0 and scale > 0 and rows >= states > 0:
                samples.append((states, rows, verify_ms, scale))
        if path != "-":
            fh.close()
    if len(samples) < 3:
        print("need at least 3 [dspark-cost] samples (got %d)" % len(samples), file=sys.stderr)
        sys.exit(1)
    coef = fit(samples)
    if coef is None or any(c < 0 for c in coef):
        print("samples are rank-deficient or fit negative coefficients; collect more (states, rows) pairs", file=sys.stderr)
        sys.exit(1)
    base, per_state, per_row = coef
    print("samples=%d" % len(samples))
    print("fitted: base=%.3f ms  per_state=%.3f ms  per_row=%.3f ms" % (base, per_state, per_row))
    print("apply:")
    print("  export MLX_DSPARK_GROUP_BASE_MS=%.3f" % base)
    print("  export MLX_DSPARK_GROUP_PER_STATE_MS=%.3f" % per_state)
    print("  export MLX_DSPARK_PER_ROW=%.3f" % per_row)


if __name__ == "__main__":
    main()
