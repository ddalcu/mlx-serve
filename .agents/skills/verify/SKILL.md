---
name: verify
description: Route local builds, tests and pre-PR gates by diff in mlx-serve using scripts/ci-changes.sh so iteration stays fast without skipping any CONTRIBUTING.md or REVIEW.md check. Use whenever building, testing, iterating on or preparing a PR.
---

## Verify by diff

Classify the branch (committed + staged + unstaged) before choosing build flags or test suites:

```bash
{ git diff --name-only upstream/main...HEAD 2>/dev/null || git diff --name-only origin/main...HEAD; git diff --name-only; git diff --cached --name-only; } | sort -u | tee /dev/stderr | bash scripts/ci-changes.sh
```

`scripts/ci-changes.sh` prints `zig`, `swift` and `slow` (including non-`app/` files that Swift tests read, such as `src/plugins/*/config.zig`, `src/host/media_jobs/`, `build.zig` and `NOTICE`). If a diff spans multiple rows below, run the union. Always keep `.zig-toolchain` on `PATH` (`export PATH="$PWD/.zig-toolchain:$PATH"`).

| Changed paths | Fast edit loop | Pre-PR gate | Skip |
|---|---|---|---|
| `app-web/` + `src/html/index.html` only | `cd app-web && npx vitest run test/<file>.test.ts` | `cd app-web && npm test && npm run build`, `zig build lint -Dlint-strict`, `zig build -Doptimize=Debug -Dunits=true` (or `ReleaseFast -Dunits=true` for live inference), `bash tests/test_index_page.sh` | Full `zig build test`, `bash app/test.sh` |
| `app/` (Swift) only | `bash app/test.sh --filter <Suite>` | `bash app/test.sh`, `FAST_DEV=1 bash app/build.sh` | Zig builds/tests, `app-web/` |
| `src/plugins/<name>/` | `zig build check`, `zig build test -Dtest-filter="<name>"` | `zig build lint -Dlint-strict`, `zig build -Doptimize=ReleaseFast -Dunits=true`, `zig build test -Dtest-filter="<name>"` on a real Mac, full `zig build test` once (+ `bash app/test.sh` if `swift=true`) | `app-web/` |
| `src/{host,engines,sdk,kernels}/` | `zig build check`, `zig build test -Dtest-filter="<area>"` | `zig build lint -Dlint-strict`, `zig build -Doptimize=ReleaseFast -Dunits=true`, matching `tests/test_*.sh`, full `zig build test` (+ `-Dslow-tests` if `slow=true`; + `bash app/test.sh` if `swift=true`) | `app-web/` |
| `website/` only | `bash tests/test_website_pages.sh` | `bash tests/test_website_pages.sh`, `node tests/website_tier_list_logic.mjs` | Zig, Swift, `app-web/` |
| Docs / `.md` only | — | Check links and `git diff --stat` | All builds/tests |

### Build rules
- `-Dunits=true` is the macOS default (~30s incremental rebuild vs ~3m30s single-unit LLVM `-O3`); use `zig build -Doptimize=ReleaseFast -Dunits=false` for single-unit perf measurements.
- Never judge inference speed on `Debug` builds (`ReleaseFast` only).
- `zig build test` does not refresh `zig-out/bin/mlx-serve`; rebuild before running `tests/*.sh`.

### Pre-PR gates (`CONTRIBUTING.md` & `REVIEW.md`)
- **TDD red-on-revert:** New/changed tests fail on `main` and pass on branch; no source-scan tests (`@embedFile`).
- **Diff hygiene:** Comments are 1–3 lines explaining WHY only (no history, dates, PR/issue numbers or restating code); no `Co-Authored-By` footers.
- **UI evidence (blocking):** Any diff touching `app/` views, `src/html/` or user-visible `website/` includes Before and After screenshots in the PR body (host PNGs/JPGs on a public fork branch via `raw.githubusercontent.com`).
- **Perf evidence (blocking):** Perf PRs and hot-path changes show alternating `main` vs branch `ReleaseFast` runs (≥3 each, median + min, chip/RAM/model/flags/method).
- **Self-review & monitor:** Run a subagent self-review against `REVIEW.md` before pushing; monitor the automated review bot for 5 minutes after opening/pushing.
