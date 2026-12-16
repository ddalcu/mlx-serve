#!/bin/bash
# Which CI jobs a change set needs. Reads changed paths on stdin, one per line,
# and prints GITHUB_OUTPUT lines: zig, swift, slow, plugins.
#
#   zig    the macOS Zig build and `zig build test` jobs
#   swift  the Swift app job
#   slow   the tool-traffic replay inside `zig build test`
#   plugins  Linux outside-plugin checks without MLX
#
# An empty list, a push to main or a manual run enables every job.
set -euo pipefail

# Files no job reads.
IGNORED_RE='^(docs|website|demo|Formula|Casks)/|^[^/]+\.md$|^firebase\.json$|(^|/)(AGENTS|CLAUDE)\.md$'
# What the Swift tests read outside app/ (guard: tests/test_ci_changes.sh).
SWIFT_RE='^(app|skills|containers|scripts|\.github)/|^build\.zig(\.zon)?$|^src/plugins/[^/]+/(config|plugin)\.zig$|^src/plugins/(ltx|acestep)/|^src/host/media_jobs/|^src/assets/|^(LICENSE|LICENSE-APACHE-2\.0|NOTICE|database\.rules\.json|\.gitattributes)$'
SLOW_RE='^src/host/chat/|^src/fixtures/tool_traffic\.jsonl$'
PLUGINS_RE='^build(-plugin-tests)?\.zig$|^build/((config|kit|kit_embeds|libs|linux|plugins)\.zig$|kit/)'
# shared_all.zig pulls in the host, engines and plugin registry even in the libc-only build.
PLUGINS_RE+='|^src/(env|kit|plugin_trust_tests|shared_all|(abi|engines|host|mlx|plugins|sdk|testing)/.*)\.zig$'
PLUGINS_RE+='|^src/host/plugins/|^src/kernels/digests\.txt$|^src/fixtures/model-configs/'
PLUGINS_RE+='|^scripts/(ci-changes|fetch-zig)\.sh$|^tests/test_(ci_changes|plugin_.*linux)\.sh$|^\.github/workflows/linux\.yml$'

paths=$(cat)
if [ -z "$(printf '%s' "$paths" | tr -d '[:space:]')" ]; then
  printf 'zig=true\nswift=true\nslow=true\nplugins=true\n'
  exit 0
fi

live=$(printf '%s\n' "$paths" | grep -Ev "$IGNORED_RE" || true)

# true when any live path matches (or, with -v, fails to match) the pattern.
any() {
  if printf '%s\n' "$live" | grep "$@" | grep -q .; then echo true; else echo false; fi
}

printf 'zig=%s\n' "$(any -Ev '^app/')"
printf 'swift=%s\n' "$(any -E "$SWIFT_RE")"
printf 'slow=%s\n' "$(any -E "$SLOW_RE")"
printf 'plugins=%s\n' "$(any -E "$PLUGINS_RE")"
