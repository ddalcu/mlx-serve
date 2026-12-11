#!/bin/bash
# Hermetic tests for tests/_lib_models.sh: model lookup across roots and the
# GPU-budget gate the live scripts skip on. Scratch dirs only, no weights.
#
# Run: bash tests/test_lib_models.sh
set -u
unset MAX_MODEL_GB  # the budget cases derive it; a caller's cap would mask them
source "$(dirname "$0")/_lib_models.sh"

PASS=0; FAIL=0
ok() { # name  actual  expected
    if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS $1"
    else FAIL=$((FAIL + 1)); echo "  FAIL $1 — expected [$3], got [$2]"; fi
}

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/a/org/small" "$TMP/b/org/small" "$TMP/b/org/big" "$TMP/b/gguf-dir"
head -c 2048 /dev/zero > "$TMP/a/org/small/model.safetensors"
touch "$TMP/b/gguf-dir/m.gguf"
mkdir -p "$TMP/b/org/linked"
ln -s "$TMP/a/org/small/model.safetensors" "$TMP/b/org/linked/model.safetensors"
export MLX_SERVE_MODEL_ROOTS="$TMP/a:$TMP/b"

echo "── find_model ──"
ok "first root wins for one candidate"   "$(find_model org/small)"               "$TMP/a/org/small"
ok "candidate order beats root order"    "$(find_model org/big org/small)"       "$TMP/b/org/big"
ok "falls through to a later candidate"  "$(find_model org/none org/small)"      "$TMP/a/org/small"
ok "a file path resolves (gguf)"         "$(find_model gguf-dir/m.gguf)"         "$TMP/b/gguf-dir/m.gguf"
ok "miss prints nothing"                 "$(find_model org/none)"                ""
find_model org/none >/dev/null; ok "miss returns 1" "$?" "1"

echo "── model_roots ──"
ok "env roots replace the defaults"      "$(model_roots | tr '\n' ' ')"          "$TMP/a $TMP/b "

echo "── sizes and budget ──"
ok "a partial GB rounds up to 1"         "$(model_gb "$TMP/a/org/small")"        "1"
ok "an empty dir is 0 GB"                "$(model_gb "$TMP/b/org/big")"          "0"
ok "size follows a symlinked shard"      "$(model_gb "$TMP/b/org/linked")"       "1"
MAX_MODEL_GB=1 model_fits "$TMP/a/org/small"; ok "fits at the cap"   "$?" "0"
MAX_MODEL_GB=0 model_fits "$TMP/a/org/small"; ok "past the cap"      "$?" "1"
ok "MAX_MODEL_GB overrides the budget"   "$(MAX_MODEL_GB=7 max_model_gb)"        "7"
b="$(gpu_budget_gb)"
ok "GPU budget is a positive integer"    "$([[ "$b" =~ ^[0-9]+$ && "$b" -gt 0 ]] && echo yes)" "yes"
if [[ "$(uname)" == Darwin ]]; then
    # 16 KB pages: 1 GB wired, 0.25 GB in the compressor.
    vm_stat() { printf 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  1000.\nPages wired down:  65536.\nPages occupied by compressor:  16384.\n'; }
    sysctl() { case "$2" in hw.memsize) echo $(( RAM_GB * 1073741824 )) ;; iogpu.wired_limit_mb) echo "$WIRED_MB" ;; esac; }
    ok "8 GB Mac: room is RAM less wired, compressor and the 2 GB reserve" "$(RAM_GB=8 WIRED_MB=8000 load_room_gb)" "4"
    ok "8 GB Mac, limit raised to all of RAM: the room binds"  "$(RAM_GB=8 WIRED_MB=8000 gpu_budget_gb)"  "4"
    ok "64 GB Mac, limit at 16 GB: the limit binds"           "$(RAM_GB=64 WIRED_MB=16384 gpu_budget_gb)" "16"
    ok "8 GB Mac: a 5 GB pack does not fit"  "$(RAM_GB=8 WIRED_MB=8000 max_model_gb)" "2"
    unset -f vm_stat sysctl
fi

# The cap mirrors the server's load preflight: weights + min(weights/8, 6) + 1 GB.
gpu_budget_gb() { echo 14; }
ok "14 GB budget: an 11 GB pack is the largest" "$(max_model_gb)"                "11"
ok "96 GB budget: headroom caps at 7 GB"         "$(gpu_budget_gb() { echo 96; }; max_model_gb)" "89"
ok "extra headroom for a big prompt's KV"        "$(MODEL_HEADROOM_GB=6 max_model_gb)" "6"

echo "── find_fitting_model ──"
head -c 2048 /dev/zero > "$TMP/b/org/big/model.safetensors"
ok "skips a present pack past the budget" "$(MAX_MODEL_GB=0 find_fitting_model org/small org/big)" ""
ok "first fitting candidate wins"         "$(MAX_MODEL_GB=1 find_fitting_model org/none org/big org/small)" "$TMP/b/org/big"
MAX_MODEL_GB=0 find_fitting_model org/small >/dev/null; ok "nothing fits returns 1" "$?" "1"

echo "── a script whose model is not on the box SKIPs ──"
# Under set -e, VAR=$(find_model ...) exits the script on a miss before its own SKIP line runs.
for s in integration_test test_late_system_fold_warning test_lfm3 test_mid_system_cache test_pld_equivalence \
         test_prefix_cache_disabled test_soak_24h test_stream_keepalive; do
    out=$(env -u MLX_SERVE_TEST_MODEL -u PLD_TEST_MODEL -u KEEPALIVE_TEST_MODEL -u SOAK_MODEL -u LFM3_MODEL \
          MLX_SERVE_MODEL_ROOTS="$TMP/none" bash "$(dirname "$0")/$s.sh" 2>&1 </dev/null)
    rc=$?
    ok "$s exits 0 with a SKIP" "$rc $(grep -qi skip <<< "$out" && echo SKIP)" "0 SKIP"
done

echo "── a matrix whose only model never boots FAILs ──"
# RAN counts the models that came up, so a boot failure on the only model read as "nothing on this box": exit 0.
mkdir -p "$TMP/boot/mlx-community/gemma-4-e4b-it-4bit"
for s in test_format_matrix test_tool_matrix_small; do
    MLX_SERVE_MODEL_ROOTS="$TMP/boot" BINARY=/usr/bin/false PORT=11391 MAX_MODEL_GB=1 \
        bash "$(dirname "$0")/$s.sh" >/dev/null 2>&1 </dev/null
    ok "$s: a model that never boots fails the run" "$?" "1"
done

unset MLX_SERVE_MODEL_ROOTS
echo "── default roots ──"
ok "~/.mlx-serve/models listed first when present" \
    "$(HOME="$TMP/home" bash -c 'mkdir -p "$HOME/.mlx-serve/models"; source "'"$(dirname "$0")"'/_lib_models.sh"; model_roots | head -1')" \
    "$TMP/home/.mlx-serve/models"

echo ""
TOTAL=$((PASS + FAIL))
if [ "$FAIL" -eq 0 ]; then echo "PASS $TOTAL/$TOTAL"; exit 0
else echo "FAIL $FAIL/$TOTAL"; exit 1; fi
