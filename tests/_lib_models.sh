#!/bin/bash
# Shared model lookup for the live test scripts, so one tree runs on any Mac. A script names a checkpoint by its
# <org>/<repo> (or <dir>/<file>.gguf) path RELATIVE to a model root; never hardcode a volume path in a test.
#
#   source "$(dirname "$0")/_lib_models.sh"
#   MODEL="${MY_TEST_MODEL:-$(find_model mlx-community/gemma-4-e4b-it-8bit mlx-community/gemma-4-e4b-it-4bit)}"
#   model_fits "$MODEL" || { echo "SKIP: $(model_gb "$MODEL") GB > $(max_model_gb) GB"; exit 0; }
#
# Roots: MLX_SERVE_MODEL_ROOTS (colon list) replaces ~/.mlx-serve/models, ~/.lmstudio/models and
# models|models-dl|Models|gguf on every mounted volume. Budget (model_fits) mirrors the server's load preflight:
# weights + min(weights/8, 6) + 1 GB against iogpu.wired_limit_mb when raised, else 3/4 of RAM, never past the RAM
# a load can count on right now (Linux: the first NVIDIA GPU); MAX_MODEL_GB overrides, MODEL_HEADROOM_GB adds KV
# room. find_fitting_model skips packs past it.
# Tests: bash tests/test_lib_models.sh (hermetic).

model_roots() {
    if [[ -n "${MLX_SERVE_MODEL_ROOTS:-}" ]]; then
        tr ':' '\n' <<< "$MLX_SERVE_MODEL_ROOTS"
        return
    fi
    local d s seen=()
    for d in "$HOME/.mlx-serve/models" "$HOME/.lmstudio/models" /Volumes/*/models /Volumes/*/models-dl /Volumes/*/Models /Volumes/*/gguf; do
        [[ -d "$d" ]] || continue
        # a case-insensitive volume answers to both models/ and Models/
        for s in ${seen[@]+"${seen[@]}"}; do [[ "$d" -ef "$s" ]] && continue 2; done
        seen+=("$d"); echo "$d"
    done
}

# First existing <root>/<rel> over every candidate, in the order given;
# prints nothing and returns 1 when none is on this box.
find_model() {
    local rel root
    for rel in "$@"; do
        while IFS= read -r root; do
            [[ -e "$root/$rel" ]] && { echo "$root/$rel"; return 0; }
        done < <(model_roots)
    done
    return 1
}

# On-disk size in whole GB, rounded up, following symlinked shards.
model_gb() {
    local kb ngram
    kb=$(du -skL "$1" 2>/dev/null | cut -f1)
    # qwen4_exp's n-gram table is mmapped and read by row, never wired: it is not GPU weight.
    ngram=$(du -skL "$1/ngram_table.bin" 2>/dev/null | cut -f1)
    kb=$(( ${kb:-0} - ${ngram:-0} ))
    echo $(( (${kb:-0} + 1048575) / 1048576 ))
}

# What a load can count on right now, read as the server's preflight reads it
# (sdk/util/system.zig computeLoadAvailableBytes): RAM less wired and compressor
# pages, less the OS reserve of RAM/8 clamped to 2-8 GB.
load_room_gb() {
    vm_stat | awk -v total="$(sysctl -n hw.memsize)" '
        /page size of/ { ps = $8 }
        /^Pages wired down:/ || /^Pages occupied by compressor:/ { gsub(/\./, "", $NF); used += $NF }
        END {
            gib = 1073741824; reserve = total / 8
            if (reserve < 2 * gib) reserve = 2 * gib
            if (reserve > 8 * gib) reserve = 8 * gib
            room = total - used * ps - reserve
            print (room > 0 ? int(room / gib) : 0)
        }'
}

# Metal's working set: iogpu.wired_limit_mb when it is raised, else the macOS
# default of about 3/4 of RAM, capped at load_room_gb: a limit raised to all of
# RAM (8000 MB on an 8 GB Mac) promises memory the OS still holds, and the
# server refuses the load by the smaller figure. Linux: the first NVIDIA GPU's memory.
gpu_budget_gb() {
    local mb
    if [[ "$(uname)" == Linux ]]; then
        mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
        echo $(( ${mb:-0} / 1024 ))
        return
    fi
    mb=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null)
    [[ "${mb:-0}" -gt 0 ]] || mb=$(( $(sysctl -n hw.memsize) / 1048576 * 3 / 4 ))
    local room; room=$(load_room_gb)
    (( mb / 1024 < room )) && room=$(( mb / 1024 ))
    echo "$room"
}

# Largest pack the server's load preflight admits on this box: it wants
# weights + min(weights/8, 6) + 1 GB (scheduler.loadRequirementBytes).
# MODEL_HEADROOM_GB adds room on top, for a test whose prompt needs big KV.
max_model_gb() {
    [[ -n "${MAX_MODEL_GB:-}" ]] && { echo "$MAX_MODEL_GB"; return; }
    local room=$(( $(gpu_budget_gb) - 1 - ${MODEL_HEADROOM_GB:-0} ))
    if (( room >= 54 )); then echo $(( room - 6 )); else echo $(( room * 8 / 9 )); fi
}

model_fits() {
    [[ "$(model_gb "$1")" -le "$(max_model_gb)" ]]
}

# Like find_model, but a candidate past the budget is passed over for the next
# one. A test with a big prompt raises MODEL_HEADROOM_GB for its KV.
find_fitting_model() {
    local rel m
    for rel in "$@"; do
        m=$(find_model "$rel") && model_fits "$m" && { echo "$m"; return 0; }
    done
    return 1
}
