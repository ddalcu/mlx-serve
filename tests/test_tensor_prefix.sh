#!/usr/bin/env bash
# bash tests/test_tensor_prefix.sh http://127.0.0.1:11234 [model]
# Running --dist tensor group with an AuxHooks plugin without batched slots, RAM enabled and --prefix-cache-entries >= 2.
set -euo pipefail
url=${1:?pass the running server URL}
model=${2:-}
run="$(date +%s)-$$"

complete_prompt() {
    local body
    body=$(jq -nc --arg model "$model" --arg prompt "$1" '
        {prompt: $prompt, temperature: 0, seed: 1, max_tokens: 12, logprobs: 1, stream: false}
        + if $model == "" then {} else {model: $model} end')
    curl -fsS --max-time 300 -H 'Content-Type: application/json' -d "$body" "${url%/}/v1/completions" |
        jq -ce '{prompt: .usage.prompt_tokens, cached: .usage.prompt_tokens_details.cached_tokens,
                 count: .usage.completion_tokens, tokens: .choices[0].logprobs.tokens, text: .choices[0].text}'
}

prompts=("Atlas $run. Continue the sequence of squares: 1, 4, 9, 16, 25,"
         "Birch $run. Continue the sequence of cubes: 1, 8, 27, 64, 125,")
for pass in cold warm; do
    for i in 0 1; do
        result=$(complete_prompt "${prompts[$i]}")
        echo "$pass $i $result"
        if [[ $pass == cold ]]; then
            jq -e '.prompt > 1 and .cached == 0 and .count > 0 and (.tokens | length) == .count' <<<"$result" >/dev/null
            cold[$i]=$result
        else
            jq -e --argjson first "${cold[$i]}" '
                .cached == .prompt - 1 and . == ($first | .cached = .prompt - 1)' <<<"$result" >/dev/null
        fi
    done
done
echo "PASS tensor prefix"
