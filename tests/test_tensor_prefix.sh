#!/usr/bin/env bash
# bash tests/test_tensor_prefix.sh http://127.0.0.1:11234 [model] [batched]
# Running --dist tensor group with an AuxHooks plugin or a model whose caches the host keeps (llama, qwen3, nemochonk
# without its MTP head), RAM enabled and --prefix-cache-entries >= 2. The host's own hooks keep a prompt up to 31 tokens
# before its end.
# `batched` for a plugin with batched slots (server with --metrics): the restored prompt must also share a step with
# another request.
set -euo pipefail
url=${1:?pass the running server URL}
model=${2:-}
run="$(date +%s)-$$"

complete_prompt() {
    local body
    body=$(jq -nc --arg model "$model" --arg prompt "$1" --argjson max "${2:-12}" --argjson logprobs "${3:-1}" '
        {prompt: $prompt, temperature: 0, seed: 1, max_tokens: $max, stream: false}
        + if $logprobs == null then {} else {logprobs: $logprobs} end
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
            # A server that ran this before restores the few tokens the prompts share.
            jq -e '.prompt > 1 and .cached < .prompt / 2 and .count > 0 and (.tokens | length) == .count' <<<"$result" >/dev/null
            cold[$i]=$result
        else
            jq -e --argjson first "${cold[$i]}" '
                .cached > 0 and .cached >= .prompt - 31 and (.cached as $c | . == ($first | .cached = $c))' <<<"$result" >/dev/null
        fi
    done
done
# A restored prompt beside a cold one, without logprobs, which keep a request out of a batch. Batched rows may round
# apart, so only the prompt's own token is compared.
mkdir -p ~/claude-tmp
peak=$(mktemp ~/claude-tmp/tensor-prefix.XXXXXX)
(while :; do curl -s -m 2 "${url%/}/metrics" | awk '/^mlx_serve:batched_group_size /{print int($2)}' >>"$peak"; sleep 0.05; done) & poll=$!
trap 'kill $poll 2>/dev/null || true; rm -f "$peak"' EXIT
exec 3< <(complete_prompt "Cedar $run. Count down from one hundred: 100, 99, 98," 96 null)
warm=$(complete_prompt "${prompts[0]}" 96 null)
beside=$(cat <&3)
echo "beside $beside"
echo "warm 0 $warm"
jq -e '.cached < .prompt / 2 and .count > 0' <<<"$beside" >/dev/null
jq -e --argjson first "${cold[0]}" '.cached > 0 and .cached >= .prompt - 31 and (.text | startswith($first.tokens[0]))' <<<"$warm" >/dev/null
if [[ ${3:-} == batched ]] && ! grep -qx '[2-9]' "$peak"; then
    [[ -s $peak ]] && echo "FAIL: no step held both requests" || echo "FAIL: no /metrics: start the server with --metrics"
    exit 1
fi
# Three questions about one long log: the third is answered from the log the first two read. A model with recurrent
# states saves it with the second. They part more than 31 tokens before the end, past what the first prompt keeps.
rules="Answer in one short sentence, use only the lines above, give the number of the line you took it from, and do not
repeat the question or any other line of the log, even if you are not sure which line is meant."
log="Log $run"
for i in {1..600}; do log+=$'\n'"$i worker $((i * 7919 % 97)) took $((i * 104729 % 9973)) ms"; done
for question in "Which worker is in the last line?" "How long did line 12 take?" "How many lines are there?"; do
    shared=$(complete_prompt "$log"$'\n'"$question $rules" 4)
    echo "shared $shared"
done
jq -e '.prompt > 5000 and .cached >= 4096' <<<"$shared" >/dev/null || { echo "FAIL: the third prompt read the shared log again"; exit 1; }
echo "PASS tensor prefix"
