#!/usr/bin/env bash
# Images on a plugin served by a tensor group that is already running:
#   tests/test_tensor_plugin_media.sh http://127.0.0.1:8080 MODEL serves|refuses
# `serves` for a plugin with Caps.tensor_media, `refuses` for one without.
set -euo pipefail
if (( $# != 3 )); then
    echo "SKIP: pass the server URL, the model and serves|refuses"
    exit 0
fi
url=${1%/} model=$2 want=$3
out=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$out"' EXIT
base64 < "$(dirname "$0")/fixtures/robot.png" | tr -d '\n' > "$out/png"
fail() { echo "FAIL: $1"; cat "$2"; exit 1; }

# post ROUTE BODY OUT: prints the HTTP status
post() { curl -sS --max-time 300 -o "$3" -w '%{http_code}' -H 'Content-Type: application/json' -d @"$2" "$url/v1/$1"; }

# answer REPLY: a JSON reply, or a stream's text and reasoning joined; fails on an error event
answer() {
    if grep -q '^data: ' "$1"; then
        sed -n 's/^data: //p' "$1" | grep -v '^\[DONE\]' | jq -rj 'if .error or .type == "error" or .type == "response.failed" then error("stream error") else
            (.choices[0]?.delta?.reasoning_content?, .choices[0]?.delta?.content?, .delta?.thinking?, .delta?.text?,
                (if .type == "response.output_text.delta" or .type == "response.reasoning_summary_text.delta" then .delta else empty end)) // empty end'
    else cat "$1"; fi
}

jq -n --arg m "$model" --rawfile png "$out/png" '{model: $m, temperature: 0, max_tokens: 200, messages: [{role: "user", content: [
    {type: "image_url", image_url: {url: ("data:image/png;base64," + $png)}}, {type: "text", text: "What is in this picture?"}]}]}' > "$out/chat"
jq --rawfile png "$out/png" '.messages[0].content[0] = {type: "image", source: {type: "base64", media_type: "image/png", data: $png}}' "$out/chat" > "$out/messages"
jq '{model, temperature, max_output_tokens: 200, store: false, input: [{role: "user", content: [
    {type: "input_image", image_url: .messages[0].content[0].image_url.url}, {type: "input_text", text: "What is in this picture?"}]}]}' "$out/chat" > "$out/responses"
jq -n --arg m "$model" '{model: $m, temperature: 0, max_tokens: 64, messages: [{role: "user", content: "Count from 1 to 20."}]}' > "$out/text"

# A text request runs beside the image requests and must finish either way.
post chat/completions "$out/text" "$out/text.out" > "$out/text.status" & text=$!
for route in chat/completions messages responses; do
    for stream in false true; do
        jq --argjson s "$stream" '.stream = $s' "$out/${route%%/*}" > "$out/body"
        status=$(post "$route" "$out/body" "$out/reply")
        if [[ $want == refuses ]]; then
            [[ $status == 400 ]] && grep -q "tensor group" "$out/reply" || fail "$route stream=$stream: HTTP $status, not the named 400" "$out/reply"
        elif [[ $status != 200 ]] || ! answer "$out/reply" | grep -qi robot; then
            fail "$route stream=$stream: HTTP $status, or an answer that does not name the robot" "$out/reply"
        fi
    done
done
wait "$text"
[[ $(< "$out/text.status") == 200 ]] || fail "the text request beside the images" "$out/text.out"
[[ $(post chat/completions "$out/text" "$out/text.out") == 200 ]] || fail "a text request after the images" "$out/text.out"
echo "PASS: images $want on 3 routes, streamed and not, with text beside and after"
