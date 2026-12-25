#!/bin/bash
# Argument fragments, block order and the default behaviour against a local Qwen server. No tool is executed.
set -eu
source "$(dirname "$0")/lib/server.sh"
model="${1:?Qwen model directory}"
port="${2:-11264}"
tmp=$(mktemp -d)
trap 'srv_stop "${pid:-}"; rm -rf "$tmp"' EXIT
if lsof -nPiTCP:"$port" -sTCP:LISTEN; then exit 1; fi
MLX_SERVE_EAGER_TOOL_INPUT=0 MLX_SERVE_RAW_DUMP_FILE="$tmp/raw" "${BINARY:-./zig-out/bin/mlx-serve}" \
    --model "$model" --serve --port "$port" --ctx-size 8192 --log-level debug >"$tmp/server.log" 2>&1 &
pid=$!
srv_wait_health "http://127.0.0.1:$port" 180 2 || { tail "$tmp/server.log"; exit 1; }

python3 - "$(basename "$model")" "$port" "$tmp/raw" <<'PY'
import json, re, sys, time, urllib.request

model, port, dump = sys.argv[1:]
body = ''.join(f'line {i}: "你好" and a backslash \\ here.\n' for i in range(1, 25))
offset = 0
for eager, thinking in ((False, False), (True, False), (False, True), (True, True)):
    tool = dict(name='Write', description='Write the complete file', input_schema=dict(
        type='object', properties={k:dict(type='string') for k in ('file_path','content')},
        required=['file_path','content']))
    if eager:
        tool['eager_input_streaming'] = True
    req = dict(model=model, stream=True, temperature=0, max_tokens=2048,
               tools=[tool], messages=[dict(role='user', content='Call Write exactly once to write /tmp/test.txt with this exact text, no markdown:\n'+body)])
    req['thinking'] = dict(type='enabled',budget_tokens=1024) if thinking else dict(type='disabled')
    start = time.monotonic()
    parts, times, blocks = [], [], []
    active = reason = last = None
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/messages', json.dumps(req).encode(), timeout=180) as res:
        for line in res:
            if not line.startswith(b'data:'):
                continue
            e = json.loads(line[5:])
            last = e['type']
            assert last != 'error', e
            if last == 'content_block_start':
                assert active is None and e['index'] == len(blocks), e
                active = e['index']
                blocks.append(e['content_block']['type'])
                if blocks[-1] == 'tool_use':
                    assert e['content_block']['name'] == 'Write'
            elif last == 'content_block_delta':
                assert active is not None and active == e['index']
                if e['delta']['type'] == 'input_json_delta':
                    assert blocks[active] == 'tool_use'
                    parts.append(e['delta']['partial_json'])
                    times.append(time.monotonic()-start)
            elif last == 'content_block_stop':
                assert active == e['index']
                active = None
            elif last == 'message_delta':
                reason = e['delta']['stop_reason']
    assert last == 'message_stop' and active is None and reason == 'tool_use' and blocks.count('tool_use') == 1, (last,reason,blocks)
    args = json.loads(''.join(parts))
    print(model, eager, blocks, len(parts), 'first/last seconds', round(times[0],3), round(times[-1],3), flush=True)
    assert args['file_path'] == '/tmp/test.txt' and len(args['content']) > 400 and '你好' in args['content'] and chr(92) in args['content'], args
    if eager:
        assert len(parts)>2 and times[-1]-times[0] > 0.1 and '你好' in parts[0]
    else:
        assert len(parts)==1
    # Two samples of one prompt may differ, so compare with the raw text of this same generation.
    with open(dump,'rb') as f:
        f.seek(offset)
        assert f.readline() == b'\n'
        sizes = re.fullmatch(rb'===MLX_RAW_DUMP tools=(\d+) raw=(\d+)===\n', f.readline())
        f.read(int(sizes[1]))
        raw = f.read(int(sizes[2])).decode()
        offset = f.tell()
    expected = {key: value.removeprefix('\n').removesuffix('\n')
                for key, value in re.findall(r'<parameter=(\w+)>(.*?)</parameter>', raw, re.S)}
    assert args == expected, (args, expected)
PY
