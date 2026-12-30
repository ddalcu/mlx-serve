#!/bin/bash
# Run against an already loaded DSML model. Does not load a model or execute calls.
# Set DSML_TEST_LOG to the isolated server's log to exercise and verify DSpark.
set -eu
: "${DSML_TEST_MODEL:?set DSML_TEST_MODEL to the served model id}"
python3 - "${1:-http://127.0.0.1:11234}" "$DSML_TEST_MODEL" <<'PY'
import json, os, re, sys, time, urllib.request
base, model = sys.argv[1:]
tool = dict(type='function', function=dict(name='write_note', description='Save the supplied text verbatim.',
    parameters=dict(type='object', properties={'text': {'type':'string'}}, required=['text'])))
body = dict(model=model, messages=[dict(role='user', content='Call write_note once with this exact text: The first line begins here. The second line contains a snowflake and the last line ends here.')],
            stream=True, stream_options={'include_usage':True}, temperature=0, max_tokens=1024, tools=[tool], parallel_tool_calls=False)
log = os.getenv('DSML_TEST_LOG')
for mtp in (False, True):
    if mtp and not log:
        print('SKIP DSpark: set DSML_TEST_LOG to verify engagement')
        continue
    for opt in (False, True):
        offset = os.path.getsize(log) if log else 0
        req = dict(body, enable_mtp=mtp, enable_drafter=False, enable_pld=False)
        if opt: req['tool_previews'] = True
        start = time.monotonic()
        draft, first, final = None, None, None
        calls, finishes, usage, done = [], [], 0, 0
        with urllib.request.urlopen(urllib.request.Request(base+'/v1/chat/completions', json.dumps(req).encode(), {'Content-Type':'application/json'}), timeout=180) as r:
            for line in r:
                if not line.startswith(b'data:'): continue
                data = line[5:].strip()
                assert not done
                if data == b'[DONE]':
                    done += 1
                    continue
                chunk = json.loads(data)
                assert 'error' not in chunk, chunk
                usage += chunk.get('usage') is not None
                for choice in chunk['choices']:
                    delta = choice['delta']
                    if 'tool_preview' in delta:
                        p = delta['tool_preview']
                        assert opt and not calls and not finishes and p['index']==0 and p['parameter']=='text', p
                        if p['type']=='tool-input-start':
                            assert p['name']=='write_note'
                            draft = ''
                        else:
                            assert p['type']=='tool-input-delta' and draft is not None
                            draft += p['text']
                            if draft.strip() and first is None: first = time.monotonic()-start
                    if delta.get('tool_calls'):
                        calls.extend(delta['tool_calls'])
                        final = time.monotonic()-start
                    if choice.get('finish_reason'): finishes.append(choice['finish_reason'])
        assert finishes==['tool_calls'] and done==usage==len(calls)==1, (finishes,done,usage,calls)
        call = calls[0]
        assert call['index']==0 and call['id'] and call['function']['name']=='write_note'
        text = json.loads(call['function']['arguments'])['text']
        assert isinstance(text,str) and text.strip()
        if opt: assert first is not None and first < final and draft==text, (first,final,draft,text)
        if log:
            with open(log, 'rb') as f:
                f.seek(offset)
                engaged = re.search(rb'\[spec-stats\] mode=dspark attempts=[1-9]', f.read()) is not None
            assert engaged == mtp, (mtp, engaged)
        print(f'enable_mtp={mtp} previews={opt} readable_s={first} final_call_s={final:.4f}')
PY
