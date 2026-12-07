---
name: mlx-serve
description: Hook an app, game or script up to the local mlx-serve server for LLM chat, embeddings, image, speech, music, sound effect, video and 3D generation, and d1/Clef typed decisions, or make a whole film or music video on this Mac. Use when code should call mlx-serve or the user wants a video, song, pictures or game assets made locally.
---

# mlx-serve

mlx-serve runs MLX models on this Mac behind one HTTP port: OpenAI, Anthropic and
Ollama compatible chat, plus native endpoints for images, speech, music, sound effects, video,
3D and decisions. Everything below is plain HTTP + JSON, so any language works.

## Connect

- Base URL: `$MLX_SERVE_URL` when set, else `http://127.0.0.1:11234`. Make it a
  config value or env var in the code you write, never a hardcoded LAN IP.
- Auth: none from this Mac. A server started with `--api-key` wants
  `Authorization: Bearer <key>` from other machines; a 401 means that.
- CORS is open (`Access-Control-Allow-Origin: *`): a browser game can call it
  directly.
- Up? `curl -s "$MLX_SERVE_URL/health"`

## Pick models from `/v1/models`, never guess ids

```sh
curl -s "${MLX_SERVE_URL:-http://127.0.0.1:11234}/v1/models" \
  | jq -r '.data[] | "\(.id)\t\(.capabilities | join(","))\t\(.state)"'
```

Each row has `id` (like `org/name`), `capabilities`, `state` (`ready`,
`unloaded`, `remote`) and `context_length`. Choose by capability:

| capability | endpoint | details |
|---|---|---|
| `chat` | `POST /v1/chat/completions` (also `/v1/messages`, `/v1/responses`) | chat.md |
| `embeddings` | `POST /v1/embeddings` | chat.md |
| `image` | `POST /v1/images/generations`, `POST /v1/images/edits` | media.md |
| `audio` without `music` or `sound` | `POST /v1/audio/speech` (TTS) | media.md |
| `music` | `POST /v1/audio/music-generations` | media.md |
| `sound` | `POST /v1/audio/sound-generations` (sound effects) | media.md |
| `transcription` | `POST /v1/audio/transcriptions` (speech to text, word times, subtitles) | media.md |
| `video` | `POST /v1/video/generations` | media.md |
| `3d` | `POST /v1/3d/generations` | media.md |
| `decisions` | `POST /v1/decisions`, `POST /v1/systemone` | decisions.md |

Read the linked file (next to this one) before writing client code for that
endpoint. If no model has the capability the user needs, say so and tell them to
download one in the MLX Core app (Models). Do not invent an id.

3D has a default: Idol, the `3d` row whose id contains `Idol` (about 3 GB). Use it unless the user
names another 3D model. If no listed `3d` model is Idol, stop and tell the user to download it (MLX Core:
Models > Media > 3D, or `mlx-serve pull ddalcu/Idol-MLX-Serve-8bit` and then `POST /v1/models/rescan`);
do not substitute another 3D model.

## Recall (`--recall`, optional)

Some servers run with `--recall`: a persistent record of the token ids of what
the server has read and written, so re-sent prompts, regenerated replies and
re-copied boilerplate decode faster. THE RECORD STORES EVERY PROMPT AND REPLY
— token ids decode back into their exact text, so treat it like the
conversations themselves. If the user asks about it: `GET /v1/recall` reports
each record (ids held, landing rates, whether it is writing or read-only);
`DELETE /v1/recall` empties the records (a record another server holds, or a
`--recall-read-only` server, refuses). With an API key active the record
serves loopback requests only, unless the operator passed `--recall-shared`.
It is OFF unless the operator started the server with the flag.


## Living Weights (`--slide`, optional)

Servers started with `--slide` (which requires an API key) can learn new facts
directly into MoE shared-expert pocket weights on disk:
- `POST /v1/slide/learn` (`{"text": "...", "questions": [...]}`) teaches one or
  more sentences via SSE (`learning`, `progress`, `learned`, `[DONE]`).
- `GET /v1/slide/graph` returns the learned fact graph and per-layer neuron
  placements.
- `DELETE /v1/slide/fact/{id}` zeros a fact's neurons in-place and removes it
  from the graph.
- `GET /slide` serves the interactive Living Weights web UI.
CLI tools: `mlx-serve slide status|init|learn|audit|rollback <model-dir>`.
## Loading and memory

- Any request names its model with `"model": "<id>"`. An unloaded model loads on
  the first request, which can take seconds to minutes.
  `POST /v1/load-model {"model": "<id>"}` pre-warms one;
  `POST /v1/unload-model {"model": "<id>"}` frees it. While a load runs,
  `GET /v1/load-progress` lists each loading model's `phase`, `done`/`total`
  and `eta_s`.
- Everything runs on ONE machine and ONE GPU: the chat model you are running on,
  the image, 3D and sound models all share its memory. A 503 `out_of_memory`
  means unload something first. Not every overfill is refused: three models
  packed to the edge make Metal fail mid-job instead, so keep ONE media model
  loaded at a time and unload it before loading another kind (gen.mjs does).
- Generation runs on one inference thread and chat shares the GPU with it: a
  3-minute video render stalls chat replies for 3 minutes, and chatting while
  media renders squeezes both. Run asset generation as its own step and wait
  for it, never alongside your own coding turns. Decisions and embeddings are
  milliseconds.

## Films and music videos

Making a video (music video, trailer, release or story film)? Read film.md first: a YuE2 song is the
spine, `gen.mjs` makes the pictures, clips and sound effects, and `film.mjs` (Node 18+) times every cut
to the sung words and renders it.

## Rules for apps and games

- Building a 3D game or scene? Read games.md first: movement, foliage and lighting rules,
  and `gen.mjs` (next to this file, Node 18+), which generates and post-processes every
  asset from one `assets.json` (`node gen.mjs help`).
- Generate media AHEAD of time, as a step you wait for (one GPU, shared with
  the chat model you run on; never in parallel with your own work), never on
  the frame or input path. Cache results on disk keyed by model + prompt + seed + size, and
  ship the cache (or regenerate lazily) instead of calling on every run.
- Rough cost on Apple Silicon: image 5-60 s, speech about real time or faster,
  sound effects about a second, music 30 s to minutes, 3D 1-5 min, video minutes. Set client timeouts to
  match (10+ minutes for video), and keep the game playable while waiting.
- Send `"seed"` for reproducible assets.
- Long jobs: send `"stream": true` and read the SSE `progress` events to drive a
  progress bar. See media.md.
- Errors are JSON: `{"error": {"message": "..."}}` with a 4xx/5xx status. The
  message names the bad field. Show it; never retry a 400 unchanged.
- Keep the server's own URL and model ids in one config module so the user can
  swap models without touching game code.

## Smoke test

```sh
BASE="${MLX_SERVE_URL:-http://127.0.0.1:11234}"
IMG=$(curl -s "$BASE/v1/models" | jq -r '[.data[] | select(.capabilities | index("image"))][0].id')
curl -s "$BASE/v1/images/generations" -H 'content-type: application/json' \
  -d "{\"model\":\"$IMG\",\"prompt\":\"pixel art treasure chest on a plain white background\",\"size\":\"512x512\",\"seed\":7}" \
  | jq -r '.data[0].b64_json' | base64 -d > chest.png
```
