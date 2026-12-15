# mlx-serve decisions (d1, Clef): `POST /v1/decisions`

A decision model (capability `decisions`) answers typed questions about a STATE
with probabilities instead of free text. Use it for game logic an LLM is too
slow or too unpredictable for: NPC intent, dialogue routing, moderation, "is
the player stuck", "which quest fits this situation", difficulty scoring. It
never generates text; pair it with a chat model when you also need words.

Two families share this endpoint (also available as `POST /v1/systemone`):

- **d1** (model type `d1`): LiquidAI's decision models. `LiquidAI/d1-2B-MLX-8bit`
  (~2.5 GB, LFM3) reads up to 16 questions in one forward and adds multiple
  choice and number estimates; `LiquidAI/d1-3B` (bf16, ~6 GB, LFM2.5-VL) reads
  one question at a time. d1-2B also takes up to 16 `images` (base64 or data
  URIs); `audio` and `video` are a 400, and so are images on D1-3B. A choice's or score's `confidence` is the chosen option's
  probability. Int8 (torchao) packs are refused by name.
- **Clef / Clef-Flash** (model type `clef`): jointly score all questions over
  text and optional images. MLX 4-bit and 8-bit packs are supported.

`GET /v1/models` shows which one a model is in `meta.architecture`; use whichever is installed.

## Request

```json
{
  "model": "<id with the decisions capability>",
  "state": "The player has died 5 times at the bridge and keeps jumping into the river.",
  "questions": {
    "stuck":   {"type": "noul",   "instructions": "Is the player stuck?"},
    "hint":    {"type": "choice", "instructions": "Which hint helps most?",
                "criteria": {"grapple": "the grappling hook crosses gaps",
                             "timing": "wait for the log to float past",
                             "none": "no hint needed"}},
    "frustration": {"type": "score", "instructions": "How frustrated is the player?",
                    "criteria": ["calm", "annoyed", "angry", "rage-quitting"]}
  }
}
```

- `state`: a string, or any JSON object/array (serialized for the model, so pass
  your game state struct as is; keep it relevant and small).
- `questions`: object keyed by your own ids, answered in request order. Max 64
  per request; batch related questions into one call.
- `type`:
  - `noul`: yes/no. Optional `criteria: {"false": "...", "true": "..."}`
    describing each side.
  - `choice`: pick one label. `criteria` is a list of unique labels, or an
    object `{label: description}` (descriptions improve accuracy). Clef requires
    the object form; use `null` for labels without descriptions.
  - `score`: ordinal scale. `criteria` is a list from low to high; items may be
    strings or objects.
  - d1-2B only: a `choice` with `"multiple": true` answers yes or no per option;
    `number` with `"range": [low, high]` (optional `step`, `unit`) estimates a
    value. `text`, `date`, `box` and a `number` without a range are a 400.
- `instructions`: the question, in plain words. d1 requires it; Clef accepts a
  question without it, but always send it.
- Clef accepts `images`, an array of base64 strings or image data URLs (up to
  16). Remote image URLs, videos and `media_kwargs` are rejected. Its context
  limit is 16,384 tokens: the state is truncated by default, preserving the
  schema. Set `truncate: false` to reject an oversized state instead.

## Images

- `images`: up to 16 base64 strings or `data:image/...;base64,` URLs, at the
  top level of the body. Remote URLs are a 400; they are never fetched.
- A Qwen4 chat model with its vision tower loaded also answers decisions on its
  own weights, and takes `images` in every request shape. In the OpenAI shape
  (`questions` an array, `input` an array of items), an `input_image` part
  (`{"type": "input_image", "image_url": "data:image/png;base64,..."}`) in a
  message's `content` or a tool output's `output` adds its image too; the
  transcript marks it `[image N]`, N counting the top-level `images` first. A
  question's `instructions` cannot carry an image: every question sees them all.
- `POST /v1/systemone/image` takes the same decision as `multipart/form-data`:
  the JSON body in a `request` part and the pictures as `image` file parts (up to
  16, in form order), so a browser can send a canvas blob without base64:

```js
const form = new FormData();
form.append("request", JSON.stringify({ model, state, questions }));
form.append("image", await canvas.convertToBlob(), "board.png");
const answer = await (await fetch(`${BASE}/v1/systemone/image`, { method: "POST", body: form })).json();
```

## Response

```json
{"model": "...",
 "answers": {
   "stuck": {"type": "noul", "confidence": 0.93, "action": {"act_probability": 0.88}, "noul": 0.93},
   "hint":  {"type": "choice", "confidence": 0.71, "action": {"act_probability": 0.8},
             "choice": "timing", "probabilities": {"grapple": 0.2, "timing": 0.77, "none": 0.03}},
   "frustration": {"type": "score", "confidence": 0.52, "action": {"act_probability": 0.6},
                   "score": 2.1, "legend": {"0": "calm", "1": "annoyed", "2": "angry", "3": "rage-quitting"},
                   "probabilities": {"0": 0.05, "1": 0.2, "2": 0.4, "3": 0.35}}
 },
 "usage": {"input_tokens": 142, "output_tokens": 0}}
```

- `noul`: probability of true. `choice`: the argmax label plus every label's
  probability. `score`: expected index on the scale (0 = first criterion).
- d1-2B: a multiple choice answers `{"type": "choice", "choices": [labels at
  0.5 or above], "probabilities": {label: P(yes)}}`; an estimate answers
  `{"type": "number", "number": median, "interval": [p10, p90], "unit": ...}`.
- `confidence` (0-1) says how sure the model is; `action.act_probability` is
  its probability that the answer is safe to act on rather than escalate. Gate
  game behavior on them: act above a threshold you tune, fall back to a default
  below it.
- d1 and Clef answers have no `action`, and their `noul` answers no `confidence`; gate
  on the probability itself (`noul`, or the chosen label's probability).
- The numbers are illustrative; always read them from the response.

## Usage notes

- Fast enough for per-event calls (NPC turn, room enter, chat message), not per
  frame. Debounce and cache by state hash. d1-3B answers questions one after
  another, so its request time grows with the number of questions.
- Same state + same questions = same answers. Change the wording of
  `instructions` or add criteria descriptions to steer it, then re-test.
- Errors are 400s naming the problem (`"type" must be one of: choice, score,
  noul, number`, `choice 'criteria' must be ...`).
