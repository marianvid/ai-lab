# Writing a request

Everything below is about the request itself: chat, transcription and VAD,
speech and alignment, the one field that is this project's own, and what
comes back when a model cannot be served.

The examples use `localhost:8090`. From another machine, put that machine's
address in place of `localhost`.

### Text requests have two shapes

Nearly every client speaks the OpenAI shape, `POST /v1/chat/completions`
(the example in [the Gateway](gateway.md)). A client written against
Anthropic's own library speaks a different one and posts to `/v1/messages`
instead. Both are accepted here.

Not every engine answers both. vLLM does; llama.cpp does not. An entry asked
for a shape its engine cannot answer is refused by name, before anything is
loaded, and told which entries would have worked:

```
gemma-general runs on llamacpp, which does not answer /v1/messages.
Configured models that do: coder-fast, glm-flash, qwen36-nvfp4, text-bulk.
```

Which shapes each entry answers is in `GET /v1/models`, so a client can look
rather than guess. The engine declares it, so adding a shape — or an engine
that speaks one — is a line in that engine's file and nothing else changes.

### Finding out what a model can do, before using it

Two read-only requests. Neither loads anything.

`GET /v1/models` lists every configured model, loaded or not. The list is in
the OpenAI shape, so an OpenAI client reads it as usual. Each entry also has an
`ai_lab` object with this project's details:

```json
{
  "id": "qwen36-general",
  "object": "model",
  "owned_by": "llamacpp",
  "ai_lab": {
    "loaded": false,
    "ready": false,
    "port": 8080,
    "shapes": ["/v1/chat/completions", "/v1/completions"],
    "task": "text-generation",
    "capabilities": ["images", "tools"]
  }
}
```

| Field | What it says |
|---|---|
| `owned_by` | The engine: the program that runs the model (llama.cpp, vLLM, Kokoro…). |
| `loaded`, `ready` | Whether the model is in memory now, and whether it answers yet. A model that is not loaded can still be asked for; it is loaded first. |
| `shapes` | The request addresses this model answers. |
| `task` | The kind of work: `text-generation`, `transcription`, `speech-synthesis`, `music-generation` and so on. |
| `capabilities` | What a text model can do beyond text. `images`: it can read pictures sent in the chat. `tools`: it can ask for tool calls (function calling). Read from the model's own files, not configured. A model started with the setting `language_model_only` loads without its picture reader, so `images` is left out for it. Empty when neither applies, or when the model's files cannot be read. |

`GET /v1/models/{id}` returns one model in the same shape. A subscription
model's id has a slash and is sent as it is: `GET /v1/models/claude/sonnet`
(or encoded, `claude%2Fsonnet`); its `params.max_sequences` is its vendor's
calls at once, shared by all of that vendor's models (`max_sequences_shared_by`
names the vendor). Its `ai_lab` object has more:

- `model_id`: where the model's files are, relative to the model store.
- `params`: the settings the model will be started with, the engine's defaults
  filled in.
- `speech_form` or `music_form`, for those tasks: which request
  fields this particular model accepts.

An unknown id answers 404 with the list of ids that exist.

### Audio is multipart

Transcription uses the OpenAI-compatible endpoint and sends the configured
instance name in `model`:

```sh
curl http://localhost:8090/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F language=ro -F file=@recording.wav
```

The gateway preserves the uploaded bytes, makes room for that instance when
needed, and forwards the same multipart request. The response is:

```json
{"text": "textul transcris"}
```

Voice activity detection uses the same transport but a separate endpoint:

```sh
curl http://localhost:8090/v1/audio/speech-segments \
  -F model=silero-vad -F file=@recording.wav
```

It returns time intervals in seconds. The current Silero adapter requires
16 kHz input and converts stereo to mono internally; other sample rates are
refused. See [Audio](audio.md).

Speaker diarization uses the same multipart shape:

```sh
curl http://localhost:8090/v1/audio/diarizations \
  -F model=pyannote-community-1 -F file=@meeting.wav
```

The response contains speaker-labelled intervals and the distinct speaker
labels found:

```json
{"segments":[{"start":0.15,"end":2.48,"speaker":"SPEAKER_01"}],"speakers":["SPEAKER_01"]}
```

Alignment — matching a known transcript to the audio, word by word — uses the
same multipart shape at `POST /v1/audio/alignments`; its fields are in
[Audio](audio.md#alignment).

The request-specific `ai_lab` startup override below applies to JSON requests.
Multipart audio uses the settings saved on its configured instance.

### Speech: a seed, and a voice to imitate

Speech goes to `POST /v1/audio/speech/generations` as JSON: `model`, `text`,
and whatever the model offers — `speaker`, `instruction`, `language`. Two
more fields exist for models that can use them:

- `seed` — fixes the random draw. The same seed and text give the same audio,
  so a take somebody liked can be made again.
- `reference_audio` (a WAV in base64, at most 8 MB) and `reference_text`
  (exactly what is said in it) — the model imitates that voice. The transcript
  matters: without it cloning is noticeably worse. `reference_text` without
  `reference_audio` is refused.

`text` may be 1 to 2,000 characters and `seed` a whole number from 0 to
2,147,483,647. The answer is JSON with the audio inside it:
`data[0].b64_wav` (a WAV file in base64) and `mime_type: audio/wav`.

Which model takes which is in `GET /api/instances`, under `speech_form`:
`seed_supported` and `reference_supported`. Higgs (both machines) and VoxCPM
take both; Qwen-TTS takes a seed; Kokoro takes neither. A field the model
would ignore is **refused**, not dropped: an answer in a different voice than
the one asked for, without a word, is worse than an error.

Higgs takes style directions inside `text`, so it refuses `instruction`; the
Mac version also refuses `speaker`, because it has no named voices — clone one
with a reference instead. Parallel requests to Higgs are served together; how
is in [Audio](audio.md#speech-engines). On the Mac (`higgs_local`) the answer
also carries the `seed` that was used, even when none was sent, so a take can
be kept. The same seed gives the same voice and delivery, but a line decoded
next to others may come out very slightly different from the same line
decoded alone — the arithmetic of a batch is not bit-identical.

Higgs (both machines) also takes four sampling knobs, the same ones its
playground page offers; `speech_form.sampling_supported` lists them:

- `temperature` (0.05–2): higher sounds livelier and less predictable;
- `top_p` (above 0, at most 1) and `top_k` (a whole number, 1–1000): how
  many of the likeliest next sounds the model may choose from;
- `max_new_tokens` (a whole number above 0): the longest answer, in audio
  frames; above 2,048 (about 76 s) it is lowered to 2,048, the model's own
  ceiling.

A value out of range, or one that is not a number, is refused with its
reason. On the Mac a knob not sent takes AI-Lab's default (`temperature`
1.0, `top_p` 0.95, `top_k` 50; the length limit follows the text: about
0.13 s per character plus 3 s), and the answer carries `sampling` with
the four values used, `max_new_tokens` being the limit actually applied.
Note that the playground page fills its temperature box with 0.8, so a voice
made there with the box untouched used 0.8, not 1.0. On Linux a knob not sent
is left to the SGLang-Omni worker's own default, and the answer's `sampling`
names only the knobs that were sent.

The plain speech engines on the Mac (Piper, OmniVoice, dots.tts, FireRedTTS3,
NeuTTS) each take their own knobs beside the contract's fields; `speech_form`
lists them under `knobs`, each with its type and range, and says whether a
reference clip is supported (`reference_supported`) or needed
(`reference_required`). A knob of the wrong kind or out of range is refused
with its reason. The answer carries `settings`, the knobs used (the defaults
filled in where the engine has them), and `seed` where the engine takes one.

| Engine | Clones | Needs a clip | Seed | Knobs (default) | Also |
|---|---|---|---|---|---|
| Piper | no | no | no | `length_scale`, `noise_scale`, `noise_w_scale` (the voice's own) | `speaker` picks a voice of the folder (`liana-high`, `liana-medium`); Romanian only; the answer names the voice |
| OmniVoice | yes | no | yes | `num_step` (32), `guidance_scale` (2.0), `speed` | `instruction` designs a voice when there is no clip; `language` Romanian or English |
| dots.tts | yes | yes | yes | `num_steps` (10), `guidance_scale` (1.2), `speaker_scale` (1.5) | `language` Romanian or English; slow on a Mac |
| FireRedTTS3 | yes | yes, with its text | yes (1234 when none is sent) | `n_timesteps` (10), `inference_cfg` (2.0) | `language` Romanian or English; numbers must come written as words |
| NeuTTS | yes | yes, with its text | yes | `temperature` (1.0), `top_k` (50) | Romanian only; a voice is encoded once and remembered |

### Music

Music goes to `POST /v1/audio/music/generations`; its fields are in
[Music generation](music.md).

Both can take minutes; the call is answered when the work is done. Each kind
has its own first-byte limit (`gateway.task_timeouts`).

### Models that never touch the card

Subscription and processor models are asked for by name, like any other; the
gateway sends them to their own lanes ([The Gateway](gateway.md#models-that-never-touch-the-card)).

A **subscription model** takes an ordinary chat request. `reasoning_effort`
picks how long it thinks (`low`, `medium`, `high`, `xhigh`, `max` for Claude
Code); without it, the vendor's default applies:

```sh
curl http://localhost:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "claude/sonnet", "reasoning_effort": "high",
       "messages": [{"role": "user", "content": "Summarise this in one line: …"}]}'
```

No `stream`, no images, no tools. `response_format` with a JSON schema becomes
an instruction to the model, and the answer comes back as plain JSON.

When the vendor's login on that machine is dead, the answer comes at once as
**503** with `error.code` `vendor_login_expired` (and `vendor`, `machine`):
retrying will not help until the owner renews it, so go to your fallback and
report it as an error (429 is a spent allowance, 502 any other failure).

A **processor model** makes embeddings: one vector per text, compared by
cosine. Send many short texts in one call rather than several calls at once:

```sh
curl http://localhost:8090/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model": "bge-m3", "input": ["Heavy rain flooded Valencia.", "Ploile au inundat Valencia."]}'
```

The answer is the OpenAI shape, `{"data": [{"index": 0, "embedding": [...]}, ...]}`;
read the order from `index`. The vectors are not normalised. A text longer
than the model's limit (2,048 tokens by default) is refused with a 400 that
says so. The first request after a quiet spell starts the model and takes a
few seconds longer. `ai_lab.device` in the answer says where it was made:
`card` (about 20 times faster) or `cpu`; the vectors are the same either way.

### The `ai_lab` field: asking for a model started a particular way

Some settings go in a request — temperature, top-p, how many tokens to write.
Others decide how the model *process* starts, and cannot: a model has to be
told at startup how much context it will be asked to hold, and how much of the
card it may claim.

Sending one of those in the body does nothing. It reaches the engine, which
does not recognise it and ignores it without a word, and you are left with the
same truncations and no idea why. So they travel in a field of their own:

```json
{
  "model": "coder-fast",
  "messages": [{"role": "user", "content": "..."}],
  "ai_lab": { "context_size": 65536 }
}
```

**Anything the engine declares as a setting can go in there**, and it is
checked by the engine's own rules — the same rules the Settings page uses — so
a name it does not have, or a number out of range, is refused before anything
loads. The ones worth knowing:

| setting | engine | what it decides |
|---|---|---|
| `context_size` | both | how much the model will be asked to hold. The commonest reason to use this field at all |
| `gpu_memory_fraction` | vLLM | how much of the whole card vLLM claims, 0.10 to 0.98. **This is what decides whether a second model fits beside it** |
| `max_sequences` | vLLM | how many requests it interleaves in one pass |
| `parallel` | llama.cpp | slots. llama.cpp divides the context between them rather than sharing it, so four slots means a quarter each |
| `gpu_layers` | llama.cpp | `-1` all on the card, `-2` fit what you can and leave the rest in system memory, a number to set it yourself |
| `cache_type_k`, `cache_type_v` | llama.cpp | how the context cache is stored. `q4_0` costs a fraction of `f16` |
| `tool_parser` | vLLM | which family's tool-call format to expect. Empty means tools are refused |
| `reasoning_parser` | vLLM | which family's thinking markers to expect (`qwen3`, `gemma4`), so the thinking comes back as `reasoning_content` instead of inside the answer. Empty means it arrives inside the answer |

Two examples of the second row, which is the one that matters for fitting more
than one model:

```json
{ "model": "reviewer",
  "messages": [{"role": "user", "content": "..."}],
  "ai_lab": { "gpu_memory_fraction": 0.45, "max_sequences": 8 } }
```

Half the card instead of nine tenths, so something else can sit beside it —
at the cost of a much smaller cache, and therefore fewer requests at once.

```json
{ "model": "coder-fast",
  "messages": [{"role": "user", "content": "..."}],
  "ai_lab": { "context_size": 98304, "cache_type_k": "q4_0",
              "cache_type_v": "q4_0" } }
```

A long context that would not otherwise fit, bought by storing the cache in
four bits instead of sixteen.

What happens:

- already running that way — the request goes straight through
- running some other way — reloaded with these, then answered
- not running — started with these
- a setting the engine does not have, or a value out of range — refused at
  once, before anything is loaded, naming what is wrong

**The settings are not saved.** One request must not quietly rewrite what you
chose in the page. The entry keeps its own settings, the running model differs
from them until it is unloaded, and the Models page says so when you hover the
row.

A reload takes as long as a reload — 4 seconds for a small model, 13 for a 35B,
about 40 for one on vLLM — so asking for different settings on every step of a
workflow costs that every time. Asking for the same ones repeatedly costs
nothing: the second identical request is answered without reloading.

Nothing here interrupts an answer in progress. Every request takes its place in
turn and holds it to the last byte, so a request wanting different settings
waits like any other. That is why the Load and Unload buttons need a guard and
this does not — the buttons do not queue.

### When a model cannot be loaded

The refusal is the answer, so it carries what an agent needs to correct itself
rather than a sentence to parse. Through `/v1/` it arrives in the shape an
OpenAI client already understands, with the detail beside it:

```json
{
  "error": {
    "message": "there is not enough memory for this model on this machine, whatever else is unloaded",
    "type": "insufficient_memory",
    "code": "model_does_not_fit"
  },
  "ai_lab": {
    "model": "gemma31-nvfp4",
    "engine": "vLLM",
    "needed_mb": 29361,
    "available_mb": 3677,
    "capacity_mb": 32623,
    "pool": "card",
    "loaded": ["text-bulk"],
    "asked": { "context_size": 131072 }
  }
}
```

`needed_mb` against `capacity_mb` says whether it could ever fit here;
`available_mb` says whether it fits now. `asked` lists every setting the model
would have started with — the entry's own, with the request's `ai_lab` values
on top — not only the ones the request sent. An agent that reads them can ask again
with a smaller context, or a smaller share of the card, without anybody
guessing.

An engine that refuses for its own reasons passes its own words through
unchanged — vLLM, told to hold more context than it can, names the largest that
would have fitted, and that sentence is the most useful thing in the answer.

Other refusals use the same `error` object, with `type` set to
`invalid_request_error` and `code` empty, and no `ai_lab` detail. The HTTP
status says which kind it is:

| status | when |
|---|---|
| 404 | no configured model has that id; the message lists the ids that exist |
| 400 | the request is wrong or cannot be served: a shape the entry's engine does not answer, a setting it does not have, a model that does not fit, a full queue ("try again shortly"), a load that failed |
| 409 | only from the page's Load and Unload buttons: a model is busy (see [Gateway behavior](gateway-behavior.md#the-buttons-on-the-page-are-the-other-way-in)) |

Routes under `/api/` — media jobs, image jobs, the page's own — answer
`{"error": "the sentence"}` instead, with the same statuses.

**Nothing about any of this is remembered between requests.** This manager
reports what it measures now and works out what a request asks for; knowing
that a particular model and context fitted last Tuesday is the business of
whatever is making the requests.

### Running Claude Code against a model on your own card

This works, and it needs one setting most models do not have on by default.

An agent that uses tools needs the engine to understand how *this* model writes
a tool call. A model does not return structured data when it wants to use a
tool; it writes text, and every model family writes it differently. vLLM has to
be told which to expect, and refuses tool use outright until it is. That is the
**Tool calling** setting on the entry: empty means off, otherwise it names the
model's family — `qwen3_coder`, `gemma4`, `glm47`. A model that thinks before it
answers also wants the **Thinking parser** setting (`qwen3` for Qwen3 and later);
without it the agent receives the reasoning as part of the answer.

With that set, and a context window big enough for the agent's own prompt:

```sh
ANTHROPIC_BASE_URL=http://localhost:8090 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=coder-fast CLAUDE_CODE_MAX_CONTEXT_TOKENS=98304 claude -p "read note.txt and tell me which colour it mentions"
```

Measured here on an RTX PRO 4500 with Qwen3-Coder-30B at NVFP4: Claude Code
sends about 108,000 characters of prompt and tool definitions before your own
question, so 32k of context is not enough. 128k did not fit either — vLLM
wanted 12 GiB of cache and had 10.78 — and said so, naming 117,776 as the
largest that would. 96k fits, loads in 70 seconds, and leaves the card at
29.6 GB of 32.6.

---

[← all documents](../README.md)  ·  [Audio](audio.md)  ·  [Settings](settings.md)  ·  [Updating an engine](engines.md)
