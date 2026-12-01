# More context on the same GPU: switching the KV cache from 16-bit to 8-bit

I run open-weight language models on my own hardware for real work, for example:
- scanning large codebases for targeted information;
- pre-processing and filtering large amounts of text before anything reaches the cloud models, to save their tokens.

Some of this work hit the limit of the GPU's memory. This page tells how I got about 1.6 times more working context out of the same GPU, why it took a day instead of a minute, what it cost in quality and speed, and the bug that was in the way.

This is well outside my own expertise. I did it relying heavily on Claude (Anthropic) for the investigation and the measurements, and every number here was measured on my own hardware.

## The words used here

- **Token:** the unit a language model reads and writes. In English, one token is about three quarters of a word.
- **Context:** the text a model can take into account at once: the request it is answering, plus everything it has written so far.
- **vLLM:** open-source software that runs a model on a GPU and answers requests, many at a time.
- **KV cache:** the part of the GPU's memory where vLLM keeps the context of every request in flight. The model's weights take a fixed share of the memory; the KV cache gets what is left. It is **one shared pool**: requests running at the same time share it, and when fewer requests run, each can use more of it (up to the per-request limit set with `--max-model-len`). When it is full, new requests wait.
- **16-bit, 8-bit:** how many bits each number in the KV cache takes. 16-bit is vLLM's default. 8-bit halves the memory per token, so almost twice as many tokens fit. The model's own weights do not change.
- **NVFP4:** a 4-bit format for the model's weights, native to NVIDIA's newest GPUs. It is what lets a 27-billion-parameter model fit on a 32 GB card in the first place.
- **Kernel (GPU routine):** a small program that runs on the GPU and does one kind of computation, for example multiplying two matrices.
- **CUDA graph:** a recording of a fixed sequence of GPU kernels, made once at startup and replayed at every step, so the CPU does not have to launch each kernel again. vLLM uses it for speed.
- **Reading (prefill, "prompt processing"):** the model taking in the prompt before it writes the first token.
- **Writing (decode, "token generation"):** the model producing the answer, one token at a time, streamed back as it goes.
- **Mixture of experts (MoE):** a model where only a small part of the weights works on each token, so it writes much faster than a dense model of the same size.

## The problem

**The hardware:** one NVIDIA RTX PRO 4500 Blackwell, 32 GB of GPU memory.

**The main model:** Qwen3.8-27B, a dense 27-billion-parameter model, in NVFP4. It serves an automated pipeline that sends up to 16 requests at once, each up to 32,768 tokens.

With the KV cache at 16-bit and 91 % of the GPU's memory given to vLLM, the shared pool held **130,389 tokens**. With 16 requests running, that is about 8,000 tokens each. It was enough for the pipeline as it was, and not enough for anything larger.

## The idea

Store the KV cache at 8-bit (`--kv-cache-dtype fp8`). Half the memory per token, so roughly twice the context, with the same model and the same GPU.

The known cost: rounding every number in the cache to 8 bits can cost some quality. The loss is often reported as small, but that had to be measured on my own work, not assumed.

## What actually happened

1. **It refused to start.** For an 8-bit cache, vLLM needs FlashInfer, a library of fast GPU kernels. vLLM reported FlashInfer as unavailable. The real cause was that the CUDA compiler was not on the path of the process running the model. One path fixed it.
2. **The first start compiles kernels for this GPU.** That compile used more memory than the container was allowed, and it was killed. Fewer parallel compile jobs (`MAX_JOBS=6` instead of 12) fixed it.
3. **With 93 % of GPU memory for vLLM, 222,094 tokens fit.** Under real load it then crashed: 47 MB of GPU memory were left, not enough for the work between requests. I went down to 90 %.
4. **At 90 % it passed every test I wrote,** then froze twice under the real pipeline's load. vLLM stopped producing tokens with requests waiting, and had to be restarted.

## The cause

When FlashInfer is available, vLLM gives it more than the 8-bit cache needs. It also gives it the main matrix multiplications of the model (the "linear" layers).

From there, the failure went like this:
- FlashInfer measures which kernel is fastest for each matrix shape. For some shapes it picked kernels from cuDNN, another NVIDIA library, including kernels cuDNN compiles at run time.
- It keeps the prepared cuDNN plans in a cache of limited size (an LRU cache of 2,048 entries). When that cache is full, it throws the oldest ones away, and cuDNN frees their compiled kernel code with them.
- At startup, vLLM records CUDA graphs. A replayed CUDA graph does not go through Python, so the cache never sees that its plans are still in use, and it can throw them away. Once the freed memory is reused, the next replay launches the wrong code.
- Replaying such a recording either hung the GPU or crashed the process (a segfault in `cuGraphLaunch`).

**Why my own tests never showed it:** the cache only starts throwing plans away after it has seen more than 2,048 different matrix shapes, and a shape depends on the size of the requests being read. My synthetic tests repeated a few request sizes. Replaying one real batch of the pipeline (814 requests, of many sizes) crashed at about request 800, with the same stack the bug report shows.

## The bug report, and the workaround I used

As I found out after hitting it, this is a known FlashInfer bug, reported in detail with a standalone reproduction:

- **The report:** [flashinfer-ai/flashinfer#6237](https://github.com/flashinfer-ai/flashinfer/issues/6237), "Regression of #1349: bounded lru_cache on cuDNN GEMM graph builders frees plans still used by captured CUDA graphs → segfault in cuGraphLaunch". Its reporter's setup was very close to mine: vLLM 0.26.0, an RTX PRO 6000 Blackwell (the same SM120 architecture), an NVFP4 Qwen3.6 model, FP8 linear layers through FlashInfer's cuDNN GEMM, and CUDA graphs. Their engine hung or crashed every 7–9 days.
- **The workaround the reporter gave:** `--linear-backend cutlass` in vLLM. In their test it had **0 failures in 30 hours**, while shrinking the cache to 16 entries made the crash appear within 75–110 seconds.
- **The history, as the report traces it and as the code changes show:** [#1349](https://github.com/flashinfer-ai/flashinfer/pull/1349) (merged 2025-07-29) fixed the same crash by changing the cuDNN GEMM graph builders from `functools.lru_cache(maxsize=128)` to `functools.cache`, which has no size limit. [#2688](https://github.com/flashinfer-ai/flashinfer/pull/2688) (merged 2026-03-18) changed them back to `lru_cache(maxsize=1024)`, and [#2914](https://github.com/flashinfer-ai/flashinfer/pull/2914) (merged 2026-05-01) raised that to `maxsize=2048`. With a limit again, the crash came back.
- **NVIDIA's side:** the same lifetime problem is fixed on cuDNN's side by [NVIDIA/cudnn-frontend#1195](https://github.com/NVIDIA/cudnn-frontend/pull/1195), "Keep execution plans alive for the CUDA graphs recorded from them" (merged 2026-09-23). The report says it is for cudnn-frontend 1.31, and that FlashInfer does not require that version, so users do not get it automatically.
- **The FlashInfer fix:** [flashinfer-ai/flashinfer#6239](https://github.com/flashinfer-ai/flashinfer/pull/6239), which keeps every cuDNN plan used during a CUDA graph recording alive. It was merged into FlashInfer's main branch on 2026-10-28 as commit [`8ee173b`](https://github.com/flashinfer-ai/flashinfer/commit/8ee173b45), which every release from [v0.7.3](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.3) on contains. It was also cherry-picked into [v0.7.2.post1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.2.post1) as commit [`502a656`](https://github.com/flashinfer-ai/flashinfer/commit/502a65682).
- **Possibly the same failure, reported elsewhere** (not confirmed in the report): [vllm-project/vllm#52225](https://github.com/vllm-project/vllm/issues/52225) and [vllm-project/vllm#54331](https://github.com/vllm-project/vllm/issues/54331).

My setup matched every condition the report names, so I used the reporter's workaround rather than patching FlashInfer.

## The fix

The workaround splits the work, which vLLM does not do on its own:
- **FlashInfer only for attention**, the part that reads the KV cache. That is the part the 8-bit cache needs.
- **vLLM's own CUTLASS kernels for the matrix multiplications**, the same ones the 16-bit setup had always used. These do not go through cuDNN's cache.

In vLLM this is one option, `--linear-backend cutlass`, next to `--kv-cache-dtype fp8`. vLLM's startup log then shows `Using CutlassNvFp4LinearKernel for NVFP4 GEMM` and `Using FLASHINFER attention backend`.

With it, the same real batch that crashed ran 814 of 814 requests with no error, and it has stayed stable in every run since.

## The results

### Context (Qwen3.8-27B, 16 requests at once, up to 32,768 tokens each)

| Setting | Shared KV cache | Measured? |
|---|---|---|
| 16-bit, 91 % of GPU memory (before) | 130,389 tokens | measured |
| 8-bit, 93 % | 222,094 tokens, but it crashed under load (before the fix) | measured |
| 8-bit, 90 %, the fixed setup | 199,035 tokens (+53 %) | measured |
| 8-bit, 91 %, in use today | 207,530 tokens (+59 %) | measured |
| 16-bit, 95 % | ~145,000 tokens | estimate |
| 8-bit, 95 % | ~237,000 tokens | estimate |

The 91 % share leaves room on the card for a small embedding model (bge-m3) that runs next to Qwen3.8 at times. Without it, vLLM could get about 95 % of the memory, as the Qwen3.6 setup below does. Each 1 % of the card is worth about 7,300–8,500 tokens of 8-bit cache here (half that at 16-bit), which gives the two estimates. They are not measured: 95 % for Qwen3.8 would have to be checked under real load, like every share above.

### Other models on the same GPU

The same 8-bit setup, with fewer requests at once and much longer context per request, for two mixture-of-experts models. The 16-bit pools of these two were never started; they are half the 8-bit pool, since the weights take the same memory either way.

| Model | Share of GPU memory | Requests at once | Longest request | KV cache, 16-bit (estimate) | KV cache, 8-bit (measured) |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 95 % | 4 | 262,144 tokens | ~460,000 tokens | 919,489 tokens |
| Gemma-4-26B-A4B | 93 % | 4 | 262,144 tokens | ~500,000 tokens | 1,005,469 tokens |

### Reliability

The same real batch that crashed before ran 814 of 814 requests, with no error. During the check, the pipeline's own runs sent 2,465 more requests, and every one was answered.

### Quality

I first ran each of the pipeline's scoring checks twice on 16-bit, to learn how much a score moves between two identical runs (its noise). Then I ran them on 8-bit.

| Check | 16-bit, two runs | 8-bit, fixed setup |
|---|---|---|
| Extracting facts (score) | 0.861, 0.863 | 0.861, 0.862 |
| Screening articles (score) | 0.966, 0.968 | 0.967 |
| Summarising (score) | 0.837, 0.837 | 0.844 |
| Grouping articles into stories (errors out of 950) | 38, 42 | 38 |

No score moved beyond its noise. One score looked 0.0065 lower on 8-bit at first and turned out to be noise, which is why the noise was measured first.

### Speed

On the pipeline's real runs, 8-bit stayed within 3 % of 16-bit.

The figures below were measured on 2026-11-30 and 2026-12-01, on the fixed 8-bit setup, through the same gateway the pipeline uses. Reading and writing were measured **separately**, because a request reading its prompt slows down the others that are writing at the same time:
- **Writing:** prompts of about 60 tokens, answers of exactly 1,024 tokens, streamed. Only the time window in which every request was writing was counted (after the last request's first token, before the first request ended).
- **Reading:** answers of 1 token, so the time is the reading of the prompt. Total prompt tokens divided by the wall time. Each prompt starts with a unique line, so no request reuses another's work.
- Thinking off, temperature 0.7, no speculative decoding.

**Writing, tokens per second, total for all requests:**

| Model | 1 request | 4 at once | 16 at once |
|---|---|---|---|
| Qwen3.8-27B | 38.6 | 141.7 | 505.8 (31.6 per request) |
| Qwen3.6-35B-A3B | 201.9 | 550.7 | — (4 at most) |
| Gemma-4-26B-A4B | 110.8 | 346.8 | — (4 at most) |

**Reading, tokens per second, total for all requests, by the length of each request's prompt:**

| Model | Prompt | 1 request | 4 at once | 16 at once |
|---|---|---|---|---|
| Qwen3.8-27B | 1,000 | 6,049 | 6,435 | 6,497 |
| Qwen3.8-27B | 7,500 | 5,555 | 5,673 | 5,701 |
| Qwen3.8-27B | 23,000 | 4,725 | 4,774 | — |
| Qwen3.6-35B-A3B | 1,000 | 11,180 | 15,095 | — |
| Qwen3.6-35B-A3B | 8,000 | 12,768 | 15,936 | — |
| Qwen3.6-35B-A3B | 50,000 | 9,686 | 10,399 | — |
| Qwen3.6-35B-A3B | 200,000 | 4,303 | — | — |
| Gemma-4-26B-A4B | 1,000 | 12,127 | 16,519 | — |
| Gemma-4-26B-A4B | 8,000 | 12,477 | 15,899 | — |
| Gemma-4-26B-A4B | 50,000 | 8,951 | 9,176 | — |
| Gemma-4-26B-A4B | 200,000 | 3,522 | — | — |

- A single 1,000-token prompt is read in under 0.1 s, so the network round trip weighs on those figures; treat them as approximate.
- Longer prompts are read more slowly per token, because every new token has more earlier text to attend to.
- Qwen3.8 reads at the same total rate with 1, 4 or 16 requests: one request already keeps the card busy.

## Speculative decoding: tried, and left off

Qwen3.8 can guess its next tokens with a small extra layer of its own and confirm them in one step (MTP). The answers are the same, only faster. One request ran 60 % faster with one guessed token. But the extra layer took 20–43 % of the KV cache, and with 16 real requests at once the gain shrank to a few percent. It stays off; every number on this page is without it.

## For practitioners: the exact setup

- vLLM 0.26.1rc1 (dev949), FlashInfer 0.6.17, cuDNN 9.20, cudnn-frontend 1.27. None of these includes the fixes above; FlashInfer v0.7.2.post1 and v0.7.3 or later do.
- The GPU: RTX PRO 4500 Blackwell (SM120), 32 GB.
- Qwen3.8-27B NVFP4 flags: `--kv-cache-dtype fp8 --linear-backend cutlass --gpu-memory-utilization 0.91 --max-num-seqs 16 --max-model-len 32768 --enable-prefix-caching --language-model-only`.
- The CUDA compiler on the path of the vLLM process (`CUDA_HOME`, `PATH`), and `MAX_JOBS=6` for the first compile.
- vLLM's startup log should show `Using CutlassNvFp4LinearKernel for NVFP4 GEMM` and `Using FLASHINFER attention backend`.
- To test for this bug yourself: replay real traffic with many different request sizes for long enough to pass 2,048 matrix shapes. A few synthetic sizes will not find it.
