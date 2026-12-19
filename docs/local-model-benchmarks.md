# Which local model, on which runtime: what I measured on a 36 GB Mac

December 2026. The model suggestions in `llm-sidecar setup`, `pull` and
`code` rest on these runs, so the numbers and their limits are written down
here. The test sets, the scripts and every raw result are in
[`benchmarks/2026-12-local-models/`](benchmarks/2026-12-local-models/).

## The short answer

On one M3 Max with 36 GB:

| Use | Pick | Why |
|---|---|---|
| General purpose | Qwen3.6-35B-A3B, 4-bit MLX | Nothing beat it on accuracy, and it is the fastest at about 85 tokens/s |
| Coding agent | Qwen4-35B-A3B, mixed 4-bit, through oMLX | Ties on these tests, leaves about 3 GiB more memory free, and has the stronger published record on long agent tasks |
| Thinking mode | Off | It lowered the score in every run and took 5 to 20 times longer |
| A second laptop over EXO | Not worth it for accuracy | Bigger and higher-precision models scored within one or two questions of the one-laptop pick |

The top three models cannot be separated on accuracy by these tests. The
choice between them comes down to speed and memory.

## What was tested

Hardware: an M3 Max MacBook Pro with 36 GB, and for the split runs a second
M3 Max joined over Thunderbolt 4 (no RDMA, which needs Thunderbolt 5).

Five test sets, each with answers a script can check:

| Set | Items | What it is | Time cap per item |
|---|---|---|---|
| General | 16 | Arithmetic, word problems, logic, counting, instruction following, short code questions | 240 s |
| Coding | 16 | Write a function; hidden tests decide | 240 s |
| Hard coding | 10 | Larger tasks such as a JSON parser, a hard-Sudoku solver, an LFU cache; hidden tests, validated against reference solutions | 360 s |
| Tools | 5 | Does the model call the right tool with the right arguments, then answer | 240 s |
| Images | 14 | Questions about generated images: an invoice, charts, a table, a clock, a code screenshot, a flow diagram | 240 s |

An answer that arrives after the cap counts as a miss, because a model that
slow is not practical. Speed is tokens per second while writing one answer
of about 600 tokens. Memory is what macOS reported as available with the model
loaded.

## Round 1: through EXO 1.0.71

Thinking off. Times are for the whole set.

| Model | Where | Speed | General (16) | Coding (16) | Hard (9) | Tools (5) | Images (14) | Available while loaded |
|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B 4-bit | one laptop | 83.5 tok/s | 15, 1m38s | 14, 1m17s | 6, 2m45s | 5 | 14, 47s | 8.6 GiB |
| Qwen3.6-27B 4-bit | one laptop | 17.4 tok/s | 15, 7m36s | 14, 5m08s | 4, 12m | 5 | 14, 3m29s | 11.7 GiB |
| Gemma 4 31B 4-bit | one laptop | 14.7 tok/s | 14, 25m30s | 15, 27m55s | 5, 50m | 4 | 14, 13m | 10.7 GiB |
| Qwen3.6-35B-A3B 8-bit | both | 42.0 tok/s | 16, 3m15s | 15, 2m25s | 5, 7m05s | 5 | 14, 1m22s | 9.5 and 10.9 GiB |
| Qwen3.6-27B 8-bit | both | 13.6 tok/s | 15, 9m33s | 16, 6m46s | 4, 15m | 5 | 14, 3m58s | 11.8 and 13.4 GiB |
| Qwen3-Coder-Next 4-bit (42 GB) | both | 38.1 tok/s | 15, 3m57s | 15, 2m32s | 6, 7m36s | 5 | not a vision model | 7.3 and 7.8 GiB |

Hard coding is out of 9 in this round. Every model failed the regex task,
and one of its hidden test cases used syntax the task did not allow, so it
is excluded here. The case was corrected before round 2. Gemma's hard-coding
score includes four timeouts.

### Thinking mode

| Model | Thinking | General (16) | Coding (16) |
|---|---|---|---|
| Qwen3.6-35B-A3B 4-bit, one laptop | off | 15, 1m38s | 14, 1m17s |
| | on | 14, 10m | 10, 14m |
| Qwen3.6-27B 4-bit, one laptop | off | 15, 7m36s | 14, 5m08s |
| | on | 13, 42m | 11, 49m |
| Qwen3.6-35B-A3B 8-bit, both | off | 16, 3m15s | 15, 2m25s |
| | on | 14, 16m | 11, 25m |

The misses with thinking on were answers that ran past the time cap or the
token limit, not wrong reasoning. This is why the sidecar sends every
thinking-off spelling to local servers by default.

### Does a second laptop help?

- **Accuracy: no measurable gain.** The 8-bit builds and the 42 GB coding
  model landed within one or two questions of the 4-bit model on one laptop,
  sometimes below it.
- **Speed: splitting costs the fast model half its speed.**

  | Model | One laptop | Split, tensor | Split, pipeline |
  |---|---|---|---|
  | Qwen3.6-35B-A3B 4-bit | 83.5 tok/s | 44.8 tok/s | not run |
  | Qwen3.6-27B 4-bit | 17.4 tok/s | 19.1 tok/s | 13.1 tok/s |
  | Qwen3-Coder-Next 4-bit | does not fit | 38.1 tok/s | 46.1 tok/s |

  The better split mode depends on the model.
- **Memory: the real benefit.** A split model leaves each laptop more room
  than the 4-bit 35B model leaves on one.

So a model that fits on one machine should stay on one. EXO is for a model
that does not fit.

## Round 2: directly on one laptop

Same sets, no EXO: `mlx-vlm` 0.8.5 serving the model, or oMLX 0.8.7 for
Qwen4. Thinking off. Hard coding is out of 10 with the corrected regex test,
which every model still failed.

| Model | Speed | General (16) | Coding (16) | Hard (10) | Tools (5) | Images (14) | Available while loaded |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B 4-bit (MLX) | 84.8 tok/s | 15, 1m25s | 14, 1m01s | 5, 3m06s | 5 | 14, 40s | 6.3–6.6 GiB |
| Qwen4-35B-A3B mixed 4-bit (oMLX) | 69.6 tok/s | 15, 1m13s | 15, 1m12s | 4, 3m47s | 4 | 14, 49s | 9.1–9.6 GiB |
| Qwen3.8-27B 4-bit (MLX) | 17.5 tok/s | 15, 8m21s | 15, 4m42s | 4, 15m | 5 | 14, 3m21s | 12.9 GiB |
| Qwen4-35B-A3B plain 3-bit (MLX) | 63.1 tok/s | 11 | 4 | 0 | 2 | text-only build | 5.8–7.1 GiB |

- **EXO adds nothing on one laptop.** Qwen3.6-35B-A3B scored the same direct
  and through EXO, at the same speed (84.8 against 83.5 tok/s).
- **The hard-coding scores are not stable.** The same model scored 6 of 9
  through EXO and 5 of 10 direct, failing a different mix of tasks each time.
  A difference of one task between models means nothing.
- **Qwen4 needs the right build.** Its 4-bit builds take 30–33 GiB in memory
  because the model carries a 12 GiB lookup table. That does not fit on
  36 GB. oMLX can keep the table on SSD, which is how the mixed 4-bit build
  (`Qwen4-35B-A3B-oQ4e-mtp`) ran here.
- **The plain 3-bit Qwen4 is broken, not weak.** Many answers repeated
  until the token limit and a tool call came back unparseable. Do not judge
  Qwen4 by it.
- **Qwen4's one tool miss** was a second tool call where a final answer was
  due.
- **Qwen3.8-27B** matches on accuracy at a fifth of the speed. Its advantage
  is memory: twice the headroom.

## After the sidecar learned to talk to these servers

Measured later through llm-sidecar 0.14.0, so the figures are not comparable
with the tables above (different prompts and a different way of timing):

- `llm-sidecar bench`: Qwen4 on oMLX loaded in 6.8 s and wrote at 86 tok/s;
  Qwen3.8-27B wrote at 17 tok/s; both passed the answer, JSON and tool checks.
- Through the sidecar to oMLX, Qwen4 scored 14 of 16 on the general set and
  14 of 16 on coding, inside the noise of the direct run.
- As an agent, Qwen Code on Qwen4 fixed three planted bugs until five tests
  passed in 57 s against oMLX directly, and in 34 s through the sidecar
  daemon. One small project, one run each.

## What these tests cannot tell you

- **The sets are small.** One question is 6% of a 16-item set. Differences
  of one or two are noise.
- **Nothing here measures long agent sessions**, which is where the
  published results say Qwen4 and Qwen3.8 pull ahead. The coding-agent pick
  leans on those published results, not on my scores.
- **The image set was too easy.** Every vision model scored 14 of 14, so it
  only ranks them by speed.
- **One machine, one run per configuration**, except where a repeat is
  mentioned.
- **Not run:** Qwen3-Next-80B (44 GiB, needs both laptops), GLM-4.7-Flash,
  Nemotron-3-Nano-30B, gpt-oss-20b, Gemma 4 26B-A4B, KAT-Coder-V2.5-Dev,
  Qwen3.8-Flash-Next, any Ollama (GGUF) build of these models, and image
  generation.

## Published figures I relied on but did not verify

| Claim | Source |
|---|---|
| Qwen3.8-27B scores 52 on the Artificial Analysis index against 38 for Qwen3.6-27B, and 61.7 against 53.5 on SWE-bench Pro | [Codersera](https://codersera.com/blog/qwen-3-8-vs-qwen-3-6-2026/amp/), [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/qwen3-8-27b-one-gpu/) |
| Qwen4-35B-A3B scores 61.8 on DeepSWE against 42.2 for Qwen3.8-27B | [llm-stats](https://llm-stats.com/models/qwen4-35b-a3b), [MarkTechPost](https://www.marktechpost.com/2026/12/04/alibaba-qwen4-35b-a3b-open-weight-moe-1m-context/) |
| Plain low-bit MLX conversions damage Qwen4; use a mixed-precision build | [enjoy.dev](https://enjoy.dev/blog/qwen4-35b-a3b/), [agentspulse](https://agentspulse.github.io/tutorials/qwen-4-35b-a3b-benchmarks/) |

Most of the Qwen figures are vendor-reported. The third claim is the only
one these runs confirm.
