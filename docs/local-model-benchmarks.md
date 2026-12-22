# Which local model, on which runtime: what I measured on a 36 GB Mac

December 2026. The model suggestions in `llm-sidecar setup`, `pull` and
`code` rest on these runs, so the numbers and their limits are written down
here. The test sets, the scripts and every raw result are in
[`benchmarks/2026-12-local-models/`](benchmarks/2026-12-local-models/) for
rounds 1 and 2 and
[`benchmarks/2026-12-omlx-retest/`](benchmarks/2026-12-omlx-retest/) for round 3.

## The short answer

From round 3, on one M3 Max with 36 GB, all through oMLX with thinking off:

| Use | Pick | Why |
|---|---|---|
| Everyday, 32 GB or more | Qwen3.6-35B-A3B, 4-bit MLX | About 115 tokens/s, level with the best on accuracy, and runs on any MLX server |
| Coding agents, long documents | Qwen4-35B-A3B, mixed 4-bit, on oMLX only | As accurate as Qwen3.6 overall, shorter answers so quicker ones, 35 of 36 on long documents |
| 24 GB | Gemma 4 26B-A4B, 4-bit | Level with the two above, except on long documents (29 of 36) and by getting stuck on agent tasks |
| Hard jobs left running | Qwen3.8-27B, 4-bit | Most agent tasks solved (16 of 24), though the gap may be chance, at a tenth of the speed |
| 16 GB, or a light second model | Qwen3.5-9B, 4-bit | Good at everything but hard code |
| Labels, short summaries, tool calls, 8 GB | Qwen3.5-4B, 4-bit | As good as the 9B there and nearly twice as fast. Weak at code: 5 of 16 |
| Reading pictures and documents | Whichever of these is loaded | All of them read the receipt, invoice, tables and form correctly |
| Search and ranking | EmbeddingGemma 300M | Right note first for 38 of 40 questions; BGE-small's best was 28 |
| Thinking mode | Off | It lowered the score in every run of round 1 and took 5 to 20 times longer |
| A second Mac | More room, not better answers | See [round 1](#does-a-second-laptop-help) and [the split](#qwen4-split-over-two-macs) |

Bigger was not better. The four large models cannot be told apart on accuracy
by these tests: over all questions, every pair differs by no more than chance.
The small models are measurably behind them, mostly on code. No longer
suggested: Llama 3.2 3B, which got 11 of 20 quick questions.

## What was tested in rounds 1 and 2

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

## Round 3: seven models, harder sets, three runs

December 2026, oMLX, one Mac, thinking off. The sets are new, except that
General, Coding and Hard coding are those of rounds 1 and 2, and 14 of the
image questions. Scripts and every answer:
[`benchmarks/2026-12-omlx-retest/`](benchmarks/2026-12-omlx-retest/).

| Set | Items | What it is |
|---|---|---|
| quick | 20 | Labels, JSON, dates, one-line summaries: what a fast tier gets |
| tools | 12 | Parallel calls, a chain, nested arguments, asking first, retrying, ignoring an injected instruction |
| agent | 8 | Repair or extend a small project with file tools; hidden tests decide |
| long | 12 | Questions on made-up documents: "8k" is 5 to 6 thousand tokens, "32k" 21 to 26, "64k" 41 to 52 |
| general, coding, hard | 16, 16, 10 | As before |
| images | 24, then 10 | The old 14 once, and 10 harder ones in every run |

### Right answers

| Model | quick | tools | agent | long | general | coding | hard | images |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct-4bit | 55% of 20 | 0% of 12 | 0% of 6 | 67% of 12 | 50% of 16 | 44% of 16 | 0% of 6 | 0% of 24 |
| Qwen3.5-4B-4bit | 95% of 20 | 100% of 12 | 38% of 8 | 92% of 12 | 75% of 16 | 31% of 16 | 0% of 4 | 92% of 24 |
| Qwen3.5-9B-4bit | 95% of 20 | 92% of 12 | 38% of 8 | 75% of 12 | 94% of 16 | 69% of 16 | 0% of 4 | 92% of 24 |
| Qwen3.6-35B-A3B-4bit | 100% (100-100) of 20 | 94% (92-100) of 12 | 50% (38-62) of 8 | 92% (83-100) of 12 | 92% (88-94) of 16 | 92% (88-94) of 16 | 53% (40-80) of 10 | 89% (80-96) of 24/10 |
| Qwen3.8-27B-4bit | 95% of 20 | 100% of 12 | 67% (38-88) of 8 | 83% of 12 | 88% of 16 | 94% of 16 | 50% of 10 | 96% of 24 |
| Qwen4-35B-A3B-oQ4e-mtp | 100% (100-100) of 20 | 100% (100-100) of 12 | 54% (38-75) of 8 | 97% (92-100) of 12 | 94% (88-100) of 16 | 88% (81-94) of 16 | 43% (40-50) of 10 | 89% (80-96) of 24/10 |
| gemma-4-26b-a4b-it-4bit | 100% (100-100) of 20 | 100% (100-100) of 12 | 42% (38-50) of 8 | 81% (67-92) of 12 | 96% (94-100) of 16 | 90% (88-94) of 16 | 50% (40-60) of 10 | 92% (90-96) of 24/10 |

The three quick large models did three runs; brackets give the lowest and
highest. Qwen3.8 did three of agent and one of the rest. The small models did
one. I watched their agent and hard sets and stopped one that was plainly
failing, so 0 of 4 or of 6 means "stopped", not a full score.

### Median time for one item

With several runs, the average of each run's median.

| Model | quick | tools | agent | long | general | coding | hard | images |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct-4bit | 0.1 s | 0.5 s | 0.6 s | 2.4 s | 1.5 s | 2.0 s | 6.4 s | 0.5 s |
| Qwen3.5-4B-4bit | 0.2 s | 2.1 s | 30.6 s | 2.3 s | 3.6 s | 2.8 s | 65.2 s | 2.4 s |
| Qwen3.5-9B-4bit | 0.3 s | 2.0 s | 18.7 s | 3.3 s | 6.7 s | 4.9 s | 63.3 s | 4.2 s |
| Qwen3.6-35B-A3B-4bit | 0.2 s | 1.5 s | 10.4 s | 2.5 s | 4.1 s | 2.9 s | 14.0 s | 2.1 s |
| Qwen3.8-27B-4bit | 1.0 s | 7.6 s | 129.6 s | 11.2 s | 18.9 s | 11.9 s | 44.4 s | 14.2 s |
| Qwen4-35B-A3B-oQ4e-mtp | 0.3 s | 1.4 s | 8.5 s | 2.1 s | 2.1 s | 1.9 s | 8.5 s | 2.0 s |
| gemma-4-26b-a4b-it-4bit | 0.3 s | 1.5 s | 24.8 s | 3.9 s | 4.4 s | 3.2 s | 48.7 s | 2.8 s |

### Speed

| Model | First answer from cold | First word | Prose | Code | In memory |
|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct-4bit | 4 s | 0.08 s | 125 tok/s | 125 tok/s | 1.8 GiB |
| Qwen3.5-4B-4bit | 6 s | 0.07 s | 96 tok/s | 96 tok/s | 3.1 GiB |
| Qwen3.5-9B-4bit | 8 s | 0.11 s | 56 tok/s | 56 tok/s | 5.7 GiB |
| Qwen3.6-35B-A3B-4bit | 13 s | 0.06 s | 116 tok/s | 116 tok/s | 19.2 GiB |
| Qwen3.8-27B-4bit | 6 s | 0.29 s | 18 tok/s | 16 tok/s | 15.1 GiB |
| Qwen4-35B-A3B-oQ4e-mtp | 14 s | 0.11 s | 93 tok/s | 125 tok/s | 21.1 GiB |
| gemma-4-26b-a4b-it-4bit | 7 s | 0.07 s | 86 tok/s | 86 tok/s | 15.1 GiB |

What they show:

- **One run of agent tasks proves little.** Qwen3.8-27B got 7 of 8, then 3,
  then 6. After the first run it looked twice as good as the rest.
- **Gemma gets stuck.** Its agent tasks took 114 s on average against 19 s for
  Qwen4, because on the ones it fails it goes round in circles.
- **Llama's 0 of 12 on tools is partly the format.** It often chose the right
  tool but wrote the call as text, which oMLX did not read as a call.
- **Long prompts cost time everywhere.** New text of 41 to 52 thousand tokens took
  the large quick models 61 to 73 s to read, and Qwen3.8-27B almost 7 minutes.

### Search

40 short notes in near-pairs, 40 questions that avoid the notes' words
(`searchset.py`), with the prefixes each model was trained on:

| Model | Right note first | In the top 3 |
|---|---|---|
| EmbeddingGemma 300M, 4-bit | 38 (33 without prefixes) | 38 |
| BGE-small-en-v1.5 | 26 (28 without prefixes) | 35 (37) |

llm-sidecar sends these prefixes itself. Without them EmbeddingGemma got 36
in a first run and 33 in the four after it; I do not know why.

### Qwen4 split over two Macs

Half on each of two M3 Max, oMLX over a Thunderbolt cable, no RDMA:

| | Split | Whole |
|---|---|---|
| Speed | about 42 tok/s | 93 to 125 tok/s |
| quick | 19 of 20 | 60 of 60 |
| tools | 11 of 12 | 36 of 36 |
| coding | 14 of 16 | 42 of 48 |

The speeds are from different prompts. One run for the split. It needs about
13 GiB on each Mac instead of 21 on one. The answers are kept with the rest;
the speed and memory of the split were read off by hand and are not.

## What these tests cannot tell you

- **The sets are small.** One question is 6% of a 16-item set. Differences
  of one or two are noise.
- **The agent tasks are short**: eight small projects, minutes each. Published
  results say Qwen4 and Qwen3.8 pull ahead in long sessions. The coding-agent
  pick leans on those and on speed, not on a measured lead.
- **The pictures are drawn, not photographed.** A creased receipt or a scan
  could rank the models differently.
- **English only**, including the search test.
- **One kind of machine.** Rounds 1 and 2 were one run per configuration.
- **Not run:** Qwen3-Next-80B (44 GiB, needs both laptops), GLM-4.7-Flash,
  Nemotron-3-Nano-30B, gpt-oss-20b, KAT-Coder-V2.5-Dev,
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
