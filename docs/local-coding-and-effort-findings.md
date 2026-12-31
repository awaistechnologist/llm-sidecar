# Local coding models and Claude effort: findings and open tests

31 December 2026. A first pass, **not a final answer**. It is written so another
person or agent can check it, repeat it and overturn it.

## Intent

- Local models should be easy, quick and dependable on two Macs (Apple M3 Max,
  36 GB each, joined by Thunderbolt). The sidecar should decide where a request
  runs: one Mac, the other, or split across both.
- `llm-sidecar code` must work on a real project when needed, including long
  prompts. A model that scores higher but runs out of memory is not better.
- Anything that costs extra money is out of scope.
- A consumer should be able to set how hard a model thinks.

Read first: [local-model-benchmarks.md](local-model-benchmarks.md), the earlier
and much larger test on the same hardware.

## Measured on 31 December 2026

One M3 Max 36 GB, oMLX 0.8.9 (plus the Qwen4 split patch), memory guard
`aggressive`, thinking off, 4-bit models, direct to oMLX (no sidecar), one or
two runs each. The prompt was repetitive generated Python, so treat speeds as
rough. "Read" is prompt tokens a second, "write" is output tokens a second.

| Model | Expert offload | ~28K-token prompt | Read | Write |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | off | worked | 700 to 920 | 89 |
| Qwen3.6-35B-A3B | 50% | worked | 500 to 600 | 30 |
| Qwen3.8-27B | off | worked | 140 | 15 |
| Qwen4-35B-A3B (oQ4e) | off | **out of memory** (28.1 GB used) | | |
| Qwen4-35B-A3B (oQ4e) | 50% | worked | 440 to 500 | 88 to 101 |
| Qwen4-35B-A3B (oQ4e) | 50%, ~36K tokens | **out of memory** (27.7 GB used) | | |

Offload was tested in a temporary second server. No real setting was changed.
Why Qwen4 still fills memory at 36K tokens, with half its experts on disk
(9 of 18 GB), is **not known**.

Earlier sessions, same hardware: Qwen3.6 answered 20K, 48K and 86K-token
prompts correctly; Qwen4 was unreliable near 30K; a split Qwen4 aborted near
20K (cause not found).

## Published information (not verified here)

- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B): dense. The maker
  reports SWE-bench Pro 61.7 against 53.5 for Qwen3.6-27B.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): sparse, with
  thinking levels `off`, `low`, `high` (default) and `xhigh`.
- [A hosted-GPU test of 8 coding agents](https://dev.to/voracompute/qwen4-35b-a3b-vs-qwen38-27b-coding-agents-and-speed-52k6)
  (a vendor's page): Qwen Code, OpenCode and others passed 9 of 9 with both
  models, faster with Qwen4.
- [Devolute, llama.cpp on a 64 GB M5 Pro](https://www.devolute.org/en/insights/open-source/qwen4-35b-local-coding-mac):
  Qwen4 at 4-bit handled a ~127K-token prompt with a 26.6 GB peak. **This is far
  better than what oMLX did here, and is the most important thing to check.**
- [oMLX MoE Expert Offload](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)
- [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness): very
  popular, but a developer preview that warns of breaking changes. Not tested.

## Current recommendation

1. **Keep Qwen3.6-35B as the `llm-sidecar code` model.** It was the only one
   both fast and reliable on long prompts. This is a choice for dependability,
   not proof that it writes the best code.
2. **Do not use Qwen3.8-27B as the default.** About six times slower here. It
   may suit long unattended jobs.
3. **Treat Qwen4 (`code --alt`) as short-prompt only.** Its 32K limit is too
   high: a 28K prompt ran out of memory with offload off.
4. **Keep Qwen Code** for now, and update it (0.34.0 installed, 0.35.1 out).
5. **Keep thinking off** until test 3 says otherwise.

## Open tests, most useful first

For each, record model, runtime, versions, settings, prompt tokens, peak memory,
speed and pass or fail. Do not change a real server's settings for a test: run a
second one with `omlx serve --base-path <temporary folder> --port <free port>`.

1. **Another runtime for Qwen4.** Run Qwen4 4-bit in llama.cpp (needs a ~22 to
   36 GB download). Prompts of 16K, 32K, 64K and 128K. *Matters if* 64K works on
   one Mac at 40 or more output tokens a second.
2. **Which model codes best.** Qwen3.6, Qwen4 (offload 50%) and Qwen3.8-27B in
   Qwen Code, on at least 8 tasks in a real repository (planted bugs, a feature
   from a spec, a change across files) judged by hidden tests, 3 runs each.
   *Switch only if* a model wins by more than run-to-run noise.
3. **Thinking.** The same tasks with thinking off and `low`. The earlier "off is
   better" result came from older models.
4. **Harness.** Qwen Code, Pi, OpenCode and DeepSeek Harness with one model.
   Measure the size of the first request too: a smaller one saves memory.
5. **Long prompts with offload.** Qwen4 at offload 25%, 35% and 50%, on each
   guard tier. Find the largest prompt that works 5 times running.
6. **oMLX 0.8.10** (development release): claims faster Qwen4. Check the split
   patch still applies.

## Claude effort level

### Today

| Route | Caller can set effort? | What happens |
|---|---|---|
| `claude/…` (`claude -p`, subscription) | No | `--effort` is never passed; a `reasoning_effort` in the request is silently dropped |
| `claude-api/…` | No | One config value for everything, `claude_api_effort` (default `low`) |
| Local models | Yes | `reasoning_effort` is passed to the server |

This is a gap. `claude -p` accepts `--effort low|medium|high|xhigh|max`.

### Proposed

- Accept `reasoning_effort` on each request (HTTP, Python, MCP) and pass it as
  `--effort` to `claude -p`, and as `output_config.effort` to `claude-api/`.
- A config default for each. Unset for `claude -p` means today's behaviour.
- Report the effort used in `x_sidecar`.
- Refuse a value a route or model cannot take. Never drop it silently.

### To check when building it

- Which models accept which levels, for both routes.
- What effort `claude -p` uses now when none is passed, with `--safe-mode`.
- That a cached answer for one effort is not returned for another.
- How much more of the subscription allowance `high` uses than `low`.
