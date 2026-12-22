# Raw material for round 3 of the local-model runs

The write-up is [`../../local-model-benchmarks.md`](../../local-model-benchmarks.md).
Kept as run: not part of llm-sidecar, not covered by its tests, not maintained.
Needs the folder next to this one, `2026-12-local-models`, for the older sets.

| File | What it is |
|---|---|
| `quickset.py`, `toolset.py`, `agentset.py`, `longset.py`, `imageset.py` | The new sets |
| `old.py` | Brings in the general, coding, hard and image sets of rounds 1 and 2 |
| `bench.py` | Runs sets against an OpenAI-style server and appends to `results/`. Run again, it does only what is missing |
| `sandbox.py` | Runs the models' code with no network and no writes outside its folder (macOS) |
| `validate.py` | Shows that every agent task fails as given and passes once solved |
| `searchset.py`, `results-search.txt` | Search matching for embedding models, and what it printed |
| `summary.py` | The tables |
| `results/` | One line per question, with the answer |
| `results-split/` | Qwen4 split over two Macs, one run. `seed` and `reasoning_effort` were left out, which a split does not take |

```
OMLX_KEY=... uv run --with pillow python bench.py http://127.0.0.1:8000 MODEL LABEL quick,tools 3
python summary.py
```

`chain` (tools) and `cli-flag` (agent) were unfair to Qwen4 as first written.
They were corrected and its answers to them run again.
