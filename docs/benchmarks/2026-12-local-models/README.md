# Raw material for the December 2026 local-model runs

The write-up is [`../../local-model-benchmarks.md`](../../local-model-benchmarks.md).
This folder holds what produced it, so a number can be traced or a run
repeated.

These scripts are kept as they were run. They are not part of llm-sidecar,
are not covered by its tests, and are not maintained. For timing your own
models, use `llm-sidecar bench`.

## Test sets

| File | Set |
|---|---|
| `evalset.py` | 16 general questions with checkable answers |
| `codeset.py` | 16 coding tasks with hidden tests, and the 5 tool-calling checks |
| `hardset.py` | 10 harder coding tasks with hidden tests |
| `hardref.py` | Reference solutions that prove the hard tests are passable |
| `visionset.py` | 14 image questions; draws the images in `vision-images/` |

`hardset.py` holds the corrected regex test. The round 1 results were made
with the earlier, unfair case, which is why the write-up scores that round
out of 9.

## Runners

Each one builds on the one before it.

| File | What it runs |
|---|---|
| `exo.py`, `cluster.py` | Helpers for the EXO API on one node and on two |
| `run.py`, `run2.py` | General set through EXO, with the time cap and memory readings |
| `run3.py` | Adds coding and tools |
| `run4.py` | Adds hard coding and images |
| `run5.py` | Same sets without EXO: starts `mlx_vlm.server` for one model. Set `MLX_PYTHON` to a Python that has `mlx-vlm` |
| `run6.py` | Same sets against a server that is already running, such as oMLX |
| `summary.py` | Prints one table from the `res-`, `result-` and `r3-` files; run it from inside `results/` |

Model answers are executed to check them, so run these only where that is
acceptable.

## Results

| Files | Round |
|---|---|
| `result-*`, `res-*` | General set and split-speed comparisons, through EXO |
| `r3-*` | General, coding and tools, through EXO |
| `r4-*` | Hard coding and images, through EXO |
| `r5-*` | All sets directly on one laptop |
| `r6-Qwen4-*` | Qwen4 on oMLX |
| `r6-sidecar-*` | Qwen4 on oMLX, reached through llm-sidecar |

`place` is `local` for one laptop through EXO, `Tensor:MlxRing` or
`Pipeline:MlxRing` for a split across both, `direct` for no EXO, and `omlx`.
The two laptops appear as `laptop-a` (where the tests ran) and `laptop-b`;
their EXO node ids were replaced.
