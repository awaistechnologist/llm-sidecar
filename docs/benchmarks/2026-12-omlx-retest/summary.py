"""python summary.py [LABEL ...]: the tables, from results/*.jsonl.

A score is given with its range over the runs, and the last table compares
each pair of models on the items both did: with this few items a small
difference is chance."""
import glob, json, math, os, statistics as st, sys
from collections import defaultdict
SETS = ["quick", "tools", "agent", "long", "general", "coding", "hard", "images"]
here = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:] or sorted(os.path.basename(p)[:-6] for p in glob.glob(here + "/results/*.jsonl"))
rows = {n: [json.loads(x) for x in open(f"{here}/results/{n}.jsonl", encoding="utf-8")] for n in names}


def score(rs, s):
    """Right answers per run: mean (lowest-highest) of how many, and seconds."""
    runs = defaultdict(list)
    for r in rs:
        # The old image questions were asked once, so only the new ones compare across runs.
        if r["set"] == s: runs[r["rep"]].append(r)
    if not runs: return "", ""
    got = [100 * sum(r["ok"] for r in v) / len(v) for v in runs.values()]
    n = "/".join(str(k) for k in sorted({len(v) for v in runs.values()}, reverse=True))
    spread = f" ({min(got):.0f}-{max(got):.0f})" if len(got) > 1 else ""
    return f"{st.mean(got):.0f}%{spread} of {n}", f"{st.mean([st.median(r['secs'] for r in v) for v in runs.values()]):.1f} s"


for i, title in enumerate(("Right answers", "Median time for one item")):
    print(f"\n### {title}\n\n| Model | " + " | ".join(SETS) + " |\n|---" * 1 + "|---" * len(SETS) + "|")
    for n in names: print(f"| {n} | " + " | ".join(score(rows[n], s)[i] for s in SETS) + " |")

print("\n### Speed\n\n| Model | First answer from cold | First word | Prose | Code | In memory |\n|---|---|---|---|---|---|")
for n in names:
    s = next((r for r in rows[n] if r["set"] == "speed" and r["ok"]), None)
    if not s: continue
    r = s["runs"]; m = lambda k, a, b: st.median(x[k] for x in r[a:b])
    print(f"| {n} | {s['cold']:.0f} s | {m('first', 0, 9):.2f} s | {m('tok_s', 0, 3):.0f} tok/s | {m('tok_s', 3, 6):.0f} tok/s | {s['bytes'] / 2**30:.1f} GiB |")

print("\n### Long prompts\n\n| Model | Size | Right | First word (new text) |\n|---|---|---|---|")
for n in names:
    for size in ("8k", "32k", "64k"):
        r = [x for x in rows[n] if x["set"] == "long" and x["item"].startswith(size + "-")]
        first = [x["first"] for x in r if x.get("first") and (x.get("cached") or 0) < (x.get("in") or 0) / 2]
        if r: print(f"| {n} | {size} | {sum(x['ok'] for x in r)}/{len(r)} | {f'{st.median(first):.0f} s' if first else ''} |")

print("\n### Pairs: items one got and the other missed\n")
for i, a in enumerate(names):
    for b in names[i + 1:]:
        x, y = ({(r["set"], r["item"], r["rep"]): r["ok"] for r in rows[k] if r["set"] in SETS} for k in (a, b))
        only_a = sum(x[k] and not y[k] for k in x.keys() & y.keys()); only_b = sum(y[k] and not x[k] for k in x.keys() & y.keys())
        t = only_a + only_b
        p = min(1, 2 * sum(math.comb(t, j) for j in range(min(only_a, only_b) + 1)) / 2 ** t) if t else 1
        print(f"- {a} {only_a}, {b} {only_b} (of {len(x.keys() & y.keys())}; chance of a gap this big between equals: {p:.2f})")

print("\n### Missed\n")
for n in names:
    miss = defaultdict(list)
    for r in rows[n]:
        if not r["ok"]: miss[(r["set"], r["item"])].append(r["rep"])
    print(f"- {n}: " + ", ".join(f"{s}/{i} x{len(v)}" for (s, i), v in sorted(miss.items())))
