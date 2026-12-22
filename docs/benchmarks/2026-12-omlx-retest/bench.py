"""python bench.py URL MODEL LABEL SETS REPEATS   (key in $OMLX_KEY)

SETS: comma list of speed, quick, general, coding, hard, tools, agent, long,
images. Appends one JSON line per item to results/LABEL.jsonl; what is
already there is skipped, so a stopped run carries on where it was."""
import json, os, sys, time, traceback
import httpx
import old, sandbox  # noqa: F401
import agentset, codeset, evalset, hardset, longset, quickset, toolset

URL, MODEL, LABEL, SETS, REPEATS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), int(sys.argv[5])
KEY = os.environ.get("OMLX_KEY", "")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", LABEL + ".jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
CAP = {"quick": 30, "general": 240, "coding": 240, "hard": 360, "tools": 120, "agent": 600, "long": 600, "images": 240}
# What llm-sidecar sends a local server: its default temperature, no thinking.
BASE = {"temperature": 0.7, "reasoning_effort": "none", "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
http = httpx.Client(timeout=httpx.Timeout(900, connect=5), headers={"Authorization": f"Bearer {KEY}"})


def chat(messages, cap, seed, max_tokens=6000, tools=None):
    """Streams, so that an answer can be cut off at the cap."""
    body = {**BASE, "model": MODEL, "messages": messages, "max_tokens": max_tokens, "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    if tools: body["tools"] = tools
    t0, first, text, calls, usage, late, why = time.time(), None, "", {}, {}, False, None
    with http.stream("POST", URL + "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            r.read(); raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines():
            if time.time() - t0 > cap: late = True; break
            if not line.startswith("data: ") or line[6:].strip() == "[DONE]": continue
            d = json.loads(line[6:])
            if d.get("error"): raise RuntimeError(str(d["error"])[:300])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                why = c.get("finish_reason") or why
                x = c.get("delta") or {}
                if x.get("content") or x.get("tool_calls"): first = first or time.time() - t0
                text += x.get("content") or ""
                for t in x.get("tool_calls") or []:
                    k = calls.setdefault(t.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    k["id"] = t.get("id") or k["id"]
                    f = t.get("function") or {}
                    k["function"]["name"] += f.get("name") or ""; k["function"]["arguments"] += f.get("arguments") or ""
    return {"text": text, "calls": [calls[i] for i in sorted(calls)], "first": first, "secs": time.time() - t0, "late": late, "why": why,
            "in": usage.get("prompt_tokens"), "out": usage.get("completion_tokens"), "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}


def args(call):
    try: a = json.loads(call["function"]["arguments"] or "{}"); return a if isinstance(a, dict) else None
    except ValueError: return None


def loop(system, user, tools, act, cap, seed, turns):
    """The agent's side of a tool conversation. act(name, args) -> str"""
    msgs, made, bad, t0, tokens = [{"role": "system", "content": system}, {"role": "user", "content": user}], [], 0, time.time(), 0
    for turn in range(1, turns + 1):
        left = cap - (time.time() - t0)
        if left <= 0: return {"end": "time", "made": made, "text": "", "bad": bad, "turns": turn - 1, "out": tokens}
        a = chat(msgs, left, seed, tools=tools); tokens += a["out"] or 0
        if a["late"]: return {"end": "time", "made": made, "text": "", "bad": bad, "turns": turn, "out": tokens}
        if not a["calls"]: return {"end": "done", "made": made, "text": a["text"], "bad": bad, "turns": turn, "out": tokens}
        msgs.append({"role": "assistant", "content": a["text"], "tool_calls": a["calls"]})
        for c in a["calls"]:
            x = args(c)
            if x is None: bad += 1; got = "error: the arguments are not valid JSON"
            else: made.append((c["function"]["name"], x)); got = act(c["function"]["name"], x)
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": got})
    return {"end": "turns", "made": made, "text": "", "bad": bad, "turns": turns, "out": tokens}


FILES = [toolset.fn("list_files", "List the project's files.", {}), toolset.fn("read_file", "Read a file.", {"path": toolset.S}),
         toolset.fn("write_file", "Create a file or replace all of it.", {"path": toolset.S, "content": toolset.S}),
         toolset.fn("edit_file", "Replace one piece of text in a file. old must occur exactly once.", {"path": toolset.S, "old": toolset.S, "new": toolset.S}),
         toolset.fn("run_python", "Run a Python file of the project and see its output.", {"path": toolset.S, "args": {"type": "array", "items": toolset.S}}, ["path"])]
CODER = "You are a coding agent in a small Python project (Python 3.11, standard library only). Look at the files, make the change, and check it by running code. When it is finished, reply with one short sentence and no tool call."


def agent(task, seed):
    files = dict(task["files"])

    def act(name, a):
        p = str(a.get("path", "")).removeprefix("./")
        if name == "list_files": return "\n".join(sorted(files))
        if name == "write_file":
            if "/" in p or not p or not isinstance(a.get("content"), str): return "error: a file name and content are needed; there are no folders"
            files[p] = a["content"]; return "written"
        if p not in files: return f"error: no file {p!r}"
        if name == "read_file": return files[p]
        if name == "edit_file":
            n = files[p].count(a["old"]) if a.get("old") and isinstance(a.get("new"), str) else 0
            if n != 1: return f"error: old occurs {n} times"
            files[p] = files[p].replace(a["old"], a["new"]); return "edited"
        if name == "run_python":
            code, out = sandbox.python(f"import runpy, sys; sys.argv = {[p, *map(str, a.get('args') or [])]!r}; runpy.run_path({p!r}, run_name='__main__')", files)
            return f"exit {code}\n{out[-3000:]}"
        return f"error: no tool {name!r}"
    r = loop(CODER, task["ask"], FILES, act, CAP["agent"], seed, 30)
    code, out = sandbox.python(task["hidden"], files)
    kept = all(files.get(f) == s for f, s in task["files"].items() if f in ("tests.py", "settings.ini"))
    return {**r, "ok": code == 0 and kept, "said": out[-300:] if code else ("" if kept else "changed a file it was told not to"), "made": len(r["made"])}


def plain(items, cap):
    return [(n, lambda seed, q=q, c=c: (lambda a: {**a, "ok": (ok := not a["late"] and bool(c(a["text"]))), "text": a["text"][-400:] if ok else a["text"], "calls": len(a["calls"])})(
        chat([{"role": "user", "content": q}], cap, seed))) for n, q, c in items]


def tool(name, user, reply, check):
    def go(seed):
        r = loop(toolset.SYS, user, toolset.TOOLS, reply, CAP["tools"], seed, 8)
        return {**r, "ok": r["end"] == "done" and not r["bad"] and bool(check(r["made"], r["text"]))}
    return name, go


def long_items(size, rep):
    doc, qs = longset.document(longset.SIZES[size], rep * 100 + len(size))
    def go(seed, q, c):
        a = chat([{"role": "user", "content": doc + "\n\n" + q}], CAP["long"], seed, 60)
        return {**a, "ok": bool(c(a["text"]))}
    return [(f"{size}-{n}", lambda seed, q=q, c=c: go(seed, q, c)) for n, q, c in qs]


def speed():
    out = []
    for text in ("Write a detailed 500-word explanation of how a refrigerator works.", "Write a Python class for a binary search tree with insert, delete, search and in-order traversal, with docstrings.", "Say hi."):
        for _ in range(3):
            a = chat([{"role": "user", "content": text}], 120, 1, 700)
            out.append({"first": round(a["first"], 3), "tok_s": round((a["out"] - 1) / (a["secs"] - a["first"]), 1) if a["out"] > 20 else None, "out": a["out"]})
    s = http.get(URL + "/v1/models/status").json()
    m = next(x for x in s["models"] if x["id"] == MODEL)
    return {"ok": True, "runs": out, "bytes": m.get("actual_size")}


def main():
    done = set()
    if os.path.exists(OUT):
        done = {(d["set"], d["item"], d["rep"]) for d in map(json.loads, open(OUT, encoding="utf-8"))}
    t = time.time(); chat([{"role": "user", "content": "Say hi."}], 300, 1, 10); cold = time.time() - t
    print(f"{LABEL}: first answer after {cold:.1f} s", flush=True)
    for rep in range(1, REPEATS + 1):
        for s in SETS:
            if s == "speed": items = [("speed", lambda seed: {**speed(), "cold": cold})]
            elif s == "long": items = [i for size in longset.SIZES for i in long_items(size, rep)]
            elif s == "tools": items = [tool(*i) for i in toolset.ITEMS]
            elif s == "agent": items = [(n, lambda seed, k=k: agent(k, seed)) for n, k in agentset.TASKS.items()]
            elif s == "images":
                import imageset; items = plain(imageset.ITEMS + imageset.v.CHAT_ITEMS if rep == 1 else imageset.ITEMS, CAP[s])
            else: items = plain({"quick": quickset, "general": evalset, "coding": codeset, "hard": hardset}[s].ITEMS, CAP[s])
            ok = n = 0; t = time.time()
            for name, go in items:
                if (s, name, rep) in done: continue
                t1 = time.time()
                try: r = go(rep)
                except Exception as e: r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400], "trace": traceback.format_exc()[-300:]}
                r = {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
                r.update(set=s, item=name, rep=rep, secs=round(time.time() - t1, 2)); ok += r["ok"]; n += 1
                with open(OUT, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n: print(f"{LABEL} run {rep} {s:<8} {ok}/{n} in {time.time() - t:.0f} s", flush=True)


main()
