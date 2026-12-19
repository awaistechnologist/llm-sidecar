"""Load one model via EXO (one laptop or both); per variant: speed, general eval, coding eval, tool-calling checks."""
import json, statistics, sys, time
import exo, evalset, codeset, cluster
from run import mem, node_mem, wait_ready
from run2 import chat, CAP
def call(model, messages, extra, tools=None, max_tokens=1500):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": False}
    if tools: body["tools"] = tools
    body.update(extra or {})
    t0 = time.time(); r = exo.req("POST", "/v1/chat/completions", body, timeout=CAP)
    try: msg = r["choices"][0]["message"]
    except Exception: msg = {"content": "", "_raw": str(r)[:300]}
    return msg, time.time() - t0
def args_of(tc):
    a = tc.get("function", {}).get("arguments")
    if isinstance(a, dict): return a
    try: return json.loads(a or "{}")
    except Exception: return None
def tool_tests(model, extra):
    S = {"role": "system", "content": codeset.SYS}; out = []
    def one(name, user, check):
        t0 = time.time()
        try:
            msg, _ = call(model, [S, {"role": "user", "content": user}], extra, codeset.TOOLS); ok = bool(check(msg))
        except Exception as e: msg = {"_err": repr(e)[:200]}; ok = False
        tcs = msg.get("tool_calls") or []
        out.append({"item": name, "ok": ok, "secs": round(time.time() - t0, 1), "got": (json.dumps([{"n": t.get("function", {}).get("name"), "a": args_of(t)} for t in tcs]) if tcs else (msg.get("content") or str(msg))[-160:])[:260]})
        print("   tool %-12s %s %5.1fs | %s" % (name, "PASS" if ok else "FAIL", out[-1]["secs"], out[-1]["got"][:110].replace("\n", " ")), flush=True)
        return msg
    def tc(msg, name): 
        return [a for t in (msg.get("tool_calls") or []) if t.get("function", {}).get("name") == name and (a := args_of(t)) is not None]
    one("run-tests", "Run the test suite with pytest in quiet mode.", lambda m: any("pytest" in (a.get("command") or "") and "-q" in (a.get("command") or "") for a in tc(m, "run_command")))
    one("write-file", "Create a file hello.py that prints the text hello world.", lambda m: any((a.get("path") or "").endswith("hello.py") and "print" in (a.get("content") or "") and "hello world" in (a.get("content") or "").lower() for a in tc(m, "write_file")))
    one("no-tool", "What does the acronym HTTP stand for? One line.", lambda m: not (m.get("tool_calls") or []) and "hypertext transfer protocol" in (m.get("content") or "").lower())
    # two-step: read a file, then answer from the tool result
    t0 = time.time(); ok = False; got = ""
    try:
        u = {"role": "user", "content": "What version number is declared in pyproject.toml? Check the file."}
        m1, _ = call(model, [S, u], extra, codeset.TOOLS); c1 = m1.get("tool_calls") or []
        step1 = any("pyproject.toml" in (a.get("path") or "") for a in tc(m1, "read_file"))
        got = "step1=%s" % step1
        if step1:
            am = {"role": "assistant", "content": m1.get("content") or "", "tool_calls": c1}
            tm = {"role": "tool", "tool_call_id": c1[0].get("id", "call_0"), "content": '[project]\nname = "widget"\nversion = "3.14.7"\nrequires-python = ">=3.11"\n'}
            m2, _ = call(model, [S, u, am, tm], extra, codeset.TOOLS)
            ok = "3.14.7" in (m2.get("content") or "") and not (m2.get("tool_calls") or []); got += " final=" + (m2.get("content") or str(m2))[-120:]
    except Exception as e: got += " err " + repr(e)[:150]
    out.append({"item": "read-then-answer", "ok": ok, "secs": round(time.time() - t0, 1), "got": got[:260]})
    print("   tool %-12s %s %5.1fs | %s" % ("read-answer", "PASS" if ok else "FAIL", out[-1]["secs"], got[:110].replace("\n", " ")), flush=True)
    # edit flow: read buggy file then write a fixed version
    t0 = time.time(); ok = False; got = ""
    try:
        u = {"role": "user", "content": "utils.py has a bug: is_even returns the wrong result. Read it and write the corrected file."}
        m1, _ = call(model, [S, u], extra, codeset.TOOLS); c1 = m1.get("tool_calls") or []
        step1 = any("utils.py" in (a.get("path") or "") for a in tc(m1, "read_file")); got = "step1=%s" % step1
        if step1:
            am = {"role": "assistant", "content": m1.get("content") or "", "tool_calls": c1}
            tm = {"role": "tool", "tool_call_id": c1[0].get("id", "call_0"), "content": 'def is_even(n):\n    return n % 2 == 1\n\ndef double(n):\n    return n * 2\n'}
            m2, _ = call(model, [S, u, am, tm], extra, codeset.TOOLS)
            for a in tc(m2, "write_file"):
                ns = {}
                try:
                    exec(a.get("content") or "", ns)
                    ok = (a.get("path") or "").endswith("utils.py") and ns["is_even"](4) and not ns["is_even"](3) and ns["double"](3) == 6
                except Exception: ok = False
            got += " wrote=%s" % bool(tc(m2, "write_file"))
    except Exception as e: got += " err " + repr(e)[:150]
    out.append({"item": "read-fix-write", "ok": ok, "secs": round(time.time() - t0, 1), "got": got[:260]})
    print("   tool %-12s %s %5.1fs | %s" % ("read-fix-write", "PASS" if ok else "FAIL", out[-1]["secs"], got[:110]), flush=True)
    return out
def run_set(model, tag, extra, label, items):
    res = []
    for name, q, check in items:
        try:
            a = chat(model, q, 6000, extra, cap=CAP); good = (not a["timed_out"]) and bool(check(a["text"]))
        except Exception as e:
            a = {"text": "", "think": "", "secs": 0, "timed_out": False}; good = False; print("   err", repr(e)[:200], flush=True)
        res.append({"item": name, "ok": good, "secs": round(a["secs"], 1), "timed_out": a["timed_out"], "answer_tail": a["text"].strip()[-120:]})
        print("  [%s/%s] %-14s %s %6.1fs%s" % (tag, label, name, "PASS" if good else "FAIL", a["secs"], " TIMEOUT" if a["timed_out"] else ""), flush=True)
    secs = [x["secs"] for x in res]
    d = dict(items=res, score=sum(x["ok"] for x in res), total=len(res), total_secs=round(sum(secs)), median_secs=round(statistics.median(secs), 1), max_secs=round(max(secs), 1), timeouts=sum(x["timed_out"] for x in res))
    print(" [%s/%s] SCORE %d/%d | total %ds, median %.1fs, slowest %.1fs, timeouts %d" % (tag, label, d["score"], d["total"], d["total_secs"], d["median_secs"], d["max_secs"], d["timeouts"]), flush=True)
    return d
def variant(model, tag, extra, sets):
    v = {"tag": tag, "extra": extra}
    chat(model, "Say hi.", 300, extra, cap=180)
    sp = chat(model, "Write a detailed 500-word explanation of how a refrigerator works.", 700, extra, cap=300)
    u = sp["usage"] or {}; ct = u.get("completion_tokens") or sp["chunks"]
    v["speed"] = {"ttft_s": round(sp["ttft"] or 0, 2), "gen_tok_s": round(ct / max(sp["secs"] - (sp["ttft"] or 0), 1e-6), 1), "tokens": ct, "secs": round(sp["secs"], 1)}
    print(" [%s] speed: %s" % (tag, v["speed"]), flush=True)
    if "general" in sets: v["general"] = run_set(model, tag, extra, "general", evalset.ITEMS)
    if "coding" in sets: v["coding"] = run_set(model, tag, extra, "coding", codeset.ITEMS)
    if "tools" in sets:
        t = tool_tests(model, extra); v["tools"] = {"items": t, "score": sum(x["ok"] for x in t), "total": len(t), "total_secs": round(sum(x["secs"] for x in t))}
        print(" [%s/tools] SCORE %d/%d in %ds" % (tag, v["tools"]["score"], v["tools"]["total"], v["tools"]["total_secs"]), flush=True)
    return v
def main(model, place, variants, sets):
    out = {"model": model, "place": place, "sets": sets, "before": mem(), "node_mem_before": node_mem(), "variants": []}
    print("=== %s | %s | %s | before %s nodes %s" % (model, place, sets, out["before"], out["node_mem_before"]), flush=True)
    if place == "local": p = exo.local_preview(model)
    else:
        sharding, meta = place.split(":"); p = cluster.two_node(model, meta, sharding)
    if not p:
        out["error"] = "EXO offers no %s placement at current free memory" % place; print(" ", out["error"], flush=True); return out
    out["nodes"] = [n[-6:] for n in cluster.nodes_of(p)]
    body = list(p["instance"].values())[0]; iid = body["instanceId"]; rids = list(body["shardAssignments"]["runnerToShard"].keys())
    print(" placing on", out["nodes"], str(exo.req("POST", "/instance", {"instance": p["instance"]}))[:60], flush=True)
    try:
        ok, info = wait_ready(iid, runner_ids=rids)
        out["load_ok"] = ok
        if not ok: out["error"] = str(info)[:500]; print(" LOAD FAILED", out["error"], flush=True); return out
        out["load_secs"] = round(info); out["loaded"] = mem(); out["node_mem_loaded"] = node_mem()
        print(" loaded in %ds: %s nodes %s" % (out["load_secs"], out["loaded"], out["node_mem_loaded"]), flush=True)
        for tag, extra in variants:
            try: out["variants"].append(variant(model, tag, extra, sets))
            except Exception as e: print(" variant failed:", tag, repr(e)[:300], flush=True); out["variants"].append({"tag": tag, "error": repr(e)[:300]})
        out["after"] = mem(); out["node_mem_after"] = node_mem()
    finally:
        exo.req("DELETE", "/instance/" + iid); time.sleep(15); out["unloaded"] = mem(); print(" unloaded:", out["unloaded"], flush=True)
    return out
if __name__ == "__main__":
    # args: model place sets(comma: speed,general,coding,tools) variants-json
    model, place, sets = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    variants = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [["default", {}]]
    o = main(model, place, variants, sets)
    json.dump(o, open("r3-%s-%s-%s.json" % (model.split("/")[-1], place.replace(":", "_"), "+".join(sets)), "w"), indent=1)
