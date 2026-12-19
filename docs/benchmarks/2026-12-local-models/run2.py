"""Load one model via EXO (this laptop or both), then for each variant measure speed, time and accuracy."""
import json, statistics, sys, time, urllib.request
import exo, evalset, cluster
from run import mem, node_mem, wait_ready
CAP = 240  # seconds per question; slower than this counts as a miss ("too slow to be practical")
def chat(model, prompt, max_tokens, extra=None, cap=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra or {})
    r = urllib.request.Request(exo.B + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; think = ""; usage = None; chunks = 0; timed_out = False; cmd = None
    with urllib.request.urlopen(r, timeout=600) as f:
        for line in f:
            if cap and time.time() - t0 > cap: timed_out = True; break
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            try: j = json.loads(d)
            except Exception: continue
            cmd = cmd or j.get("id")
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices", []):
                dl = c.get("delta", {})
                piece = dl.get("content") or ""; tp = dl.get("reasoning_content") or dl.get("reasoning") or ""
                if (piece or tp) and first is None: first = time.time() - t0
                if piece or tp: chunks += 1
                text += piece; think += tp
    if timed_out:
        time.sleep(1)
        for t in list((exo.req("GET", "/state/tasks") or {}).keys()): exo.req("POST", "/v1/cancel/" + t)
        time.sleep(4)
    return {"text": text, "think": think, "ttft": first, "secs": time.time() - t0, "usage": usage, "chunks": chunks, "timed_out": timed_out}
def variant(model, tag, extra, full):
    v = {"tag": tag, "extra": extra}
    chat(model, "Say hi.", 300, extra, cap=120)
    sp = chat(model, "Write a detailed 500-word explanation of how a refrigerator works.", 700, extra, cap=300)
    u = sp["usage"] or {}; ct = u.get("completion_tokens") or sp["chunks"]
    v["speed"] = {"ttft_s": round(sp["ttft"] or 0, 2), "gen_tok_s": round(ct / max(sp["secs"] - (sp["ttft"] or 0), 1e-6), 1), "tokens": ct, "secs": round(sp["secs"], 1)}
    print(" [%s] speed: %s" % (tag, v["speed"]), flush=True)
    if not full: return v
    res = []
    for name, q, check in evalset.ITEMS:
        try:
            a = chat(model, q, 6000, extra, cap=CAP); good = (not a["timed_out"]) and bool(check(a["text"]))
        except Exception as e:
            a = {"text": "", "think": "", "secs": 0, "usage": None, "timed_out": False}; good = False; print("   err", e)
        res.append({"item": name, "ok": good, "secs": round(a["secs"], 1), "timed_out": a["timed_out"], "think_chars": len(a["think"]), "answer_tail": a["text"].strip()[-160:]})
        print("  [%s] %-15s %s %6.1fs%s | %s" % (tag, name, "PASS" if good else "FAIL", a["secs"], " TIMEOUT" if a["timed_out"] else "", a["text"].strip()[-60:].replace("\n", " ")), flush=True)
    secs = [x["secs"] for x in res]
    v.update(items=res, score=sum(x["ok"] for x in res), total=len(res), total_secs=round(sum(secs)), median_secs=round(statistics.median(secs), 1), max_secs=round(max(secs), 1), timeouts=sum(x["timed_out"] for x in res))
    print(" [%s] SCORE %d/%d | total %ds, median %.1fs, slowest %.1fs, timeouts %d" % (tag, v["score"], v["total"], v["total_secs"], v["median_secs"], v["max_secs"], v["timeouts"]), flush=True)
    return v
def main(model, place, variants, full):
    out = {"model": model, "place": place, "before": mem(), "node_mem_before": node_mem(), "variants": []}
    print("=== %s | %s | before %s nodes %s" % (model, place, out["before"], out["node_mem_before"]), flush=True)
    if place == "local": p = exo.local_preview(model)
    else:
        sharding, meta = place.split(":"); p = cluster.two_node(model, meta, sharding)
    if not p:
        out["error"] = "EXO offers no %s placement at current free memory" % place; print(" ", out["error"], flush=True); return out
    out["nodes"] = [n[-6:] for n in cluster.nodes_of(p)]
    iid = list(p["instance"].values())[0]["instanceId"]
    print(" placing on", out["nodes"], str(exo.req("POST", "/instance", {"instance": p["instance"]}))[:60], flush=True)
    try:
        rids = list(list(p["instance"].values())[0]["shardAssignments"]["runnerToShard"].keys())
        ok, info = wait_ready(iid, runner_ids=rids)
        out["load_ok"] = ok
        if not ok: out["error"] = str(info)[:500]; print(" LOAD FAILED", out["error"], flush=True); return out
        out["load_secs"] = round(info); out["loaded"] = mem(); out["node_mem_loaded"] = node_mem()
        print(" loaded in %ds: %s nodes %s" % (out["load_secs"], out["loaded"], out["node_mem_loaded"]), flush=True)
        for tag, extra in variants:
            try: out["variants"].append(variant(model, tag, extra, full))
            except Exception as e: print(" variant failed:", tag, repr(e)[:300], flush=True); out["variants"].append({"tag": tag, "error": repr(e)[:300]})
        out["after"] = mem()
    finally:
        exo.req("DELETE", "/instance/" + iid); time.sleep(12); out["unloaded"] = mem(); print(" unloaded:", out["unloaded"], flush=True)
    return out
if __name__ == "__main__":
    # args: model place full|speed variants-json
    model, place, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    variants = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [["default", {}]]
    o = main(model, place, variants, mode == "full")
    json.dump(o, open("res-%s-%s.json" % (model.split("/")[-1], place.replace(":", "_")), "w"), indent=1)
