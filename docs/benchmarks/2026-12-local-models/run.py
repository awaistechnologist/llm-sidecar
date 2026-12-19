"""Load one model on THIS node via EXO, measure memory + speed, run the eval, unload."""
import json, re, subprocess, sys, time, urllib.request
import exo, evalset, cluster
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
def mem():
    vm = sh("vm_stat"); page = int(re.search(r"page size of (\d+)", vm).group(1))
    p = {k.strip().strip('"'): int(re.sub(r"\D", "", v) or 0) for k, _, v in (l.partition(":") for l in vm.splitlines()[1:])}
    used = (p["Pages wired down"] + max(0, p["Anonymous pages"] - p.get("Pages purgeable", 0)) + p.get("Pages occupied by compressor", 0)) * page / 2**30
    swap = float(re.search(r"used = ([\d.]+)M", sh("sysctl -n vm.swapusage")).group(1)) / 1024
    free_pct = int(re.search(r"(\d+)%", sh("memory_pressure | tail -1")).group(1))
    return {"used_gib": round(used, 1), "avail_gib": round(36 - used, 1), "wired_gib": round(p["Pages wired down"] * page / 2**30, 1),
            "compressed_gib": round(p.get("Pages occupied by compressor", 0) * page / 2**30, 1), "swap_gib": round(swap, 2), "pressure_free_pct": free_pct}
def node_mem():
    d = exo.req("GET", "/state/nodeMemory")
    return {k[-6:]: round(v["ramAvailable"]["inBytes"] / 2**30, 1) for k, v in d.items()}
def chat(model, prompt, max_tokens, extra=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra or {})
    r = urllib.request.Request(exo.B + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; think = ""; usage = None; chunks = 0
    with urllib.request.urlopen(r, timeout=900) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            try: j = json.loads(d)
            except Exception: continue
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices", []):
                dl = c.get("delta", {})
                piece = dl.get("content") or ""; tp = dl.get("reasoning_content") or dl.get("reasoning") or ""
                if (piece or tp) and first is None: first = time.time() - t0
                if piece or tp: chunks += 1
                text += piece; think += tp
    return {"text": text, "think": think, "ttft": first, "secs": time.time() - t0, "usage": usage, "chunks": chunks}
def wait_ready(iid, timeout=900, runner_ids=None):
    t0 = time.time(); last = None
    while time.time() - t0 < timeout:
        st = exo.req("GET", "/state/runners")
        if runner_ids is not None:
            st = {k: v for k, v in st.items() if k in runner_ids}
            if len(st) < len(runner_ids): time.sleep(2); continue
        s = json.dumps(st)
        states = sorted(set(re.findall(r'"(Runner[A-Za-z]+)"', s)))
        if states != last: print("  runners:", states, "t=%.0fs" % (time.time() - t0), flush=True); last = states
        live = [x for x in states if x not in ("RunnerShuttingDown", "RunnerShutdown")]
        if "RunnerFailed" in s: return False, s[:600]
        if live and all(x in ("RunnerReady", "RunnerRunning") for x in live): return True, time.time() - t0
        time.sleep(2)
    return False, "timeout"
def main(model, think_extra=None, tag="", place="local"):
    out = {"model": model, "tag": tag, "before": mem()}
    print("before:", out["before"], flush=True)
    if place == "local": p = exo.local_preview(model)
    else:
        sharding, meta = place.split(":")  # e.g. Pipeline:MlxRing
        p = cluster.two_node(model, meta, sharding)
    out["place"] = place
    if not p:
        out["error"] = "EXO offers no %s placement at current free memory" % place; print(out["error"]); return out
    out["nodes"] = [n[-6:] for n in cluster.nodes_of(p)]; out["sharding"] = p["sharding"]; out["meta"] = p["instance_meta"]
    print("placing on", out["nodes"], p["sharding"], p["instance_meta"], flush=True)
    out["node_mem_before"] = node_mem()
    r = exo.req("POST", "/instance", {"instance": p["instance"]}); print("create:", str(r)[:200], flush=True)
    iid = list(p["instance"].values())[0]["instanceId"]
    try:
        ok, info = wait_ready(iid)
        out["load_ok"] = ok; out["load_secs"] = info if ok else None
        if not ok: out["error"] = str(info); print("LOAD FAILED", info); return out
        chat(model, "Say hi.", 2000, think_extra)  # warm-up
        out["loaded"] = mem(); out["node_mem_loaded"] = node_mem(); print("loaded:", out["loaded"], "node avail:", out["node_mem_loaded"], flush=True)
        # speed: long plain generation
        sp = chat(model, "Write a detailed 500-word explanation of how a refrigerator works.", 700, think_extra)
        u = sp["usage"] or {}; ct = u.get("completion_tokens") or sp["chunks"]
        out["speed"] = {"ttft_s": round(sp["ttft"] or 0, 2), "gen_tok_s": round(ct / max(sp["secs"] - (sp["ttft"] or 0), 1e-6), 1), "completion_tokens": ct, "usage": u}
        print("speed:", out["speed"], flush=True)
        res = []
        for name, q, check in evalset.ITEMS:
            try:
                a = chat(model, q, 6000, think_extra)
                good = bool(check(a["text"]))
            except Exception as e:
                a = {"text": "", "think": "", "secs": 0, "usage": None}; good = False; print("   err", e)
            res.append({"item": name, "ok": good, "secs": round(a["secs"], 1), "answer_tail": a["text"].strip()[-160:], "think_chars": len(a["think"]), "tokens": (a["usage"] or {}).get("completion_tokens")})
            print("  %-15s %s %5.1fs  think=%d  | %s" % (name, "PASS" if good else "FAIL", a["secs"], len(a["think"]), a["text"].strip()[-70:].replace("\n", " ")), flush=True)
        out["items"] = res; out["score"] = sum(x["ok"] for x in res); out["total"] = len(res); out["eval_secs"] = round(sum(x["secs"] for x in res))
        out["after"] = mem(); print("after:", out["after"], "SCORE %d/%d in %ds" % (out["score"], out["total"], out["eval_secs"]), flush=True)
    finally:
        print("delete:", str(exo.req("DELETE", "/instance/" + iid))[:120]); time.sleep(8); out["unloaded"] = mem(); print("unloaded:", out["unloaded"])
    return out
if __name__ == "__main__":
    model = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else "default"
    place = sys.argv[3] if len(sys.argv) > 3 else "local"
    extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
    o = main(model, extra, tag, place)
    json.dump(o, open("result-%s-%s.json" % (model.split("/")[-1], tag), "w"), indent=1)
