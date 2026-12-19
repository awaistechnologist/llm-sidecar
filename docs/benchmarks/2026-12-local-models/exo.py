"""Small helper for the local EXO API (this node only)."""
import json, sys, time, urllib.request, urllib.parse
B = "http://localhost:52415"
def req(method, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(B + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            t = f.read().decode()
    except urllib.error.HTTPError as e:
        return {"_http_error": e.code, "_body": e.read().decode()[:2000]}
    try: return json.loads(t)
    except Exception: return t
try: ME = req("GET", "/node_id")
except Exception: ME = None  # EXO not running (direct runs do not need it)
def previews(model):
    q = urllib.parse.urlencode([("model_id", model), ("node_ids", ME)])
    return req("GET", "/instance/previews?" + q)["previews"]
def local_preview(model, meta="MlxRing"):
    """A single-node placement on THIS machine only, or None."""
    out = []
    for p in previews(model):
        inst = p.get("instance")
        if not inst or p["instance_meta"] != meta: continue
        body = list(inst.values())[0]
        if list(body["shardAssignments"]["nodeToRunner"].keys()) == [ME]: out.append(p)
    # prefer Pipeline, fall back to Tensor (Gemma 4 requires it)
    out.sort(key=lambda p: p["sharding"] != "Pipeline")
    return out[0] if out else None
def shard(p):
    body = list(p["instance"].values())[0]
    return list(body["shardAssignments"]["runnerToShard"].values())[0]
def downloads():
    d = req("GET", "/state/downloads")
    res = {}
    for x in d.get(ME, []):
        t = list(x.keys())[0]; v = x[t]
        mc = list(v["shardMetadata"].values())[0]["modelCard"]
        if t != "DownloadPending": res[mc["modelId"]] = (t, v)
    return res
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "preview":
        for m in sys.argv[2:]:
            p = local_preview(m)
            errs = sorted({(q.get("error") or "")[:150] for q in previews(m) if q.get("error")})
            print(m, "->", (p["sharding"] + " single-node OK, delta %.1f GiB" % (list(p["memory_delta_by_node"].values())[0] / 2**30)) if p else "NO local placement", errs)
    elif cmd == "download":
        for m in sys.argv[2:]:
            p = local_preview(m)
            if not p: print(m, "no local preview"); continue
            print(m, req("POST", "/download/start", {"targetNodeId": ME, "shardMetadata": shard(p)}))
    elif cmd == "status":
        for m, (t, v) in downloads().items():
            extra = ""
            if t == "DownloadOngoing":
                pr = v.get("downloadProgress", {})
                extra = json.dumps({k: pr[k] for k in pr if k in ("downloaded", "total", "speed", "etaMs", "status")})[:300]
            elif t == "DownloadFailed": extra = json.dumps(v)[:300]
            print(t, m, extra)
