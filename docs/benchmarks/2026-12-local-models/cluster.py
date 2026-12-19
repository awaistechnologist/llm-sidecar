"""Cluster (both laptops) helpers on top of exo.py."""
import json, sys, urllib.parse
import exo
def all_previews(model):
    return exo.req("GET", "/instance/previews?" + urllib.parse.urlencode([("model_id", model)]))["previews"]
def nodes_of(p):
    return list(list(p["instance"].values())[0]["shardAssignments"]["nodeToRunner"].keys())
def two_node(model, meta="MlxRing", sharding=None):
    c = [p for p in all_previews(model) if p.get("instance") and p["instance_meta"] == meta and len(nodes_of(p)) == 2 and (sharding is None or p["sharding"] == sharding)]
    c.sort(key=lambda p: p["sharding"] != "Pipeline")
    return c[0] if c else None
def shards(p):
    b = list(p["instance"].values())[0]["shardAssignments"]
    return {n: b["runnerToShard"][r] for n, r in b["nodeToRunner"].items()}
def dl_status():
    d = exo.req("GET", "/state/downloads"); out = []
    for n, lst in d.items():
        for x in lst:
            t = list(x.keys())[0]; v = x[t]
            if t == "DownloadPending": continue
            mc = list(v["shardMetadata"].values())[0]["modelCard"]; pr = v.get("downloadProgress") or {}
            pct = 100 * pr.get("downloaded", {}).get("inBytes", 0) / max(pr.get("total", {}).get("inBytes", 1), 1) if pr else 100
            out.append((n[-6:], t.replace("Download", ""), mc["modelId"].split("/")[-1], round(pct), round(pr.get("speed", 0) / 1e6)))
    return sorted(out)
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "preview":
        for m in sys.argv[2:]:
            ps = all_previews(m); ok = [(p["sharding"], p["instance_meta"], len(nodes_of(p))) for p in ps if p.get("instance")]
            errs = sorted({(p.get("error") or "")[:140] for p in ps if p.get("error")})
            print(m.split("/")[-1], "placements:", ok or "NONE", errs)
    elif cmd == "download":
        for m in sys.argv[2:]:
            p = two_node(m)
            if not p: print(m, "no two-node placement"); continue
            for n, sh in shards(p).items(): print(m.split("/")[-1], n[-6:], exo.req("POST", "/download/start", {"targetNodeId": n, "shardMetadata": sh}))
    elif cmd == "status":
        for r in dl_status(): print("%s %-9s %-40s %3d%% %4d MB/s" % r)
