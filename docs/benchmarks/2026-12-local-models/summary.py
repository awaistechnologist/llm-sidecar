import json, glob, statistics
rows = []
def add(model, place, tag, speed, load, loaded, before, sets):
    rows.append(dict(model=model, place=place, tag=tag, speed=speed, load=load, loaded=loaded, before=before, **sets))
# baseline (run.py format)
for f in glob.glob("result-*.json"):
    o = json.load(open(f)); s = [x["secs"] for x in o["items"]]
    g = dict(score=sum(1 for x in o["items"] if x["ok"] and x["secs"] <= 240), raw=o["score"], total=o["total"], total_secs=round(sum(s)), median_secs=round(statistics.median(s), 1), max_secs=round(max(s), 1))
    add(o["model"], "local", "think", o["speed"], o.get("load_secs"), o.get("loaded"), o.get("before"), {"general": g})
for f in glob.glob("res-*.json"):
    o = json.load(open(f))
    for v in o.get("variants", []):
        g = {k: v[k] for k in ("score", "total", "total_secs", "median_secs", "max_secs", "timeouts") if k in v}
        add(o["model"], o["place"], v["tag"], v.get("speed"), o.get("load_secs"), o.get("loaded"), o.get("before"), {"general": g} if g else {})
    if o.get("error"): add(o["model"], o["place"], "ERROR " + o["error"][:60], None, None, None, None, {})
for f in glob.glob("r3-*.json"):
    o = json.load(open(f))
    for v in o.get("variants", []):
        add(o["model"], o["place"], v.get("tag"), v.get("speed"), o.get("load_secs"), o.get("loaded"), o.get("before"), {k: v[k] for k in ("general", "coding", "tools") if k in v})
    if o.get("error"): add(o["model"], o["place"], "ERROR " + o["error"][:60], None, None, None, None, {})
# merge rows with same key
m = {}
for r in rows:
    k = (r["model"].split("/")[-1], r["place"], r["tag"]); d = m.setdefault(k, {})
    for kk, vv in r.items():
        if vv is not None and vv != {} and (kk not in d or kk in ("general", "coding", "tools")): d[kk] = vv
def cell(d, k):
    x = d.get(k)
    if not x: return "-"
    s = "%d/%d" % (x["score"], x["total"])
    if "median_secs" in x: s += " med %.0fs tot %dm%02ds" % (x["median_secs"], x["total_secs"] // 60, x["total_secs"] % 60)
    elif "total_secs" in x: s += " %ds" % x["total_secs"]
    return s
print("%-24s %-16s %-8s %6s %5s %6s | %-26s | %-26s | %s" % ("model", "place", "mode", "tok/s", "load", "usedGB", "general", "coding", "tools"))
for k in sorted(m):
    d = m[k]; sp = d.get("speed") or {}; ld = d.get("loaded") or {}
    print("%-24s %-16s %-8s %6s %5s %6s | %-26s | %-26s | %s" % (k[0][:24], k[1], k[2][:8], sp.get("gen_tok_s", "-"), d.get("load", "-"), ld.get("used_gib", "-"), cell(d, "general"), cell(d, "coding"), cell(d, "tools")))
