"""Direct single-laptop runner: no EXO. Starts mlx_vlm.server for one model, runs the same test sets, stops it.
args: model(hf id or path) sets variants-json [label]"""
import json, os, signal, subprocess, sys, time, urllib.request
import exo
PORT = 18431
exo.B = "http://127.0.0.1:%d" % PORT
_req = exo.req
def req(method, path, body=None, timeout=30):
    if path.startswith("/state") or path.startswith("/v1/cancel"): return {}
    return _req(method, path, body, timeout)
exo.req = req
import run3, run4  # run4 patches run3.variant with hard + vision
from run import mem
PY = os.environ.get("MLX_PYTHON", sys.executable)  # a Python with mlx-vlm installed
def main(model, sets, variants, label):
    out = {"model": label, "place": "direct", "sets": sets, "before": mem(), "variants": []}
    print("=== %s | direct (no EXO) | %s | before %s" % (label, sets, out["before"]), flush=True)
    log = open("srv-%s.log" % label, "w"); t0 = time.time()
    p = subprocess.Popen([PY, "-m", "mlx_vlm.server", "--model", model, "--host", "127.0.0.1", "--port", str(PORT), "--trust-remote-code"], stdout=log, stderr=log)
    try:
        ok = False
        while time.time() - t0 < 900 and p.poll() is None:
            try:
                r = _req("POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "enable_thinking": False}, timeout=120)
                if isinstance(r, dict) and r.get("choices"): ok = True; break
            except Exception: pass
            time.sleep(3)
        if not ok:
            out["error"] = "server did not come up (exit %s)" % p.poll(); print(" LOAD FAILED", out["error"], flush=True); return out
        out["load_secs"] = round(time.time() - t0); out["loaded"] = mem(); print(" loaded in %ds: %s" % (out["load_secs"], out["loaded"]), flush=True)
        for tag, extra in variants:
            try: out["variants"].append(run3.variant(model, tag, extra, sets))
            except Exception as e: print(" variant failed:", tag, repr(e)[:300], flush=True); out["variants"].append({"tag": tag, "error": repr(e)[:300]})
        out["after"] = mem(); print(" after:", out["after"], flush=True)
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(30)
        except Exception: p.kill()
        time.sleep(10); out["unloaded"] = mem(); print(" unloaded:", out["unloaded"], flush=True)
    return out
if __name__ == "__main__":
    model, sets = sys.argv[1], sys.argv[2].split(",")
    variants = json.loads(sys.argv[3]) if len(sys.argv) > 3 else [["default", {}]]
    label = sys.argv[4] if len(sys.argv) > 4 else model.rstrip("/").split("/")[-1].replace("mlx-community--", "")
    o = main(model, sets, variants, label)
    json.dump(o, open("r5-%s.json" % label, "w"), indent=1)
