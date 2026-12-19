"""Run the test sets against an already-running OpenAI-compatible server (oMLX). args: base-url model sets variants-json label"""
import json, sys
import exo
exo.B = sys.argv[1]
_req = exo.req
exo.req = lambda method, path, body=None, timeout=30: {} if (path.startswith("/state") or path.startswith("/v1/cancel")) else _req(method, path, body, timeout)
import run3, run4
from run import mem
model, sets, variants, label = sys.argv[2], sys.argv[3].split(","), json.loads(sys.argv[4]), sys.argv[5]
out = {"model": label, "place": "omlx", "sets": sets, "loaded": mem(), "variants": []}
print("=== %s | oMLX direct | %s | loaded %s" % (label, sets, out["loaded"]), flush=True)
for tag, extra in variants:
    try: out["variants"].append(run3.variant(model, tag, extra, sets))
    except Exception as e: print(" variant failed:", tag, repr(e)[:300], flush=True); out["variants"].append({"tag": tag, "error": repr(e)[:300]})
out["after"] = mem(); print(" after:", out["after"], flush=True)
json.dump(out, open("r6-%s.json" % label, "w"), indent=1)
