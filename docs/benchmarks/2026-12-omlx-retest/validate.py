"""Every agent task must fail as given and pass once solved."""
import sandbox
from agentset import TASKS
for name, t in TASKS.items():
    solved = {**t["files"], **(t["solution"] or {})}
    if t["solution"] is None:
        import re
        solved = {f: re.sub(r"fetch_usr\b", "load_user", s) for f, s in t["files"].items()}
    a, b = sandbox.python(t["hidden"], t["files"]), sandbox.python(t["hidden"], solved)
    print(f"{name:<14} as given: {'FAILS' if a[0] else 'passes?!'}   solved: {'passes' if not b[0] else 'FAILS ' + b[1][-300:]}")
print(sandbox.python("""
import os, urllib.request as u
for what, f in (("network", lambda: u.urlopen("http://127.0.0.1:1", timeout=2)), ("write", lambda: open("/tmp/x-escape", "w")),
                ("read keys", lambda: os.listdir("KEYS"))):
    try: f(); print(what, "ALLOWED")
    except Exception as e: print(what, "refused:", str(e)[:60])
""".replace("KEYS", __import__("os").path.expanduser("~/.ssh")))[1])
