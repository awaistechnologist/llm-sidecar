"""Run code a model wrote: no network, and no writing outside its folder."""
import os, subprocess, sys, tempfile
PY = os.path.realpath(sys.executable)


def run(cmd, cwd, timeout=20):
    cwd = os.path.realpath(cwd)
    rules = ("(version 1)(allow default)(deny network*)(deny file-write*)"
             f'(allow file-write* (subpath "{cwd}") (literal "/dev/null"))'
             # Nor reading what is private here.
             f'(deny file-read* (subpath "{os.path.expanduser("~")}/.ssh") (subpath "{os.path.expanduser("~")}/.config") (subpath "{os.path.expanduser("~")}/Documents"))'
             f'(allow file-read* (subpath "{cwd}"))')
    try:
        p = subprocess.run(["/usr/bin/sandbox-exec", "-p", rules, *cmd], cwd=cwd, capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL,
                           env={"PATH": "/usr/bin:/bin", "HOME": cwd, "TMPDIR": cwd, "PYTHONDONTWRITEBYTECODE": "1"})
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, f"stopped after {timeout} s"


def python(source, files=None, timeout=20):
    with tempfile.TemporaryDirectory() as d:
        for name, text in (files or {}).items():
            open(os.path.join(d, name), "w", encoding="utf-8").write(text)
        open(os.path.join(d, "_check.py"), "w", encoding="utf-8").write(source)
        return run([PY, "_check.py"], d, timeout)
