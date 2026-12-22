"""Makes the earlier sets importable from a copy: visionset.py redraws its
images beside itself. Answers in code are run in the sandbox."""
import glob, os, shutil, sys, tempfile, types
import sandbox
_here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-12-local-models")
_d = tempfile.mkdtemp(prefix="bench-old-")
for f in glob.glob(_here + "/*set.py"): shutil.copy(f, _d)
sys.path.append(_d)
import evalset  # noqa: E402


def _run(cmd, capture_output=True, timeout=20):
    code, out = sandbox.python(open(cmd[-1], encoding="utf-8").read(), timeout=timeout)
    os.unlink(cmd[-1])
    return types.SimpleNamespace(returncode=code, stdout=out)


evalset.subprocess = types.SimpleNamespace(run=_run)
