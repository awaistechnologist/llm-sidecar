"""Which app made a daemon request, for the usage log.

The log said what was asked for and never who asked, so "something keeps
loading a 17 GB model" had no answer. A request from this machine comes from
a process that can be named: the connection's source port leads to it.

What is recorded is short and local to the usage log: the program's name, the
name of the folder it runs in (not its path), and the client library. A tool
that wants to name itself sends `X-Sidecar-Caller`.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from contextvars import ContextVar

logger = logging.getLogger("llm_sidecar.caller")

HEADER = "x-sidecar-caller"
MAX_LEN = 80
current: ContextVar[str] = ContextVar("llm_sidecar_caller", default="")

_UNSAFE = re.compile(r"[^\w .@/:+()-]")


def _clean(text: str) -> str:
    return _UNSAFE.sub("", text or "").strip()[:MAX_LEN]


def _lsof(*args: str) -> list[str]:
    exe = shutil.which("lsof") or ("/usr/sbin/lsof" if os.path.exists("/usr/sbin/lsof") else None)
    if not exe:
        return []
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return []
    return r.stdout.splitlines()


def process_on_port(port: int) -> str:
    """"python in my-project" for the local process whose end of a connection
    is `port`, or "" when it cannot be told (another user's, or no lsof)."""
    pid = name = None
    found = None
    for line in _lsof("-nP", f"-iTCP:{port}", "-sTCP:ESTABLISHED", "-Fpcn"):
        if line.startswith("p"):
            pid = line[1:]
        elif line.startswith("c"):
            name = line[1:]
        elif line.startswith("n") and pid != str(os.getpid()):
            # n127.0.0.1:52001->127.0.0.1:4001 — ours is the local end.
            if line[1:].split("->")[0].rsplit(":", 1)[-1] == str(port):
                found = (pid, name)
                break
    if not found:
        return ""
    pid, name = found
    folder = next((os.path.basename(line[1:].rstrip("/")) for line in
                   _lsof("-a", "-p", pid, "-d", "cwd", "-Fn") if line.startswith("n")), "")
    return f"{name} in {folder}" if folder else str(name)


def describe(headers, client_host: str | None, client_port: int | None) -> str:
    named = _clean(headers.get(HEADER, ""))
    if named:
        return named
    agent = _clean((headers.get("user-agent") or "").split(" ")[0])
    process = ""
    if client_port and (client_host or "") in ("127.0.0.1", "::1"):
        process = _clean(process_on_port(client_port))
    return " · ".join(p for p in (process, agent) if p)[:MAX_LEN]
