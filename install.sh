#!/usr/bin/env bash
# Install llm-sidecar into a local virtualenv.
#
# Safe to re-run: an existing venv is reused and the install is refreshed.
# Nothing is written outside this directory, and nothing is installed globally.
set -euo pipefail

cd "$(dirname "$0")"

BOLD=$'\033[1m'; DIM=$'\033[2m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
RED=$'\033[31m'; RESET=$'\033[0m'
ok()   { echo "  ${GREEN}✓${RESET} $*"; }
warn() { echo "  ${YELLOW}!${RESET} $*"; }
bad()  { echo "  ${RED}✗${RESET} $*"; }

echo
echo "${BOLD}llm-sidecar — install${RESET}"
echo

# ── Python ────────────────────────────────────────────────────────────────────
# 3.11 is the floor: the codebase uses `X | Y` unions at runtime.
PYTHON=""
for candidate in python3.14 python3.13 python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)' 2>/dev/null; then
      PYTHON="$candidate"
      break
    fi
  fi
done

if [ -z "$PYTHON" ]; then
  bad "Python 3.11 or newer is required, and I couldn't find one."
  echo "     macOS:  brew install python@3.13"
  echo "     Ubuntu: sudo apt install python3.13 python3.13-venv"
  exit 1
fi
ok "Python $("$PYTHON" -c 'import platform; print(platform.python_version())') ($PYTHON)"

# ── virtualenv ────────────────────────────────────────────────────────────────
if [ -d .venv ]; then
  ok "Reusing existing .venv"
else
  "$PYTHON" -m venv .venv
  ok "Created .venv"
fi

echo "  … installing dependencies (this takes a minute)"
./.venv/bin/pip install --quiet --upgrade pip
./.venv/bin/pip install --quiet -e ".[all]"
ok "Installed llm-sidecar $(./.venv/bin/python -c 'import llm_sidecar; print(llm_sidecar.__version__)')"

# ── what it can reach, and the questions ──────────────────────────────────────
# `setup` looks at the machine (Ollama, local servers, models, key, search,
# service) and asks about what is missing. Without a terminal to ask on
# (CI, a piped install) `doctor` reports the same things and asks nothing.
echo
if [ -t 0 ] && [ -t 1 ]; then
  ./.venv/bin/llm-sidecar setup || true
else
  ./.venv/bin/llm-sidecar doctor || true
fi

# ── next steps ────────────────────────────────────────────────────────────────
REPO="$(pwd)"
echo
echo "${BOLD}Done. Next:${RESET}"
echo
echo "  ./.venv/bin/llm-sidecar setup     run those questions again"
echo "  ./run.sh                          start the daemon + dashboard"
echo "  ./.venv/bin/llm-sidecar status    what it can see"
echo "  ./.venv/bin/llm-sidecar answer \"what is the population of Iran?\""
echo
echo "${DIM}To use it from an MCP client (Claude Desktop, Cursor, …), add:${RESET}"
echo
cat <<JSON
  {"mcpServers": {"llm-sidecar": {
    "command": "$REPO/.venv/bin/python",
    "args": ["-m", "llm_sidecar.mcp_server"]}}}
JSON
echo
