#!/usr/bin/env bash
# Run oMLX at login as a background service, on 127.0.0.1 only.
#   usage: scripts/omlx-service.sh install|uninstall
# Its settings (idle unload, model folder) stay in ~/.omlx/settings.json.
set -euo pipefail

[ "$(uname)" = Darwin ] || { echo "macOS only." >&2; exit 1; }
LABEL=com.llm-sidecar.omlx
PORT="${OMLX_PORT:-8000}"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/llm-sidecar-omlx.log"
DOMAIN="gui/$(id -u)"

case "${1:-}" in
install)
  BIN="$(command -v omlx || true)"
  [ -n "$BIN" ] || { echo "omlx isn't installed. See https://github.com/jundot/omlx" >&2; exit 1; }
  mkdir -p "$(dirname "$PLIST")" "$(dirname "$LOG")"
  # Keep the log small: launchd only appends to it.
  if [ -f "$LOG" ] && [ "$(stat -f %z "$LOG")" -gt 5242880 ]; then : > "$LOG"; fi
  cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$BIN</string><string>serve</string>
    <string>--host</string><string>127.0.0.1</string>
    <string>--port</string><string>$PORT</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
  <key>WorkingDirectory</key><string>$HOME</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
PLIST
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  # bootout returns before the old one is gone.
  for _ in 1 2 3 4 5; do launchctl bootstrap "$DOMAIN" "$PLIST" 2>/dev/null && break; sleep 2; done
  launchctl print "$DOMAIN/$LABEL" >/dev/null && echo "oMLX runs at login on 127.0.0.1:$PORT. Log: $LOG"
  ;;
uninstall)
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed the oMLX service."
  ;;
*)
  echo "usage: $0 install|uninstall" >&2; exit 2 ;;
esac
