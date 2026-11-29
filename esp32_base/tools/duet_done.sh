#!/bin/sh
# Log one finished small task on today's ledger of the product page (POST /api/product/event).
#   sh tools/duet_done.sh "wrote the abstract"          (port 8765, or DUET_PORT=8766 sh tools/duet_done.sh ...)
# A git hook or a shell alias can call it, so a real action becomes a real trigger:
#   .git/hooks/post-commit:   sh /path/to/esp32_base/tools/duet_done.sh "commit" >/dev/null 2>&1 || true
# Talks only to this Mac's panel server (127.0.0.1), bypasses any proxy, waits at most 3 s, opens no port itself.
LABEL="${1:-done}"
PORT="${DUET_PORT:-8765}"
# JSON-escape the label: backslashes and double quotes; control characters become spaces
ESC=$(printf '%s' "$LABEL" | tr '\000-\037' ' ' | sed 's/\\/\\\\/g; s/"/\\"/g' | cut -c1-80)
curl -s --noproxy '*' --max-time 3 -X POST -H 'Content-Type: application/json' \
  --data "{\"type\":\"done\",\"label\":\"$ESC\",\"simulated\":false,\"source\":\"shell\"}" \
  "http://127.0.0.1:$PORT/api/product/event" || { echo "duet_done: panel server not reachable on port $PORT" >&2; exit 1; }
echo
