#!/bin/sh
# /verify checks: every host/tests/test_verify_*.py, node --check on every web/verify/*.js, then every
# host/tests/verify_*_test.js. Stops at the first failure. Needs no board, opens no serial port (the simulator test
# uses the Mac simulator only), plays no sound, uses no network (the tests inject the weather and the clock).
#   sh tools/run_verify_checks.sh
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${DUET_PY:-$HERE/../duet_v0/.venv/bin/python}"   # set DUET_PY to use another Python
NODE="${DUET_NODE:-node}"
cd "$HERE/host" || exit 1

step() {  # step <name> <command...>; each step gets at most 600 s
  NAME="$1"; shift
  echo "== $NAME"
  perl -e 'alarm 600; exec @ARGV' "$@" || { echo "FAILED at step: $NAME"; exit 1; }
}

for t in tests/test_verify_*.py; do
  [ -f "$t" ] || continue
  step "$t" "$PY" "$t"
done
for j in duet_host/web/verify/*.js tests/verify_*_test.js; do
  [ -f "$j" ] || continue
  step "node --check $j" "$NODE" --check "$j"
done
for j in tests/verify_*_test.js; do
  [ -f "$j" ] || continue
  step "$j" "$NODE" "$j"
done
echo "All verify checks passed."
