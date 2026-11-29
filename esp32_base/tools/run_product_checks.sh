#!/bin/sh
# Product checks: every host/tests/test_product_*.py, node --check on every web/product/*.js, then every
# host/tests/product_*_test.js. Stops at the first failure. Needs no board, opens no serial port, plays no sound,
# uses no network (the tests inject the weather, clock and idle readers).
#   sh tools/run_product_checks.sh
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${DUET_PY:-$HERE/../duet_v0/.venv/bin/python}"   # set DUET_PY to use another Python
NODE="${DUET_NODE:-node}"
cd "$HERE/host" || exit 1

step() {  # step <name> <command...>; each step gets at most 600 s
  NAME="$1"; shift
  echo "== $NAME"
  perl -e 'alarm 600; exec @ARGV' "$@" || { echo "FAILED at step: $NAME"; exit 1; }
}

for t in tests/test_product_*.py; do
  [ -f "$t" ] || continue
  step "$t" "$PY" "$t"
done
for j in duet_host/web/product/*.js tests/product_*_test.js; do
  [ -f "$j" ] || continue
  step "node --check $j" "$NODE" --check "$j"
done
for j in tests/product_*_test.js; do
  [ -f "$j" ] || continue
  step "$j" "$NODE" "$j"
done
echo "All product checks passed."
