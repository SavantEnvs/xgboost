#!/usr/bin/env bash
#
# mayhem/test.sh — run the xgboost C API known-answer self-test built by mayhem/build.sh
# (libsvm parsing counts, training accuracy, prediction round trips through the JSON and UBJSON
# model formats, model dump content, categorical splits, columnar categories) and report CTRF.
set -uo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${MAYHEM_JOBS:=$(nproc)}"
cd "$SRC"

emit_ctrf() {
  local tool="$1" passed="$2" failed="$3" skipped="${4:-0}" pending="${5:-0}" other="${6:-0}"
  local tests=$(( passed + failed + skipped + pending + other ))
  cat > "${CTRF_REPORT:-$SRC/ctrf-report.json}" <<JSON
{
  "results": {
    "tool": { "name": "$tool" },
    "summary": {
      "tests": $tests,
      "passed": $passed,
      "failed": $failed,
      "pending": $pending,
      "skipped": $skipped,
      "other": $other
    }
  }
}
JSON
  printf 'CTRF {"results":{"tool":{"name":"%s"},"summary":{"tests":%d,"passed":%d,"failed":%d,"pending":%d,"skipped":%d,"other":%d}}}\n' \
    "$tool" "$tests" "$passed" "$failed" "$pending" "$skipped" "$other"
  [ "$failed" -eq 0 ]
}

EXPECTED=9   # checks in mayhem/selftest.cc
bin="$SRC/build_tests/xgb_selftest"
if [ ! -x "$bin" ]; then
  echo "missing $bin — mayhem/build.sh should have built it" >&2
  emit_ctrf xgb-selftest 0 "$EXPECTED"
  exit 1
fi
out=$("$bin" "$SRC" 2>&1); rc=$?
echo "$out"
passed=$(grep -c '^PASS ' <<<"$out")
failed=$(grep -c '^FAIL ' <<<"$out")
# A run that stops early (or prints nothing) counts the missing checks as failures.
missing=$(( EXPECTED - passed - failed ))
[ "$missing" -gt 0 ] && failed=$(( failed + missing ))
grep -q '^SELFTEST_DONE failures=0$' <<<"$out" || [ "$failed" -gt 0 ] || failed=1
[ "$rc" -eq 0 ] || [ "$failed" -gt 0 ] || failed=1
emit_ctrf xgb-selftest "$passed" "$failed"
