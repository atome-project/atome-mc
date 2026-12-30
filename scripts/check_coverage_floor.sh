#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-sided coverage floor lock for the atome-mc workspace (line coverage,
# cargo-llvm-cov TOTAL). Fails only when coverage drops BELOW the floor;
# improvements pass with a note to raise the lock after review. Kept out
# of `make check-all` (instrumented rebuild is slow); run via
# `make check-coverage`.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v cargo-llvm-cov >/dev/null 2>&1; then
  if [[ "${ATOME_REQUIRE_COVERAGE:-0}" == "1" ]]; then
    echo "check_coverage_floor: error — cargo-llvm-cov not installed and ATOME_REQUIRE_COVERAGE=1" >&2
    exit 1
  fi
  echo "check_coverage_floor: note — cargo-llvm-cov not installed; skipping"
  exit 0
fi

FLOOR=85.94

total_line="$(cargo llvm-cov --workspace --summary-only | grep '^TOTAL' || true)"
if [[ -z "$total_line" ]]; then
  echo "check_coverage_floor: could not read llvm-cov TOTAL line" >&2
  exit 1
fi

# First percentage on the TOTAL line is line coverage (columns:
# name lines missed line% regions missed region% funcs missed func% ...).
pct="$(echo "$total_line" | grep -oE '[0-9]+\.[0-9]+%' | head -1 | tr -d '%')"
echo "check_coverage_floor: measured ${pct}% (floor ${FLOOR}%)"

if awk -v p="$pct" -v f="$FLOOR" 'BEGIN { exit !(p < f) }'; then
  echo "check_coverage_floor: REGRESSION — below floor" >&2
  exit 1
fi
if awk -v p="$pct" -v f="$FLOOR" 'BEGIN { exit !(p > f) }'; then
  echo "check_coverage_floor: above floor — consider raising the lock after review"
fi
echo "check_coverage_floor: OK"
