#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Drift detector for hand-maintained status claims in docs: every
# numeric status claim below must match the live-measured value, so
# docs cannot silently lag the code (the defect class found in the
# 2026-12-25 audit). Fails until the docs are updated after a
# reviewed change — mirrors check_trusted_count.sh discipline.
set -euo pipefail
cd "$(dirname "$0")/.."

issues=0
bt='`'

# 1. Rocq Qed. total vs claims across governance, onboarding, and Rocq docs.
qed="$( { grep -h '^Qed\.' rocq/theories/*.v || true; } | wc -l | tr -d '[:space:]')"
for f in doc/PROOF-LAYERS.md doc/BRIDGE-MAP.md doc/TESTING-AND-PROMOTION.md \
         doc/TODO.md doc/TCB-BOUNDARIES.md doc/OVERVIEW.md \
         doc/ARCHITECTURE-GUIDE.md README.md rocq/README.md; do
  if ! grep -qE "(^|[^0-9])${qed}${bt}? (Qeds|${bt}Qed|Qed\.)" "$f"; then
    echo "check_status_claims: $f does not claim the live Qed. total ($qed)" >&2
    issues=$((issues + 1))
  fi
done

# 2. Print Assumptions audited theorem count vs claims across docs.
theorems="$( { grep -E '^[[:space:]]*"L1_MC_' scripts/check_rocq_assumptions.sh || true; } | wc -l | tr -d '[:space:]')"
for f in doc/PROOF-LAYERS.md doc/BRIDGE-MAP.md doc/TESTING-AND-PROMOTION.md \
         doc/TODO.md doc/TCB-BOUNDARIES.md doc/OVERVIEW.md \
         doc/ARCHITECTURE-GUIDE.md README.md rocq/README.md; do
  if ! grep -qE "(^|[^0-9])${theorems}(/${theorems})?${bt}?[[:space:]-]+(audited |headline |closed )?theorem|${theorems}/${theorems}" "$f"; then
    echo "check_status_claims: $f does not claim the live audited theorem count ($theorems)" >&2
    issues=$((issues + 1))
  fi
done

# 3. Kani harness count vs the "N/N" claims across docs.
kani="$( { grep -h '#\[kani::proof\]' crates/*/src/kani_harnesses.rs || true; } | wc -l | tr -d '[:space:]')"
for f in README.md CHANGELOG.md doc/PROOF-LAYERS.md doc/BRIDGE-MAP.md \
         doc/TESTING-AND-PROMOTION.md doc/TODO.md doc/TCB-BOUNDARIES.md; do
  if ! grep -q "${kani}/${kani}" "$f"; then
    echo "check_status_claims: $f does not claim ${kani}/${kani} Kani harnesses" >&2
    issues=$((issues + 1))
  fi
done

# 4. Bridge-map row count vs its own locked Count line.
rows="$(grep -cE '^\| MC-[A-Z]+-[0-9]+' doc/BRIDGE-MAP.md || true)"
if ! grep -q "\*\*Count:\*\* ${rows} rows" doc/BRIDGE-MAP.md; then
  echo "check_status_claims: BRIDGE-MAP Count line != live row count ($rows)" >&2
  issues=$((issues + 1))
fi

# 5. Coverage floor consistency between script lock and TESTING doc.
floor="$(grep -E '^FLOOR=' scripts/check_coverage_floor.sh | cut -d= -f2)"
if ! grep -q "${floor}%" doc/TESTING-AND-PROMOTION.md; then
  echo "check_status_claims: TESTING doc does not state the ${floor}% coverage floor" >&2
  issues=$((issues + 1))
fi

# 6. Creusot .coma artifact total and warning lock consistency.
coma="$(find verif -type f -name '*.coma' | wc -l | tr -d '[:space:]')"
for f in README.md verif/README.md doc/PROOF-LAYERS.md doc/BRIDGE-MAP.md \
         doc/TESTING-AND-PROMOTION.md doc/TODO.md doc/TCB-BOUNDARIES.md \
         doc/ROADMAP.md; do
  if ! grep -q "/${coma}" "$f"; then
    echo "check_status_claims: $f does not reference the live Creusot .coma total (/$coma)" >&2
    issues=$((issues + 1))
  fi
done

cwarn="$(grep -E '^EXPECTED_TOTAL=' scripts/check_creusot_warnings.sh | cut -d= -f2)"
for f in README.md verif/README.md doc/PROOF-LAYERS.md doc/TESTING-AND-PROMOTION.md; do
  if ! grep -q "${cwarn}/${cwarn}" "$f"; then
    echo "check_status_claims: $f does not state the ${cwarn}/${cwarn} Creusot warning lock" >&2
    issues=$((issues + 1))
  fi
done

if [[ "$issues" -gt 0 ]]; then
  echo "check_status_claims: $issues drifted claim(s) — update docs after review" >&2
  exit 1
fi
echo "check_status_claims: OK (qed=$qed theorems=$theorems kani=$kani rows=$rows floor=$floor coma=$coma cwarn=$cwarn)"
