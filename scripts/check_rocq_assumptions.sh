#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Print Assumptions audit on the proved Layer 1 headline theorems.
# Fail-closed:
#   - Every pure Z/Q/nat theorem in CLOSED_THEOREMS must report
#     "Closed under the global context" (zero axioms).
#   - Every Flocq R-based theorem in STDLIB_CLASSICAL_THEOREMS may depend
#     ONLY on standard Rocq stdlib classical-reals axioms (zero custom
#     axioms, zero kernel machine-float axioms).
#   - Any unapproved axiom, constant, or theorem-count mismatch fails closed.
# Skips with a note when no proof has landed or when no Rocq toolchain is
# available (unless ATOME_REQUIRE_ROCQ=1).
set -euo pipefail
cd "$(dirname "$0")/.."
ROCQ_SWITCH="${ROCQ_SWITCH:-atome-rocq}"

if ! grep -qE '^[[:space:]]*Qed\.' rocq/theories/*.v 2>/dev/null; then
  echo "note: no code-position Qed. yet; assumptions audit not active"
  exit 0
fi

# Locate rocq: PATH first, then the locked opam switch.
if command -v rocq >/dev/null 2>&1; then
  ROCQ=(rocq)
elif command -v opam >/dev/null 2>&1 \
    && grep -qx "$ROCQ_SWITCH" <<< "$(opam switch list --color=never --short 2>/dev/null || true)"; then
  ROCQ=(opam exec --switch="$ROCQ_SWITCH" -- rocq)
else
  if [[ "${ATOME_REQUIRE_ROCQ:-0}" == "1" ]]; then
    echo "error: rocq not found (ATOME_REQUIRE_ROCQ=1)" >&2
    exit 1
  fi
  echo "note: rocq not found (PATH or switch '$ROCQ_SWITCH'); skipping audit"
  exit 0
fi

VO_DIR=rocq/_build/default/theories
if [[ ! -d "$VO_DIR" ]] || ! ls "$VO_DIR"/*.vo >/dev/null 2>&1; then
  echo "error: no compiled theories in $VO_DIR; run 'make rocq' first" >&2
  exit 1
fi

MODULES=(
  L1_MC_Compaction
  L1_MC_Prng
  L1_MC_XsSearch
  L1_MC_Wilks
  L1_MC_Estimators
  L1_MC_Woodcock
  L1_MC_Reduction
)

# Pure Z/Q/nat headline theorems and witnesses: strictly zero axioms
# ("Closed under the global context").
CLOSED_THEOREMS=(
  "L1_MC_Compaction offsets_length"
  "L1_MC_Compaction prefix_sum_correct"
  "L1_MC_Compaction stable_gather_exact"
  "L1_MC_Compaction compaction_deterministic"
  "L1_MC_Prng mix64_bijective"
  "L1_MC_Prng splitmix64_step_bijective"
  "L1_MC_Prng stream_range_disjoint"
  "L1_MC_Prng stream_word_disjoint"
  "L1_MC_Prng stream_deterministic"
  "L1_MC_Prng golden_gcd_m64"
  "L1_MC_Prng iter_step_closed_form"
  "L1_MC_Prng iter_step_period"
  "L1_MC_Prng iter_step_no_shorter_period"
  "L1_MC_Prng splitmix64_full_period"
  "L1_MC_Prng witness_golden_gcd"
  "L1_MC_Prng witness_iter_step_1_word"
  "L1_MC_Prng witness_iter_step_4_word"
  "L1_MC_Prng witness_full_period_zero"
  "L1_MC_XsSearch bracket_correct"
  "L1_MC_XsSearch bracket_unique"
  "L1_MC_XsSearch bracket_tie_rule"
  "L1_MC_Wilks wilks_59_power_bound"
  "L1_MC_Wilks wilks_59_coverage_arithmetic"
  "L1_MC_Wilks qpow_monotone"
  "L1_MC_Wilks wilks_power_bound_general"
  "L1_MC_Wilks wilks_coverage_arithmetic_general"
  "L1_MC_Wilks union_bound_two"
  "L1_MC_Wilks wilks_bonferroni_union"
  "L1_MC_Wilks wilks_bonferroni_union_budget"
  "L1_MC_Wilks risk_sum_le_alpha_sum"
  "L1_MC_Wilks witness_budget_holds"
  "L1_MC_Wilks witness_union_bound"
  "L1_MC_Wilks witness_union_budget"
  "L1_MC_Wilks witness_power_100"
  "L1_MC_Estimators geom_identity"
  "L1_MC_Estimators collision_unbiased"
  "L1_MC_Estimators track_length_unbiased"
  "L1_MC_Estimators total_probability"
  "L1_MC_Estimators witness_estimator_equality"
  "L1_MC_Estimators witness_collision_value"
  "L1_MC_Estimators witness_track_length_value"
  "L1_MC_Estimators signed_crossing_cancel"
  "L1_MC_Estimators surface_current_eq_leakage"
  "L1_MC_Estimators surface_current_consistent"
  "L1_MC_Estimators collision_surface_balance"
  "L1_MC_Estimators track_length_surface_balance"
  "L1_MC_Estimators witness_capture_value"
  "L1_MC_Estimators witness_surface_current_value"
  "L1_MC_Estimators witness_surface_current_balance"
  "L1_MC_Estimators witness_surface_current_via_theorem"
  "L1_MC_Woodcock rejection_correct"
  "L1_MC_Woodcock rejection_correct_pos"
  "L1_MC_Woodcock woodcock_unbiased"
  "L1_MC_Woodcock analog_unbiased"
  "L1_MC_Woodcock delta_capture"
  "L1_MC_Woodcock virtual_fraction_bound"
  "L1_MC_Woodcock majorant_construction_sound"
  "L1_MC_Woodcock majorant_valid_of_rejection_all"
  "L1_MC_Woodcock witness_rejection"
  "L1_MC_Woodcock witness_unbiased"
  "L1_MC_Woodcock witness_capture_value"
  "L1_MC_Woodcock witness_delta_value"
  "L1_MC_Woodcock majorant_nonlinear_counterexample"
  "L1_MC_Reduction fold_right_Qplus_perm"
  "L1_MC_Reduction two_pass_cta_arrival_independent"
  "L1_MC_Reduction two_pass_canonical_arrival_independent"
  "L1_MC_Reduction witness_permutation"
  "L1_MC_Reduction witness_partials_value"
  "L1_MC_Reduction witness_reduce_value"
  "L1_MC_Reduction witness_reduce_value_sched2"
  "L1_MC_Reduction witness_arrival_independent_refl"
  "L1_MC_Reduction witness_arrival_independent_via_theorem"
)

# Flocq R-based IEEE-754 binary64 theorems and witnesses (MC-XS-3 and
# MC-RED-2): standard Rocq stdlib classical-reals axioms ONLY, zero custom
# axioms.
STDLIB_CLASSICAL_THEOREMS=(
  "L1_MC_XsSearch interp_error_bound_flt"
  "L1_MC_XsSearch interp_error_bound_no_underflow"
  "L1_MC_XsSearch interp_error_bound"
  "L1_MC_XsSearch interp_error_bound_normal"
  "L1_MC_XsSearch witness_b64_interp_midpoint"
  "L1_MC_XsSearch witness_interp_error_bound_nonvac"
  "L1_MC_Reduction b64_plus_rel_error"
  "L1_MC_Reduction pass1_f64_error_bound"
  "L1_MC_Reduction two_pass_error_bound"
  "L1_MC_Reduction two_pass_f64_cta_perm_independent"
  "L1_MC_Reduction witness_two_pass_f64_value"
  "L1_MC_Reduction witness_two_pass_error_bound_nonvac"
)

AUDIT_DIR=$(mktemp -d)
trap 'rm -rf "$AUDIT_DIR"' EXIT

AUDIT_CLOSED_V="$AUDIT_DIR/AuditClosed.v"
{
  echo "(* generated by scripts/check_rocq_assumptions.sh -- do not edit *)"
  for m in "${MODULES[@]}"; do
    echo "Require AtomeMc.$m."
  done
  for t in "${CLOSED_THEOREMS[@]}"; do
    echo "Print Assumptions AtomeMc.${t/ /.}."
  done
} > "$AUDIT_CLOSED_V"

if ! "${ROCQ[@]}" compile -Q "$VO_DIR" AtomeMc "$AUDIT_CLOSED_V" \
    > "$AUDIT_DIR/closed.txt" 2>&1; then
  echo "error: closed-theorem assumptions audit failed to compile:" >&2
  cat "$AUDIT_DIR/closed.txt" >&2
  exit 1
fi

closed_strict=$(grep -c "Closed under the global context" "$AUDIT_DIR/closed.txt" || true)
want_closed=${#CLOSED_THEOREMS[@]}
if grep -qE "^Axioms:|^Constants?:|^Opaque constants:" "$AUDIT_DIR/closed.txt"; then
  echo "error: pure Z/Q/nat theorems must be axiom-free, but reported axioms:" >&2
  grep -A6 -E "^Axioms:|^Constants?:|^Opaque constants:" "$AUDIT_DIR/closed.txt" >&2
  exit 1
fi
if [[ "$closed_strict" -ne "$want_closed" ]]; then
  echo "error: expected $want_closed 'Closed under the global context' reports," >&2
  echo "       got $closed_strict; audit output:" >&2
  cat "$AUDIT_DIR/closed.txt" >&2
  exit 1
fi

AUDIT_CLASSICAL_V="$AUDIT_DIR/AuditClassical.v"
{
  echo "(* generated by scripts/check_rocq_assumptions.sh -- do not edit *)"
  for m in "${MODULES[@]}"; do
    echo "Require AtomeMc.$m."
  done
  for t in "${STDLIB_CLASSICAL_THEOREMS[@]}"; do
    echo "Print Assumptions AtomeMc.${t/ /.}."
  done
} > "$AUDIT_CLASSICAL_V"

if ! "${ROCQ[@]}" compile -Q "$VO_DIR" AtomeMc "$AUDIT_CLASSICAL_V" \
    > "$AUDIT_DIR/classical.txt" 2>&1; then
  echo "error: Flocq assumptions audit failed to compile:" >&2
  cat "$AUDIT_DIR/classical.txt" >&2
  exit 1
fi

want_classical=${#STDLIB_CLASSICAL_THEOREMS[@]}
python3 - "$AUDIT_DIR/classical.txt" "$want_closed" "$want_classical" <<'PY'
import pathlib
import re
import sys

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
want_closed = int(sys.argv[2])
want_classical = int(sys.argv[3])

ALLOWED_STDLIB_PREFIXES = (
    "ClassicalDedekindReals.",
    "Classical_Prop.",
    "Classical_Pred_Type.",
    "FunctionalExtensionality.",
    "IndefiniteDescription.",
    "ProofIrrelevance.",
    "Choice.",
    "Epsilon.",
    "RelationalChoice.",
    "Logic.",
    "Stdlib.Reals.",
    "Coq.Reals.",
    "Stdlib.Logic.",
    "Coq.Logic.",
)

ALLOWED_EXACT = {
    "classic",
    "functional_extensionality_dep",
    "constructive_indefinite_description",
    "sig_forall_dec",
    "sig_not_dec",
    "dependent_unique_choice",
    "proof_irrelevance",
}

def classify(name: str) -> str:
    if name.startswith("AtomeMc."):
        return "FORBIDDEN"
    if name in ALLOWED_EXACT or name.startswith(ALLOWED_STDLIB_PREFIXES):
        return "OK-STDLIB"
    if any(tok in name for tok in (
        "ClassicalDedekindReals",
        "functional_extensionality",
        "constructive_indefinite_description",
        "sig_forall_dec",
        "sig_not_dec",
        "proof_irrelevance",
    )):
        return "OK-STDLIB"
    return "FORBIDDEN"

stdlib_axioms = set()
disallowed = []
closed_in_classical = 0
stdlib_only_count = 0
in_axioms = False

def finish_block():
    global stdlib_only_count, in_axioms
    if in_axioms:
        stdlib_only_count += 1
    in_axioms = False

for line in text.splitlines():
    stripped = line.strip()
    if stripped == "Closed under the global context":
        finish_block()
        closed_in_classical += 1
        continue
    if stripped == "Axioms:":
        finish_block()
        in_axioms = True
        continue
    if re.match(r"^(Constants?|Opaque constants|Section Variables|Context):", stripped):
        disallowed.append(stripped)
        continue
    if in_axioms:
        if not stripped:
            finish_block()
            continue
        if not line.startswith((" ", "\t")):
            m = re.match(r"^([A-Za-z0-9_'.]+)\s*:", line)
            if m:
                ax = m.group(1)
                if classify(ax) == "OK-STDLIB":
                    stdlib_axioms.add(ax)
                else:
                    disallowed.append(ax)
            else:
                disallowed.append(stripped)

finish_block()
checked_classical = closed_in_classical + stdlib_only_count
total_closed = want_closed + closed_in_classical
total_checked = want_closed + checked_classical
want_total = want_closed + want_classical

if stdlib_axioms:
    print("stdlib classical-reals axioms (Flocq R-based theorems only):")
    for ax in sorted(stdlib_axioms):
        print(f"  [OK-STDLIB] {ax}")

if disallowed:
    print("disallowed axioms/constants:", file=sys.stderr)
    for ax in sorted(set(disallowed)):
        print(f"  [FORBIDDEN] {ax}", file=sys.stderr)
    sys.exit(1)

if checked_classical != want_classical:
    print(
        f"error: expected {want_classical} Flocq theorem reports, got {checked_classical}",
        file=sys.stderr,
    )
    sys.exit(1)

print(
    f"check_rocq_assumptions: OK ({total_checked}/{want_total} theorems: "
    f"{total_closed} closed, {stdlib_only_count} stdlib-classical, 0 custom axioms)"
)
PY
