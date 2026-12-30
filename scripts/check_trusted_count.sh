#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Locks the #[trusted] count in crates/ (Creusot trusted leaf impls).
# EXPECTED rises only with a reviewed leaf implementation —
# proof-layering locks its count of 10 the same way. Scaffold: 0.
set -euo pipefail
cd "$(dirname "$0")/.."
EXPECTED=0

count="$( { grep -rn --include='*.rs' '#\[trusted\]' crates/ 2>/dev/null || true; } | wc -l | tr -d '[:space:]')"

if [[ "$count" != "$EXPECTED" ]]; then
  echo "check_trusted_count: drift — expected $EXPECTED, found $count" >&2
  exit 1
fi
echo "check_trusted_count: OK ($count/$EXPECTED)"
