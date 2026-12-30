#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Style checker for atome-mc CUDA sources (.cu): SPDX header on line 1,
# <= 79 columns. Runs on the kernel spec files today; enforces the same
# rules on implementations from MC-5.
set -euo pipefail
cd "$(dirname "$0")/.."

issues=0
while IFS= read -r f; do
  first="$(head -n 1 "$f")"
  if [[ "$first" != "// SPDX-License-Identifier: MIT" ]]; then
    printf '%s:1: missing or wrong SPDX header\n' "$f" >&2
    issues=$((issues + 1))
  fi
  over="$(awk 'length($0) > 79 { print FNR; exit }' "$f")"
  if [[ -n "$over" ]]; then
    printf '%s:%s: line exceeds 79 columns\n' "$f" "$over" >&2
    issues=$((issues + 1))
  fi
done < <(find . -path ./target -prune -o -path ./.git -prune -o -type f -name '*.cu' -print)

if [[ "$issues" -gt 0 ]]; then
  printf 'check_cuda_style: %d issue(s)\n' "$issues" >&2
  exit 1
fi
echo "check_cuda_style: OK"
