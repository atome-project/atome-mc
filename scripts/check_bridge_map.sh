#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Verifies doc/BRIDGE-MAP.md:
#   - every backticked artifact path (*.v / *.rs / *.cu) exists on disk
#   - every theorem id (row starting "| MC-...") is unique
#   - reports the row count (locked in CI once proofs land)
# Full identifier-level bijection checking lands with the proofs
# (MC-2/MC-3/MC-5), mirroring proof-layering's BRIDGE-MAP discipline.
set -euo pipefail
cd "$(dirname "$0")/.."
MAP="doc/BRIDGE-MAP.md"

if [[ ! -f "$MAP" ]]; then
  echo "check_bridge_map: $MAP missing" >&2
  exit 1
fi

issues=0

paths="$(grep -oE '`[a-zA-Z0-9_./-]+\.(v|rs|cu)`' "$MAP" | tr -d '`' | sort -u)"
for p in $paths; do
  if [[ ! -f "$p" ]]; then
    echo "BRIDGE-MAP: missing artifact $p" >&2
    issues=$((issues + 1))
  fi
done

ids="$(grep -oE '^\| MC-[A-Z]+-[0-9]+' "$MAP" | tr -d '| ' | sort)"
dupes="$(printf '%s\n' "$ids" | uniq -d)"
if [[ -n "$dupes" ]]; then
  echo "BRIDGE-MAP: duplicate ids:" >&2
  printf '%s\n' "$dupes" >&2
  issues=$((issues + 1))
fi

rows="$(printf '%s\n' "$ids" | grep -c . || true)"
echo "check_bridge_map: $rows rows checked"
if [[ "$issues" -gt 0 ]]; then
  echo "check_bridge_map: $issues issue(s)" >&2
  exit 1
fi
echo "check_bridge_map: OK"
