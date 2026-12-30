#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs Faial static data-race-freedom (DRF) verification across every CUDA
# kernel source under crates/*/kernels/*.cu.
#
# When `faial-drf` is installed in PATH (e.g. inside the
# ghcr.io/atome-project/faial-drf:2026.12 CI container), executes
# `faial-drf "$f"` on every kernel and fails closed on any error.
# When `faial-drf` is not installed:
#   - exits 1 if ATOME_REQUIRE_FAIAL=1
#   - otherwise verifies header-free NVRTC cleanliness (no `#include`),
#     zero `atomicAdd` calls, and balanced `/*@` / `@*/` Faial DRF
#     annotations on every `.cu` file, and emits a clear local skip notice.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cu_files=()
while IFS= read -r f; do
  cu_files+=("${f}")
done < <(find "${ROOT_DIR}/crates" -type f -path '*/kernels/*.cu' | sort)

if [[ "${#cu_files[@]}" -eq 0 ]]; then
  echo "error: no .cu files found under '${ROOT_DIR}/crates/*/kernels'" >&2
  exit 1
fi

if command -v faial-drf >/dev/null 2>&1; then
  failed=0
  run_split_compact_queue() {
    local f="$1"
    local rel="$2"
    echo "==> faial-drf --list-kernels ${rel}"
    local listed=()
    local k
    while IFS= read -r k; do
      if [[ -n "${k}" ]]; then
        listed+=("${k}")
      fi
    done < <(faial-drf --list-kernels "${f}")
    if [[ "${#listed[@]}" -eq 0 ]]; then
      echo "FAIL: faial-drf --list-kernels returned empty for ${rel}" >&2
      failed=1
      return
    fi

    local req found
    for req in compact_queue_block_scan compact_queue_scan_blocks compact_queue; do
      found=0
      for k in "${listed[@]}"; do
        if [[ "${k}" == "${req}" ]]; then
          found=1
          break
        fi
      done
      if [[ "${found}" -ne 1 ]]; then
        echo "FAIL: expected kernel '${req}' missing from ${rel}" >&2
        failed=1
      fi
    done

    for k in "${listed[@]}"; do
      if [[ "${k}" == "compact_queue" ]]; then
        echo "==> faial-drf --find-true-dr --kernel ${k} ${rel}"
        if ! faial-drf --find-true-dr --kernel "${k}" "${f}"; then
          echo "FAIL: faial-drf --find-true-dr rejected ${rel}:${k}" >&2
          failed=1
        fi
      else
        echo "==> faial-drf --kernel ${k} ${rel}"
        if ! faial-drf --kernel "${k}" "${f}"; then
          echo "FAIL: faial-drf rejected ${rel}:${k}" >&2
          failed=1
        fi
      fi
    done
  }

  for f in "${cu_files[@]}"; do
    rel="${f#"${ROOT_DIR}/"}"
    if [[ "${rel}" == "crates/atome-mc-cuda/kernels/compact_queue.cu" ]]; then
      run_split_compact_queue "${f}" "${rel}"
    else
      echo "==> faial-drf ${rel}"
      if ! faial-drf "${f}"; then
        echo "FAIL: faial-drf rejected ${rel}" >&2
        failed=1
      fi
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    exit 1
  fi
  echo "PASS: faial-drf verified ${#cu_files[@]} CUDA kernel file(s)."
  exit 0
fi

if [[ "${ATOME_REQUIRE_FAIAL:-0}" == "1" ]]; then
  echo "error: faial-drf not found in PATH and ATOME_REQUIRE_FAIAL=1" >&2
  exit 1
fi

errors=0
for f in "${cu_files[@]}"; do
  rel="${f#"${ROOT_DIR}/"}"
  if grep -nE '^[[:space:]]*#[[:space:]]*include\b' "${f}" >/dev/null; then
    echo "FAIL: ${rel} contains #include (must remain header-free for NVRTC)" >&2
    errors=1
  fi
  if grep -nE '\batomicAdd\s*\(' "${f}" >/dev/null; then
    echo "FAIL: ${rel} calls atomicAdd (forbidden by deterministic GPU contract)" >&2
    errors=1
  fi
  open_cnt="$(grep -c '/\*@' "${f}" || true)"
  close_cnt="$(grep -c '@\*/' "${f}" || true)"
  if [[ "${open_cnt}" -eq 0 ]]; then
    echo "FAIL: ${rel} missing Faial DRF annotations (/*@ ... @*/)" >&2
    errors=1
  elif [[ "${open_cnt}" -ne "${close_cnt}" ]]; then
    echo "FAIL: ${rel} unbalanced Faial DRF annotations (open=${open_cnt}, close=${close_cnt})" >&2
    errors=1
  else
    echo "OK   ${rel} (header-free, zero atomicAdd, ${open_cnt} Faial annotation block(s))"
  fi
done

if [[ "${errors}" -ne 0 ]]; then
  exit 1
fi

echo "NOTE: faial-drf not installed locally; skipped live DRF solver."
echo "      Verified header-free NVRTC cleanliness, zero atomicAdd, and /*@...@*/ annotations across ${#cu_files[@]} .cu file(s)."
echo "      Run with ghcr.io/atome-project/faial-drf:2026.12 (ATOME_REQUIRE_FAIAL=1) for full DRF proof."
