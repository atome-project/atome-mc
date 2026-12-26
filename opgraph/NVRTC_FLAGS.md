# NVRTC Floating-Point Flag Hardening Protocol (`atome-mc`)

Documents the NVRTC compilation flags assumed by Layer 1 (`L1_MC_Reduction.v`,
`L1_MC_XsSearch.v`), enforced by `atome_mc_cuda::launch::nvrtc_flags()`, and
matched on the host by `opgraph/cpp/mc_cuda_emulation_test.cpp`
(`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror`).

---

## 1. Kernel Flag Matrix (All 6 Live `.cu` Modules)

| `.cu` Module | `__global__` Entry Point(s) | Hardened NVRTC Flags |
| :--- | :--- | :--- |
| `xs_lookup.cu` | `xs_lookup` | `--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `advance_track.cu` | `advance_track` | `--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `surface_cross.cu` | `surface_cross` | `--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `collision.cu` | `collision` | `--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `compact_queue.cu` | `compact_queue_block_scan`, `compact_queue_scan_blocks`, `compact_queue` | `--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `reduce_tallies.cu` | `reduce_tallies_pass1`, `reduce_tallies` | `--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |

---

## 2. Why Strict Flags Matter for Layer 1 & Bitwise Parity

- `--fmad=true` permits NVRTC/PTXAS to contract `a * b + c` arbitrarily into
  FMA, breaking fixed-seed bitwise equality against unfused host mirrors
  (`-ffp-contract=off`) and the CPU reference (`atome-mc-transport`).
- `--ftz=true` flushes subnormal values to zero, violating the exact subnormal
  addition hypothesis of `two_pass_error_bound` (`L1_MC_Reduction.v`).
- `--prec-div=false` / `--prec-sqrt=false` trade correctly-rounded IEEE-754
  operations for approximate reciprocals — unacceptable for ray/surface
  intersection distances, direction normalization, and Woodcock rejection ratios.

---

## 3. Verification Commands

### Host C++20 Verification (Runs Without a GPU)

```bash
# 1. Verify header-free standalone compilation of all 6 .cu files:
for f in crates/atome-mc-cuda/kernels/*.cu; do
  clang++ -x c++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    -fsyntax-only "$f"
done

# 2. Build and run the 6-kernel C++20 host emulation & 40+40 CTA-schedule suite:
mkdir -p opgraph/build
clang++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror \
  opgraph/cpp/mc_cuda_emulation_test.cpp \
  -o opgraph/build/mc_cuda_emulation_test
./opgraph/build/mc_cuda_emulation_test

# 3. Verify formatting & 79-column CUDA style:
./scripts/check_cuda_style.sh
clang-format --dry-run -Werror \
  crates/atome-mc-cuda/kernels/*.cu \
  opgraph/cpp/cuda_host_shim.h \
  opgraph/cpp/mc_cuda_emulation_test.cpp
```

### Live GPU Hardening Protocol (GPU Hosts)

1. Pin the exact flag list from `atome_mc_cuda::launch::nvrtc_flags()` inside
   NVRTC cache keys so strict and relaxed PTX artifacts never collide.
2. Run host C++20 emulation (`opgraph/cpp/mc_cuda_emulation_test.cpp`) and
   planned Layer 3 symbolic `ExprDag` equivalence.
3. Run the blocking fixed-seed CPU↔GPU bitwise parity harness
   (`crates/atome-mc-cuda/src/parity.rs`).
4. Run live GPU dynamic sanitizer checks
   (`compute-sanitizer --tool memcheck/racecheck/initcheck`).
5. Record before/after timing deltas and `ncu` roofline metrics before locking
   throughput targets.
