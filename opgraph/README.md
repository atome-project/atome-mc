# opgraph/ — Host C++20 Emulation & Layer 3 Verification

Verification directory for the six header-free CUDA C++20 kernels in
`../crates/atome-mc-cuda/kernels/`.

## Implemented Today: Host C++20 Emulation & CTA-Schedule Suite

`cpp/mc_cuda_emulation_test.cpp` compiles **all 6/6 live** production
`.cu` kernels directly (`#include`d unchanged with `cpp/cuda_host_shim.h`
providing a persistent 256-thread `std::barrier<>` `CtaPool`) using strict
non-contracted IEEE-754 FP64 compilation flags:

```bash
mkdir -p opgraph/build
clang++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread \
  opgraph/cpp/mc_cuda_emulation_test.cpp \
  -o opgraph/build/mc_cuda_emulation_test
./opgraph/build/mc_cuda_emulation_test          # fast verification (479 checks)
./opgraph/build/mc_cuda_emulation_test --bench  # 6-kernel 65,536-lane timing
```

Each kernel also compiles standalone without any `#include`s (NVRTC-compatible):

```bash
for f in crates/atome-mc-cuda/kernels/*.cu; do
  clang++ -x c++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    -fsyntax-only "$f"
done
```

### Verified Kernel Coverage (`479` checks, `0` failures)

| Kernel (`.cu`) | Entry points verified | Checks covered |
| :--- | :--- | :--- |
| `xs_lookup.cu` | `xs_lookup` | Hoisted grid bounds, branchless binary search, lower/upper edges, single-pass 3-channel linear interpolation, out-of-range/NaN/bad-material fail-closed (no partial scratch write) |
| `advance_track.cu` | `advance_track` | `SplitMix64` known-answer vector (`0xE220A8397B1DCDAF`), hoisted stream origin, surface collision/boundary/void-leak, Woodcock real/virtual/boundary, majorant-violation fail-closed |
| `surface_cross.cu` | `surface_cross` | Adjacent-cell crossing (`SURFACE_EPS = 1e-9`), short-circuited X→Y→Z cell bounds, outer leakage, signed surface-current scratch (`+w`/`-w`), crossing-budget and bad-hit fail-closed |
| `collision.cu` | `collision` | Pure absorber, pure scatterer (unit exit direction, compile-time `k_two_pi`, exact `outcome`/`mu`/`phi` draw order), fissile multiplicity (`nu = 2.5`), unsupported-fission fail-closed, invalid-XS and budget fail-closed |
| `compact_queue.cu` | `compact_queue_block_scan`, `compact_queue_scan_blocks`, `compact_queue` | Bank-conflict-free `264`-element padded (`idx + (idx >> 5)`) Blelloch scan (`#ifdef __CUDACC__` single-barrier `__ballot_sync` + `__popc` GPU fast path) + ascending block scan + stable scatter across **40 permuted CTA schedules** (`24` S₄ on `n = 1000` + `16` `grid = 6` on `n = 1500`), invalid-flag fail-closed |
| `reduce_tallies.cu` | `reduce_tallies_pass1`, `reduce_tallies` | Canonical two-pass 256-lane reduction (`L1_MC_Reduction.v` `MC-RED-1`): coalesced Pass 1 (`s_vals[256]`, `2,048 B` SMEM) + coalesced `<= 256`-chunk grid-stride Pass 2 (`3,072 B` SMEM) across **40 permuted CTA schedules** (`24` S₄ + `16` `grid = 6`, `3` tallies) plus multi-chunk (`66,000` lanes, `> 256` blocks) parity, bit-exact `GOLDEN_REDUCE_1000_T0 = 0x403507a786c22683` cross-checked in Rust, non-associativity sanity check, NaN/empty fail-closed |

### C++20 `.cu` Kernel Benchmark (`--bench`, `n = 65,536` lanes, `-O2 -ffp-contract=off`)

All six kernels preserve exact bit-for-bit output digests across BEFORE and
AFTER runs (`CtaPool`-emulated kernels are barrier-bound on oversubscribed host
threads while gaining bank-conflict-free / single-barrier / coalesced SMEM
staging for live NVIDIA GPUs):

| Kernel (`.cu`) | BEFORE | AFTER | Bitwise Digest |
| :--- | ---: | ---: | :--- |
| `xs_lookup.cu` (4096-pt grid, 4 mats) | `2.033 ms` (`32.24 M/s`) | `1.562 ms` (`41.96 M/s`, **1.30×**) | `0x1c024c5470f0bf00` (exact) |
| `advance_track.cu` (surface + Woodcock) | `1.610 ms` (`40.71 M/s`) | `1.500 ms` (`43.69 M/s`, **1.07×**) | `0x60e3623cf409b1f5` (exact) |
| `surface_cross.cu` (8 slab cells) | `0.681 ms` (`96.28 M/s`) | `0.368 ms` (`177.93 M/s`, **1.85×**) | `0xe94639030c3c0000` (exact) |
| `collision.cu` (scatter/fission/capture) | `2.382 ms` (`27.51 M/s`) | `2.129 ms` (`30.78 M/s`, **1.12×**) | `0x5551658d4bbb61e6` (exact) |
| `compact_queue.cu` (3-phase 256-thr CTA) | `2296.5 ms` (host barrier) | `2334.0 ms` (padded Blelloch; GPU 1-barrier `__ballot_sync`) | `0xb593345100ac68b0` (exact) |
| `reduce_tallies.cu` (2-pass 256-thr CTA) | `346.0 ms` (host barrier) | `321.2 ms` (coalesced Pass 1 + Pass 2 SMEM) | `0x40a5fa8eb1c432c7` (exact) |

## Planned Next: Symbolic `ExprDag` Mirrors (Layer 3)

The next stage extends `opgraph/` with `opgraph::Real64` symbolic DAG
comparison (replacing `atome_mc::f64` via the existing
`ATOME_MC_CUDA_TYPES_DEFINED` / `ATOME_MC_CUDA_MATH_DEFINED` guards in
every `.cu` kernel) and pure-Rust mirrors under `mirrors/`:

| Kernel (`.cu`) | Planned Rust mirror | Branch fixture |
| :--- | :--- | :--- |
| `xs_lookup.cu` | `mirrors/xs_lookup.rs` | search-loop comparisons |
| `advance_track.cu` | `mirrors/advance_track.rs` | zone dispatch (surface/Woodcock) |
| `surface_cross.cu` | `mirrors/surface_cross.rs` | full-branch: crossing/leak/budget |
| `collision.cu` | `mirrors/collision.rs` | full-branch: scatter/absorb/fission |
| `compact_queue.cu` | `mirrors/compact_queue.rs` | scan phases |
| `reduce_tallies.cu` | `mirrors/reduce_tallies.rs` | pass-1/pass-2 ordering |

## NVRTC Strict Flags & Faial DRF

- Strict compilation flags (`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`)
  are pinned in [`NVRTC_FLAGS.md`](NVRTC_FLAGS.md) and returned by
  `atome_mc_cuda::launch::nvrtc_flags()`.
- Every `__global__` entry point carries a balanced Faial `/*@ ... @*/`
  data-race-freedom annotation block checked by
  `crates/atome-mc-cuda/src/launch.rs` unit tests.

## Limitations (carried into `doc/TCB-BOUNDARIES.md`)

- Host C++20 emulation validates kernel semantics, memory-disjointness under
  permuted CTA schedules, and IEEE-754 bit patterns on host hardware; live
  NVRTC, PTXAS, CUDA driver, and GPU hardware remain in the TCB and require
  GPU-host `compute-sanitizer` and live-device parity runs.
