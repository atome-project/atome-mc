# atome-mc-cuda

Native event-based CUDA backend and host CPU-emulated reference for `atome-mc`.

## Architecture

History-based GPU kernels diverge across warps once neutrons scatter into
different materials, energies, and event types. `atome-mc-cuda` implements an
**event-based Structure-of-Arrays (`SoA`) state machine** paired with six
header-free C++20 `.cu` kernels and a zero-`unsafe` Rust host runtime:

```text
ParticleBank (SoA, 96 B/neutron persistent <= 128 B/neutron device budget)
        │
        ▼
EventQueues (double-buffered, optional energy / lane-index sorting):
  xs_lookup ──▶ advance_track ──▶ surface_cross │ collision
                                                └─▶ fission_bank
        │
        ▼
compact_queue (256-lane Blelloch scan + ascending block scan + stable scatter)
        │
        ▼
reduce_tallies (canonical two-pass 256-lane reduction, zero atomicAdd)
```

### GPU Performance & Determinism Engineering

- **Coalesced `SoA` layout:** 13 private aligned lanes (`8 × f64 + 2 × u32 +
  3 × u64 = 96 B/neutron`, `<= 128 B/neutron` device budget, 256-byte lane
  alignment) with zero-allocation `clear()`, in-place `compact()`, and
  stack-chunked (`256`-lane L1-resident) `compact_into()`.
- **Zero per-round host allocations:** `EventEngine` swaps front queues into
  reusable `EventScratch` buffers, compacts `EventScratch` in place, packs
  `ByEnergy` total-order keys into a reusable `(u64, u32)` workspace with
  sorted-run early exit, skips snapshot bank cloning unless explicitly
  requested, and evaluates `canonical_reduce_f64` with zero heap allocations.
- **Header-free C++20 `.cu` kernels:** all six `.cu` files compile standalone
  without `#include`s under NVRTC (`--std=c++20 --fmad=false --ftz=false
  --prec-div=true --prec-sqrt=true`) and host C++20 (`-std=c++20 -O2
  -ffp-contract=off -Wall -Wextra -Werror`).
- **GPU kernel tuning (ready for live NVIDIA GPU runs):**
  - `reduce_tallies.cu`: Pass 1 stages 256 lanes via coalesced parallel
    `__ldg` loads into `__shared__ double s_vals[256]` (`2,048 B` SMEM) with
    4-way unrolled ascending summation and post-loop IEEE-754 finiteness
    validation; Pass 2 stages `<= 256`-block chunks via coalesced parallel
    loads into `__shared__` (`3,072 B` SMEM) across grid-stride tallies.
  - `compact_queue.cu`: `#ifdef __CUDACC__` single-barrier warp-level
    `__ballot_sync` + `__popc` scan (`32 B` SMEM, zero bank conflicts) paired
    with a bit-identical bank-conflict-free `264`-element padded
    (`idx + (idx >> 5)`) Blelloch scan on host C++20.
  - `xs_lookup.cu`: hoisted uniform grid bounds, branchless binary search,
    single-pass 3-channel (`total`/`absorption`/`fission`) interpolation, and
    collapsed chained IEEE-754 validity checks.
  - `advance_track.cu`, `surface_cross.cu`, `collision.cu`:
    `__launch_bounds__(256, 2)`, `__restrict__` + `ro_load`, hoisted
    `SplitMix64` stream origin, compile-time `k_two_pi`/`k_sqrt_3` constants,
    short-circuited X→Y→Z cell bounds, minimal live register lifetimes, zero
    `atomicAdd` on parity paths, and balanced Faial `/*@ ... @*/` DRF blocks.
- **Launch safety:** every kernel launch validates through `CheckedLaunch` and
  `Registry` (rejecting zero `n`, zero grid/block dims, overflow, and excessive
  shared memory); unit tests verify all embedded `.cu` signatures and balanced
  Faial `/*@ ... @*/` DRF blocks.
- **Bitwise parity gate:** `BitwiseParityHarness` and `compare_banks_bitwise`
  assert zero-tolerance `f64::to_bits()` equality across tallies and particle
  banks against `CpuTransport` and `CanonicalCpuReference`.

## Measured Host Benchmarks & Memory Footprint

Measured on Apple Silicon (`cargo bench -p atome-mc-cuda --bench mc_cuda_bench`,
`--release`, `/usr/bin/time -l`, zero new external dependencies). All BEFORE
and AFTER outputs match bit-for-bit (`0` ULP diff across all digests and tally
means):

| Benchmark | BEFORE | AFTER | Gain |
| :--- | ---: | ---: | ---: |
| `ParticleBank` persistent layout | `96 B/neutron` | `96 B/neutron` | `<= 128 B/n` budget |
| `ParticleBank` `compact_into` (`65,536` lanes) | `0.741 ms` (`88.5 M/s`) | `0.223 ms` (`294.4 M/s`) | **3.32× faster** |
| `ParticleBank` `compact_into` (`262,144` lanes) | `3.130 ms` (`83.8 M/s`) | `1.519 ms` (`172.6 M/s`) | **2.06× faster** |
| `ParticleBank` peak RSS (`--only bank`, `262,144`) | `37.13 MiB` | `36.08 MiB` | **-1.05 MiB** (0 plan alloc) |
| `EventEngine` `100k` hist (`Stable`, `4 × 25k`) | `37.87 ms` (`2.64 M/s`) | `23.66 ms` (`4.23 M/s`) | **1.60× faster** |
| `EventEngine` `100k` hist (`ByEnergy`, `4 × 25k`) | `39.19 ms` (`2.55 M/s`) | `23.86 ms` (`4.19 M/s`) | **1.64× faster** |
| `EventEngine` `100k` hist (`ByLaneIndex`, `4 × 25k`) | `38.98 ms` (`2.57 M/s`) | `23.70 ms` (`4.22 M/s`) | **1.64× faster** |
| `EventEngine` peak RSS (`Stable` / `ByEnergy` / `ByLaneIndex`) | `17.70` / `17.83` / `17.84 MiB` | `10.19` / `10.58` / `10.19 MiB` | **-40.7% to -42.9% RSS** |
| `canonical_reduce_f64` (`262,144` lanes) | `0.192 ms` (`10.93 GB/s`) | `0.122 ms` (`17.14 GB/s`) | **1.57× faster** (0 alloc) |
| `reduce_tallies` (`262,144 × 8` tallies) | `1.544 ms` (`10.87 GB/s`) | `0.966 ms` (`17.38 GB/s`) | **1.60× faster** |

## Modules

| Path | Responsibility |
| :--- | :--- |
| `src/bank.rs` | `ParticleBank` (`BankOps`), `96 B/neutron <= 128 B/neutron` layout, atomic `push`, zero-alloc in-place `compact` & stack-chunked `compact_into`, `SplitMix64` draws |
| `src/queues.rs` | `EventQueues`, `EventEngine` (6 zero-alloc event stages), `CanonicalCpuReference`, scratch-backed `ByEnergy` / `ByLaneIndex` sorting, zero-alloc canonical two-pass 256-lane reduction |
| `src/launch.rs` | `CheckedLaunch`, `KernelSig`, `Registry`, `KERNEL_CATALOG`, `nvrtc_flags()`, `.cu` signature & Faial DRF audit |
| `src/parity.rs` | `BitwiseParityHarness`, `compare_banks_bitwise`, mutation & multi-block CTA-schedule parity tests |
| `benches/mc_cuda_bench.rs` | Reproducible host throughput & memory benchmark harness (`--only bank|engine-*|reduce` for `/usr/bin/time -l`) |
| `kernels/*.cu` | 6 header-free C++20 kernels (`xs_lookup`, `advance_track`, `surface_cross`, `collision`, `compact_queue`, `reduce_tallies`) |

## Verification Commands

```bash
# Rust checks, clippy, rustdoc, unit (22) + doc (5) tests (no GPU required)
cargo check -p atome-mc --features cuda
cargo clippy -p atome-mc-cuda --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-mc-cuda --no-deps
cargo test -p atome-mc-cuda

# Reproducible Rust host benchmarks & peak RSS
cargo bench -p atome-mc-cuda --bench mc_cuda_bench

# Style & formatting
cargo fmt --all -- --check
./scripts/check_rust_style.sh
./scripts/check_cuda_style.sh
clang-format --dry-run -Werror crates/atome-mc-cuda/kernels/*.cu \
  opgraph/cpp/cuda_host_shim.h opgraph/cpp/mc_cuda_emulation_test.cpp

# Host C++20 emulation (479 checks, 40+40 CTA schedules) & kernel benchmarks
ATOME_REQUIRE_CXX=1 make opgraph
./opgraph/build/mc_cuda_emulation_test --bench
```
