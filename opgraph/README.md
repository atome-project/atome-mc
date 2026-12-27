# opgraph/ — Layer 3 C++20 Emulation, Symbolic `ExprDag`, Mutation-Kill & Faial DRF

Verification directory for both physics-agnostic core CUDA C++20 substrate
kernels in `../crates/atome-mc-cuda/kernels/` (`compact_queue.cu` and
`reduce_tallies.cu`).

*(Nuclear-specific `.cu` kernels `xs_lookup.cu`, `advance_track.cu`,
`surface_cross.cu`, and `collision.cu` live with their `opgraph` harness in
`atome-nuclear/crates/atome-continuous-mc/opgraph/`; astrophysics GRRT
kernels live in `atome-astro/opgraph/`.)*

## Implemented Today (`ATOME_REQUIRE_CXX=1 make opgraph` & `make faial-drf`)

1. **Standalone header-free C++20 syntax audit (`2/2` core `.cu` files):**
   Every `.cu` file under `crates/atome-mc-cuda/kernels/*.cu` compiles
   standalone with zero `#include`s under `-x c++ -std=c++20 -O2
   -ffp-contract=off -Wall -Wextra -Werror -fsyntax-only`.
2. **Host C++20 Emulation & CTA-Schedule Suite (`cpp/mc_cuda_emulation_test.cpp`):**
   Compiles both core `.cu` kernels (`5` `__global__` entry points) against
   `cpp/cuda_host_shim.h` (persistent 256-thread `std::barrier<>` `CtaPool`)
   and executes **`407` checks** with **`0` failures**, including **`40+40`
   permuted CTA schedules** and bit-exact golden parity
   (`GOLDEN_REDUCE_1000_T0 = 0x403507a786c22683`).
3. **Symbolic Non-Reassociating `ExprDag` Equivalence + `100%` Mutation-Kill
   (`cpp/expr_dag.h`, `cpp/opgraph_harness.cpp`, `src/lib.rs`, `tests/opgraph_equiv.rs`):**
   - `19`-opcode non-reassociating hash-consed `opgraph::Real64` injected into
     both unmodified core `.cu` kernels via `ATOME_MC_CUDA_TYPES_DEFINED` /
     `ATOME_MC_CUDA_MATH_DEFINED`.
   - `3/3` Rust integration tests verify exact canonical DAG, metadata, and
     permuted-CTA equivalence across `compact_queue` and `reduce_tallies`,
     plus **`8/8` (`100%`) mutation-kill** (`4` foundational ExprDag + `2`
     live-kernel mutations per `.cu` file, each paired with a positive
     control).
4. **Faial Static Data-Race-Freedom (`make faial-drf`, `scripts/check_faial_drf.sh`):**
   Verifies header-free cleanliness, zero `atomicAdd`, and balanced `/*@ ...
   @*/` Faial DRF blocks locally across both core `.cu` kernels and runs live
   `faial-drf` in CI (`ghcr.io/atome-project/cuda-verify:latest`,
   `ATOME_REQUIRE_FAIAL=1`).

## Commands

```bash
ATOME_REQUIRE_CXX=1 make opgraph                  # syntax + 407 emulation + 3/3 ExprDag & 8/8 mutation-kill
make faial-drf                                    # Faial DRF / annotation audit across both core .cu files
cargo test --manifest-path opgraph/Cargo.toml     # standalone Rust ExprDag + 100% mutation-kill suite
```

## NVRTC Strict Flags

- Strict compilation flags (`--std=c++20 --fmad=false --ftz=false
  --prec-div=true --prec-sqrt=true`) are pinned in [`NVRTC_FLAGS.md`](NVRTC_FLAGS.md),
  returned by `atome_mc_cuda::launch::nvrtc_flags()`, and unconditionally
  injected into every `atome_mc_cuda::driver::PtxDiskCache` NVRTC request.
