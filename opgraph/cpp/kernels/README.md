# opgraph/cpp/kernels/ — Symbolic Compilation Units (Planned Layer 3)

Live host C++20 emulation already compiles all six production `.cu` files
directly from `../../../crates/atome-mc-cuda/kernels/` via
`../mc_cuda_emulation_test.cpp` and `../cuda_host_shim.h`.

When Layer 3 symbolic `ExprDag` equivalence lands, each `.cu` kernel reuses
its existing `ATOME_MC_CUDA_TYPES_DEFINED` and `ATOME_MC_CUDA_MATH_DEFINED`
guards so `atome_mc::f64` resolves to `opgraph::Real64` without duplicating
or modifying kernel source lines.

## Rules

- Production kernel logic stays in `crates/atome-mc-cuda/kernels/*.cu`
  (header-free C++20, included directly without textual copies).
- No fast-math flags; `-ffp-contract=off -Wall -Wextra -Werror` always.
- The kernel↔mirror map lives in `../../README.md`.
