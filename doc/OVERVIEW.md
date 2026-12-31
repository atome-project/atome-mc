# Overview — `atome-mc`

Directory structure, crate responsibilities, data flow, and engineering
conventions of the `atome-mc` workspace (`3` member crates + root facade;
physics-agnostic verified Monte Carlo substrate, zero nuclear/HDF5 deps).
For milestone status, see [`ROADMAP.md`](ROADMAP.md); for open tasks, see [`TODO.md`](TODO.md).

## Directory Structure

```text
.
├── Cargo.toml / rust-toolchain.toml   # root facade (`atome-mc`) + workspace (3 member crates)
├── CHANGELOG.md / SECURITY.md         # release map + security disclosure policy
├── Makefile / deny.toml / .clang-format # verification targets + cargo-deny + C++20/CUDA format
├── src/lib.rs                         # facade re-exports
├── crates/
│   ├── atome-mc-kernel/               # Creusot/Kani-verified substrate (#![forbid(unsafe_code)])
│   ├── atome-mc-adapter/              # f64 -> int quantization adapter (hex locate/tracking; non-Creusot)
│   └── atome-mc-cuda/                 # event-based CUDA substrate (96 B/particle SoA), cudarc FFI (--features cuda), 2 core .cu kernels
├── rocq/                              # Layer 1 Dune build (AtomeMc: 7 modules, 156 Qed., 84/84 audited, 0 custom axioms)
├── opgraph/                           # Layer 3 C++20 emulation (407 checks) + 3/3 ExprDag & 8/8 (100%) mutation-kill
├── verif/ + why3find.proofs/          # Creusot/Why3 proof artifacts (185/185 proved [185/189 .coma]; 99 non-derive; 185 .json sessions)
├── doc/                               # governance, TCB, gates, thresholds + CC-BY 4.0 LICENSE
├── scripts/                           # style, axiom, switch-lock, Faial DRF, warning-census (0/0), and doc-drift gates
└── .github/workflows/                 # CI (Ubuntu/macOS/Windows + Rocq + Kani 19/19 + Creusot + opgraph + Faial DRF) & weekly GPU job
```

### Verification Boundary: `atome-mc-kernel` vs `atome-mc-adapter`

Following the `atome-core` (`atome-mesh <-> atome-kernel`) separation pattern,
`atome-mc-kernel` is the sole Creusot workspace default-member and stays free
of floating-point-to-integer quantization casts (`FloatToInt`). All hexagonal
lattice coordinate rounding (`HexLattice::locate`, `center`,
`distance_to_cell_boundary`, `LatticeTracker`) lives in `atome-mc-adapter`,
which depends on `atome-mc-kernel` (never the reverse) and is verified by
exhaustive unit tests and boundary suites.

## Downstream Consumers

Domain-specific solvers live in sibling repositories and consume `atome-mc`
without adding nuclear or HDF5 dependencies to this substrate:

- **Nuclear & fusion CE MC:** `atome-nuclear/crates/atome-continuous-mc`
  (Schema `3.0.0-ce` HDF5, ASCII ACE cross-validation, Tier 1/2/3 decks, and
  `4` nuclear `.cu` kernels).
- **Astrophysics & cosmology:** `atome-astro/crates/atome-astro-rt`
  (Schwarzschild null-geodesic GRRT, gravitational lensing, and
  `grrt_woodcock.cu`).

## Engineering & Dependency Conventions

- **Standalone workspace:** Zero sibling cross-repo path dependencies and zero
  native C/HDF5 dependencies in default builds.
- **Active external dependencies:**
  - `creusot-std = "0.16"` (workspace + `atome-mc-kernel` contracts).
  - `sha2 = "0.10"` (PTX cache provenance key in `atome-mc-cuda`).
  - Optional `cudarc = "0.19.10"` (`--features cuda`, `dynamic-loading`).
- **Safety & lints:** `unsafe_code = "deny"` workspace-wide and
  `#![forbid(unsafe_code)]` plus `#![deny(clippy::indexing_slicing)]` in
  `atome-mc-kernel` (and `#![forbid(unsafe_code)]` on `opgraph`).
  Optional CUDA driver FFI (`cudarc = "0.19.10"`, `--features cuda` in
  `atome-mc-cuda::driver`) isolates its dynamic `libcuda`/`libnvrtc` presence
  and version probes behind scoped `#[cfg_attr(feature = "cuda",
  allow(unsafe_code, ...))]` with 90-col symmetric `UNSAFE` + `// SAFETY:`
  banners.
- **Style & docs:** SPDX MIT header on line 1 everywhere; `<= 90` columns
  (Rust), `<= 80` (Rocq), `<= 79` (CUDA); full pedantic Clippy + rustdoc
  `-D warnings` enforced in `make check-all` and CI.
