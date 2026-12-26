# Overview — `atome-mc`

Directory structure, crate responsibilities, data flow, and engineering
conventions of the `atome-mc` workspace (`6` member crates + root facade;
`248` workspace tests passing: `206` unit/integration + `42` doc-tests).
The full multi-milestone research plan lives in the monorepo at
`../toward-mc.md`.

## Directory Structure

```text
.
├── Cargo.toml / rust-toolchain.toml   # root facade (`atome-mc`) + workspace (6 member crates)
├── CHANGELOG.md / SECURITY.md         # release map + security disclosure policy
├── Makefile / deny.toml / .clang-format # verification targets + cargo-deny + C++20/CUDA format
├── src/lib.rs                         # facade re-exports
├── crates/
│   ├── atome-mc-kernel/               # Creusot/Kani-verified substrate (#![forbid(unsafe_code)])
│   ├── atome-mc-adapter/              # f64 -> int quantization adapter (hex locate/tracking; non-Creusot)
│   ├── atome-mc-data/                 # CE nuclear data (Schema 3.0.0-ce HDF5 + ASCII ACE + cross-validator + URR)
│   ├── atome-mc-transport/            # CPU reference transport (analog + Woodcock delta, MF=4/5/URR, eigenvalue, Wilks)
│   ├── atome-mc-cuda/                 # event-based CUDA backend (96 B/n SoA), 6 .cu kernels (9 __global__), parity harness
│   └── atome-mc-cli/                  # benchmark runner CLI (slab/eigenvalue/delta/Jezebel demos & Tier 1-3 deck registry)
├── rocq/                              # Layer 1 Dune build (AtomeMc: 7 modules, 156 Qed., 84/84 audited, 0 custom axioms)
├── opgraph/                           # Layer 3 C++20 host emulation (479/479 checks, 40+40 CTA schedules) + NVRTC_FLAGS.md
├── verif/ + why3find.proofs/          # Creusot/Why3 proof artifacts (176/198 .coma proved, 22 f64 extern; 194 .json sessions)
├── doc/                               # governance, TCB, gates, thresholds + CC-BY 4.0 LICENSE
├── scripts/                           # style, axiom, switch-lock, warning-census (56/56), and doc-drift gates
└── .github/workflows/                 # CI (Ubuntu/macOS/Windows + Rocq container + Kani + opgraph) & weekly GPU job
```

### Verification Boundary: `atome-mc-kernel` vs `atome-mc-adapter`

Following the `atome-core` (`atome-mesh <-> atome-kernel`) separation pattern,
`atome-mc-kernel` is the sole Creusot workspace default-member and stays free
of floating-point-to-integer quantization casts (`FloatToInt`). All hexagonal
lattice coordinate rounding (`HexLattice::locate`, `center`,
`distance_to_cell_boundary`, `LatticeTracker`) lives in `atome-mc-adapter`,
which depends on `atome-mc-kernel` (never the reverse) and is verified by
exhaustive unit tests and boundary suites.

## Data Flow

```text
JEFF-3.3 / JEFF-4.0 ENDF-6
   ├──▶ atome-ndgen (build-ce) ──▶ SHA-256-sealed HDF5 Schema 3.0.0-ce ──┐
   │                                                                      ▼
   └──▶ independent ASCII ACE path (AsciiAceReader) ──▶ atome-mc-data ──▶ atome-mc-kernel
            (PathCrossValidator, offline U-238/Fe-56)                      (verified search/RNG)
                                             ├──▶ atome-mc-transport (CPU reference)
                                             └──▶ atome-mc-cuda (event-based GPU)
                                                     │ fixed-seed bitwise parity
                                             atome-mc-cli ──▶ atome-results (C–E)
```

The two ingestion paths are the data-independence safeguard: `AsciiAceReader`
and `PathCrossValidator` are active offline (`u238_300k.ace` vs `bundle.h5`:
`2,155` union points, `max_rel_diff = 9.96e-10 < 1e-8`; `fe56_300k.ace`
modern `2.0.1`; `98.4%` ACE mutant kill rate) and ready to qualify the
`atome-ndgen` HDF5 bundle reader on `8` reference `JEFF-3.3` nuclides before
production use, preventing correlated nuclear-data defects between the Monte
Carlo and deterministic solver families.

## Engineering & Dependency Conventions

- **Standalone workspace:** Zero sibling cross-repo path dependencies (external
  crate dependencies resolve directly from crates.io; `atome-kernel` contract
  reuse stays commented out until `atome-core 0.1.0` publishes).
- **Active external dependencies:**
  - `creusot-std = "0.16"` (workspace + `atome-mc-kernel` contracts).
  - `hdf5-metno = "0.15"`, `sha2 = "0.10"`, and `thiserror = "2"` in
    `atome-mc-data` (non-Creusot crate; requires native system `libhdf5` via
    `pkg-config` on Linux and macOS). Verified crates (`atome-mc-kernel`,
    `atome-mc-transport`) keep manual `Display` implementations to stay
    Creusot-compatible.
- **Safety & lints:** `unsafe_code = "deny"` workspace-wide and
  `#![forbid(unsafe_code)]` plus `#![deny(clippy::indexing_slicing)]` in
  `atome-mc-kernel`. `hdf5-metno` exposes a safe Rust API, so `atome-mc-data`
  contains zero `unsafe` blocks. Future CUDA driver FFI (`cudarc`, `MC-5`)
  will be isolated behind scoped crate-level allows with `SAFETY:` banners.
- **Style & docs:** SPDX MIT header on line 1 everywhere; `<= 90` columns
  (Rust), `<= 80` (Rocq), `<= 79` (CUDA); full pedantic Clippy + rustdoc
  `-D warnings` enforced in `make check-all` and CI.
