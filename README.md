# atome-mc

**Physics-agnostic verified Monte Carlo substrate** for the
[Atome Project](https://github.com/atome-project): **100% pure Rust**
(zero nuclear or `libhdf5` dependencies) with Layer 1 Rocq/Flocq proofs,
Layer 2 Creusot & Kani proofs, and Layer 3 deterministic CUDA primitives.

Domain-specific Monte Carlo solvers build directly on `atome-mc` in their
dedicated domain repositories:
- **Nuclear & fusion CE Monte Carlo:**
  [`atome-nuclear`](https://github.com/atome-project/atome-nuclear)
  (`crates/atome-continuous-mc`: ACE/HDF5 nuclear data, MF=4/5/6/URR &
  fusion TBR/KERMA transport, ICSBEP & Superphénix 9-state decks, nuclear
  CUDA kernels)
- **Astrophysics & cosmology radiative transfer:**
  [`atome-astro`](https://github.com/atome-project/atome-astro)
  (`crates/atome-astro-rt`: Schwarzschild null-geodesic Woodcock GRRT,
  cosmic-web filament gas fields, cosmological gravitational lensing)

**Status (2026-12-26):** All `21/21` Layer 1 Rocq proof rows (`156` `Qed.`,
`84/84` audited theorems), `185/185` proved Creusot `.coma` files
(`185/189` on disk; `99` non-derive algorithmic `.coma` files, `83`
contracted non-derive functions, `0/0` warnings, `0/0` `#[trusted]`),
`19/19` real-code symbolic Kani harnesses across all `3` library crates
(`kernel 11/11 + adapter 3/3 + cuda 5/5`), and Layer 3 `opgraph` (`407`
C++20 host emulation checks across `40+40` CTA schedules + `3/3` symbolic
`ExprDag` & `8/8` `100%` mutation-kill + `make faial-drf` across both core
`.cu` kernels) are active and green (`97` workspace tests passing: `85`
unit + `12` doc-tests; `98` under `--features cuda`).

- **Verified MC substrate (`atome-mc-kernel`):** `#![forbid(unsafe_code)]`
  CSG geometry & ray tracking, counter-based `SplitMix64` RNG streams &
  disjoint `StreamAllocator`, binary-search grid interpolation, track-length
  / collision / surface-current `TallyStore`, checked prefix-sum
  `Compactor`, and `DeltaTracker` / `Majorant` Woodcock delta-tracking.
- **Quantization adapter (`atome-mc-adapter`):** Owns the `f64 -> int`
  hexagonal lattice boundary (`locate`/`center`/`LatticeTracker`) outside
  the Creusot-verified kernel, matching the `atome-core`
  `atome-mesh <-> atome-kernel` separation.
- **Physics-agnostic CUDA substrate (`atome-mc-cuda`):** `SoA`
  `ParticleBank` (`96 B/particle <= 128 B/particle`), fail-closed
  `CheckedLaunch` & extensible `Registry`, dynamic `cudarc` driver/NVRTC
  FFI + SHA-256 `PtxDiskCache` behind `--features cuda` (pinning
  `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`), canonical
  two-pass 256-lane `f64` reduction (`canonical_reduce_f64`,
  `scheduled_reduce_f64`, `reduce_tallies`, golden `0x403507a786c22683`),
  and both core header-free `.cu` kernels (`compact_queue.cu` and
  `reduce_tallies.cu`, `5` `__global__` entry points).
- **Layer 1 (Rocq 9.3.1):** `156` `Qed.` across all `7` theory modules,
  `0` `Admitted`, `84/84` audited theorems (`72` closed under the global
  context + `12` Flocq stdlib-classical, `0` custom axioms), discharging
  all `21/21` Layer 1 rows in [`doc/BRIDGE-MAP.md`](doc/BRIDGE-MAP.md),
  enforced in CI via `ghcr.io/atome-project/rocq:9.3.1`.
- **Layer 2 (Kani + Creusot):** `19/19` real-code symbolic Kani harnesses
  (`atome-mc-kernel` `11/11` + `atome-mc-adapter` `3/3` + `atome-mc-cuda`
  `5/5`, zero toy models or concrete-only harnesses); Creusot frontend
  green (`0` errors, `0/0` warnings locked, zero `extern_spec!`, `0/0`
  `#[trusted]`), `185/185` `.coma` files proved (`100%`, `0` unproved;
  `185/189` on disk with `4` derived `AssertEq` closures — transparently
  comprising `99` non-derive algorithmic `.coma` files and `83` contracted
  non-derive functions carrying `181` contract attributes + `4` `Invariant`
  impls), wired into CI `creusot-replay`
  (`ghcr.io/atome-project/creusot-why3:0.16`).
- **Layer 3 (`opgraph` / Faial DRF):** `2/2` core `.cu` kernels
  (`compact_queue.cu`, `reduce_tallies.cu`), `407` C++20 host emulation
  checks (`40+40` CTA schedules), `3/3` symbolic `ExprDag` equivalence
  tests + `8/8` (`100%`) mutation-kill, and `make faial-drf` wired into CI
  (`ghcr.io/atome-project/cuda-verify:latest`).

## Quick Start

Zero native C/HDF5 prerequisites — builds purely with stable Rust on Linux,
macOS, and Windows:

```bash
cargo test --workspace                            # 97 tests (85 unit + 12 doc)
cargo clippy --workspace --all-targets -- -D warnings
make doc-check                                    # rustdoc with -D warnings
make cuda-check                                   # --features cuda (cudarc FFI)
ATOME_REQUIRE_CXX=1 make opgraph                  # 407 emulation + ExprDag + 100% mutation-kill
make faial-drf                                    # Faial DRF / annotation audit
make check-all                                    # all fast local verification gates
make creusot                                      # replay 185/185 Creusot proofs
make kani                                         # run 19/19 real-code symbolic Kani harnesses
```

## Repository Layout

Three workspace member crates plus the root `atome-mc` facade:

| Path | Contents |
| :--- | :--- |
| `crates/atome-mc-kernel/` | Verification-targeted substrate (`#![forbid(unsafe_code)]`): geometry, tracking, RNG, search, compaction, estimators, Woodcock |
| `crates/atome-mc-adapter/` | `f64 -> int` quantization adapter: hex `locate`/`center`, `LatticeTracker` (Kani + unit-test verified, intentionally excluded from Creusot) |
| `crates/atome-mc-cuda/` | Pure-Rust deterministic CUDA substrate: `ParticleBank` (`96 B/particle`), `CheckedLaunch`/`Registry`, `cudarc` dynamic FFI + SHA-256 `PtxDiskCache` (`--features cuda`), canonical 256-lane `reduce`, core `.cu` kernels (`compact_queue.cu`, `reduce_tallies.cu`) |
| [`rocq/`](rocq/README.md) | Layer 1 Rocq/Flocq proofs (`7` modules, `156` `Qed.`, `84/84` audited theorems; shared `atome-rocq` switch) |
| [`opgraph/`](opgraph/README.md) | Layer 3 C++20 host emulation (`407` checks, `40+40` CTA schedules) and `3/3` symbolic `ExprDag` + `8/8` (`100%`) mutation-kill |
| [`verif/`](verif/README.md), `why3find.proofs/` | Creusot/Why3 proof artifacts (`185/185` proved, `0` unproved; `185/189` `.coma` files on disk; `99` non-derive `.coma`, `83` contracted non-derive fns; `185` replayed `.json` sessions) |
| `doc/` | Governance: overview, architecture, roadmap, proof layers, bridge map (`31` rows), TCB, gates, thresholds |
| [`scripts/`](scripts/README.md) | Style, axiom, switch-lock, bridge-map, Faial DRF, Creusot-warning (`0/0`), coverage, and doc-drift checkers |

## Verification Status

| Layer | Toolchain | Status |
| :--- | :--- | :--- |
| Layer 1 (Rocq/Flocq) | `rocq/theories/*.v` (`ghcr.io/atome-project/rocq:9.3.1`) | **Active in CI:** `156` `Qed.` across all `7` modules, `0` `Admitted`, `84/84` audited theorems (`72` closed + `12` Flocq stdlib-classical, `0` custom axioms), strict axiom gate & `10/10` (`24/24` local) switch lock green |
| Layer 2 (Kani / Creusot) | `crates/atome-mc-{kernel,adapter,cuda}` | **Active in CI:** Kani `19/19` real-code symbolic harnesses (`kernel 11/11 + adapter 3/3 + cuda 5/5`); Creusot `creusot-replay` green (`0` errors, `0/0` warnings locked, `185/185` proved [`185/189` on disk; `99` non-derive `.coma`, `83` contracted non-derive fns], `0/0` `#[trusted]`) |
| Layer 3 (`opgraph` / Faial / CUDA) | `opgraph/`, `crates/atome-mc-cuda/` | **Active in CI:** both core `.cu` kernels (`compact_queue.cu`, `reduce_tallies.cu`, `5` `__global__`), C++20 host emulation (`407` checks, `40+40` CTA schedules), `3/3` symbolic `ExprDag` + `8/8` (`100%`) mutation-kill, `faial-drf` (`2/2` `.cu` files), and `cudarc` dynamic FFI (`--features cuda`) |
| Style, rustdoc & drift locks | Workspace lints, `doc-check`, `scripts/check_*.sh` | **Active in CI & `make check-all`:** `rustfmt`, `clippy -D warnings`, `rustdoc -D warnings`, SPDX/column checks, `#[trusted]` (`0/0`), Creusot warnings (`0/0`), bridge map (`31` rows), status-claim drift lock |

## Documentation

- [Workspace overview (`doc/OVERVIEW.md`)](doc/OVERVIEW.md) — directory layout, data flow, and dependency policy
- [Architecture guide (`doc/ARCHITECTURE-GUIDE.md`)](doc/ARCHITECTURE-GUIDE.md) — Mermaid diagrams of proof stack and CI
- [Implementation checklist (`doc/TODO.md`)](doc/TODO.md) — milestone-ordered engineering backlog
- [Roadmap (`doc/ROADMAP.md`)](doc/ROADMAP.md) — milestone status map
- [Bounded problem (`doc/PROBLEM.md`)](doc/PROBLEM.md) — in-scope vs out-of-scope guarantees
- [Proof layers (`doc/PROOF-LAYERS.md`)](doc/PROOF-LAYERS.md) — exact Layer 1/2/3 verification obligations and prove census
- [Bridge map (`doc/BRIDGE-MAP.md`)](doc/BRIDGE-MAP.md) — 31-row theorem-to-artifact bijection
- [TCB boundaries (`doc/TCB-BOUNDARIES.md`)](doc/TCB-BOUNDARIES.md) — trust matrix, seams, threat model, and mandatory caveats
- [Verification gates (`doc/TESTING-AND-PROMOTION.md`)](doc/TESTING-AND-PROMOTION.md) — live status of Gates 1–6, coverage floor, and mutation baselines
- [Validation thresholds (`doc/VALIDATION-THRESHOLDS.md`)](doc/VALIDATION-THRESHOLDS.md) — numeric benchmark gates & oracle-promotion rule
- [Rocq guide (`rocq/README.md`)](rocq/README.md) · [Creusot artifacts (`verif/README.md`)](verif/README.md) · [Gate scripts (`scripts/README.md`)](scripts/README.md) · [Changelog (`CHANGELOG.md`)](CHANGELOG.md) · [Security (`SECURITY.md`)](SECURITY.md)

## Companion Repositories

- [`.github`](https://github.com/atome-project/.github) · [`atome-core`](https://github.com/atome-project/atome-core) · [`atome-nuclear`](https://github.com/atome-project/atome-nuclear) · [`atome-astro`](https://github.com/atome-project/atome-astro) · [`atome-ndgen`](https://github.com/atome-project/atome-ndgen) · [`atome-results`](https://github.com/atome-project/atome-results) · [`atome-articles`](https://github.com/atome-project/atome-articles) · [`atome-proof-layering`](https://github.com/atome-project/atome-proof-layering)

## Licenses

- **Source code:** MIT License ([`LICENSE`](LICENSE)).
- **Documentation and non-code assets:** CC-BY 4.0 ([`doc/LICENSE`](doc/LICENSE)).
