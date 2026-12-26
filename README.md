# atome-mc

Independent continuous-energy Monte Carlo research crate for the
[Atome Project](https://github.com/atome-project), accompanying Paper 3
(`atome-articles/papers/atome_mc_paper.typ`).

Kept strictly decoupled from the deterministic production chain in
[`atome-core`](https://github.com/atome-project/atome-core) and
[`atome-nuclear`](https://github.com/atome-project/atome-nuclear).

**Status (2026-12-26):** Offline continuous-energy CPU transport,
multi-region Woodcock delta-tracking, dual nuclear-data ingestion
(SHA-256-sealed Schema `3.0.0-ce` HDF5 + independent ASCII ACE reader and
cross-validator), Tier 1 ICSBEP deck specs/builders, all `21/21` Layer 1
Rocq proof rows, `185/185` proved Creusot `.coma` files (`185/189` on
disk), `28/28` Kani harnesses, and C++20 host emulation of all `6/6` CUDA
kernels (`479/479` checks) are
active and green (`248` workspace tests passing: `206` unit/integration +
`42` doc-tests).

- **Verified CPU reference:** CSG geometry/tracking, counter-based
  `SplitMix64` RNG streams, linear + log-log energy-grid search,
  track-length / collision / surface-current estimators, checked
  prefix-sum compaction, full multi-region Woodcock delta-tracking loop
  (`RegionMap`, `MultiRegionTotalXs`, `MAX_DELTA_STEPS`) with per-grid
  majorants, unionized-grid macroscopic cross-sections, exact MF=4
  two-body elastic kinematics (isotropic/tabular/Legendre CM cosines,
  pole-safe 3D rotation), discrete inelastic level scattering, MF=5 Watt
  & tabular CE fission spectra, URR probability-table band sampling,
  eigenvalue power iteration, Wilks 95/95 tolerance bounds, and
  deterministic `2,000`-trial property tests.
- **Dual CE nuclear-data ingestion (`atome-mc-data`):** Both
  `Hdf5BundleReader` (Schema `3.0.0-ce`, `hdf5-metno` + `sha2` streaming
  verification) AND independent `AsciiAceReader` + `PathCrossValidator`
  (legacy 1.0 & modern `2.0.0`/`2.0.1` ASCII Type-1 ACE; `u238_300k.ace`
  vs `bundle.h5` over `2,155` union points: `max_rel_diff = 9.96e-10 <
  1e-8`; `fe56_300k.ace` modern `2.0.1` threshold zero-padding; `98.4%`
  ACE mutant kill rate).
- **Quantization adapter (`atome-mc-adapter`):** Owns the `f64 -> int`
  hexagonal lattice boundary (`locate`/`center`/`LatticeTracker`)
  outside the Creusot-verified kernel, matching the `atome-core`
  `atome-mesh <-> atome-kernel` separation.
- **Layer 1 (Rocq 9.3.1):** `156` `Qed.` across all `7` theory modules,
  `0` `Admitted`, `84/84` audited theorems (`72` closed under the global
  context + `12` Flocq stdlib-classical, `0` custom axioms), discharging
  all `21/21` Layer 1 rows in [`doc/BRIDGE-MAP.md`](doc/BRIDGE-MAP.md)
  (with `MC-WILKS-1`'s continuous measure-theoretic coverage noted as
  post-MVP), enforced in CI via `ghcr.io/atome-project/rocq:9.3.1`.
- **Layer 2 (Kani + Creusot):** `28/28` Kani harnesses
  (`atome-mc-kernel` `10/10` + `atome-mc-transport` `5/5` +
  `atome-mc-cuda` `6/6` + `atome-mc-data` `4/4` + `atome-mc-adapter`
  `3/3`); Creusot frontend green (`0` errors, `0/0` warnings locked),
  `185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on disk
  with `4` derived `AssertEq` closures), `185` replayed `.json` sessions
  in `why3find.proofs/`, `0/0` `#[trusted]`.
- **Layer 3 (`opgraph` / `atome-mc-cuda`):** Host SoA bank (`96 B/n`),
  `6/6` header-free `.cu` kernels (`9` `__global__`), `479/479` C++20
  emulation checks (`40+40` CTA schedules), `27/27` CUDA tests (`0` ULP
  diff, `BitwiseParityHarness` `0` mismatches).
- **Still pending (external data / GPU hardware):** External `8`-nuclide
  real `JEFF-3.3` archive cross-validation, Tier 1 ICSBEP runs against
  real `JEFF-3.3` bundles & CPU OpenMC `0.15.3`, live-GPU `cudarc` FFI +
  `compute-sanitizer`, `opgraph` symbolic `ExprDag` mutation harness +
  Faial DRF, Tier 2 Superphénix roofline, and optional measure-theoretic
  Rocq generalizations (full roadmap in [`doc/ROADMAP.md`](doc/ROADMAP.md)
  and `../toward-mc.md`).

## Quick Start

**System prerequisite:** Native HDF5 (`libhdf5-dev pkg-config` on
Debian/Ubuntu; `brew install hdf5 pkg-config` on macOS) for
`hdf5-metno` in `atome-mc-data`. The pure-Rust crates
(`atome-mc-kernel`, `atome-mc-adapter`) build without HDF5.

```bash
cargo run -p atome-mc-cli -- --self-test          # kernel smoke checks
cargo run -p atome-mc-cli -- demo slab            # analytic slab benchmark
cargo run -p atome-mc-cli -- demo slab --histories 2000 --seed 42
cargo run -p atome-mc-cli -- demo eigenvalue      # analytic k_inf benchmark
cargo run -p atome-mc-cli -- demo delta           # 2-region analog vs Woodcock
cargo run -p atome-mc-cli -- demo jezebel         # Tier 1 Jezebel [toy-xs baseline]
cargo run -p atome-mc-cli -- decks                # benchmark deck registry
cargo run -p atome-mc-cli -- --deck icbep-jezebel --info
cargo test --workspace                            # 248 tests (206 unit/integ + 42 doc)
cargo clippy --workspace --all-targets -- -D warnings
make doc-check                                    # rustdoc with -D warnings
make check-all                                    # all fast local verification gates
make help                                         # list all Makefile targets
```

### Reference Demo Evidence

- **Fixed-source pure-absorber slab** (`100,000` histories, seed
  `0x5EED_1234`): leakage `0.082050` vs analytic `exp(-Sigma_a L) =
  0.082085` (`0.04 sigma`), capture track-length tally `0.916564`
  **per source neutron** (normalized by `histories_per_batch`, batch
  `rel_err = 0.00289`).
- **One-group eigenvalue power iteration** (`10,000` histories/batch,
  seed `0x5EED_1234`, toy fissile medium): batch-mean
  `k = 1.887775 ± 0.003389` vs analytic `k_inf = 1.875` (`3.77 sigma`,
  within the `5 sigma` acceptance gate; multi-seed checks at `100k`
  histories/batch land within `1.1 sigma`), converged in `4` batches
  with Shannon entropy `2.124415`.
- **Two-region Woodcock delta-tracking parity** (`demo delta`, `50,000`
  histories, seed `0x5EED_1234`): analog leakage `0.232920` vs Woodcock
  `0.232180` (`0.28 sigma`), per-region capture collision tallies within
  `0.27 sigma` / `0.03 sigma`, `virtual_fraction = 0.3927`.
- **Tier 1 Jezebel geometry smoke baseline** (`demo jezebel`,
  `PU-MET-FAST-001` `R = 6.3849 cm`, `[toy-xs offline baseline]` — NOT
  external `JEFF-3.3` qualification): converged in `9` batches
  (`k_eff = 1.048300` final, `1.112456 ± 0.038607` batch mean).

## Repository Layout

Six workspace member crates plus the root `atome-mc` facade:

| Path | Contents |
| :--- | :--- |
| `crates/atome-mc-kernel/` | Verification-targeted substrate (`#![forbid(unsafe_code)]`): geometry, tracking, RNG, search, compaction, estimators, Woodcock |
| `crates/atome-mc-adapter/` | `f64 -> int` quantization adapter: hex `locate`/`center`, `LatticeTracker` (unit-test verified, intentionally excluded from Creusot) |
| `crates/atome-mc-data/` | CE nuclear data: Schema `3.0.0-ce` model + URR tables, SHA-256-sealed `Hdf5BundleReader` (`hdf5-metno` + `sha2`), independent `AsciiAceReader` + `PathCrossValidator` |
| `crates/atome-mc-transport/` | CPU reference transport: analog + Woodcock delta-tracking loops, MF=4/5/URR collision physics, eigenvalue power iteration, tallies & Wilks 95/95 |
| `crates/atome-mc-cuda/` | Event-based CUDA backend: SoA particle bank (`96 B/n`), event queues, `CheckedLaunch`, `6` `.cu` kernels (`9` `__global__`), CPU↔GPU parity harness |
| `crates/atome-mc-cli/` | Benchmark runner CLI: analytic/delta/Jezebel demos, typed Tier 1 ICSBEP specs & builders, Tier 2/3 deck registry |
| [`rocq/`](rocq/README.md) | Layer 1 Rocq/Flocq proofs (`7` modules, `156` `Qed.`, `84/84` audited theorems [`72` closed + `12` stdlib-classical, `0` custom axioms]; shared `atome-rocq` switch) |
| `opgraph/` | Layer 3 C++20 host-emulation verification (`479/479` checks, `40+40` CTA schedules) & planned symbolic `ExprDag` mirrors |
| [`verif/`](verif/README.md), `why3find.proofs/` | Creusot/Why3 proof artifacts (`185/185` proved, `0` unproved; `185/189` `.coma` files on disk; `185` replayed `.json` sessions) |
| `doc/` | Governance: overview, architecture, roadmap, proof layers, bridge map, TCB, gates, thresholds |
| [`scripts/`](scripts/README.md) | Style, axiom, switch-lock, bridge-map, Creusot-warning (`0/0`), coverage, and doc-drift checkers |

## Verification Status

| Layer | Toolchain | Status |
| :--- | :--- | :--- |
| Layer 1 (Rocq/Flocq) | `rocq/theories/*.v` (`ghcr.io/atome-project/rocq:9.3.1`) | **Active in CI:** `156` `Qed.` across all `7` modules, `0` `Admitted`, `84/84` audited theorems (`72` closed + `12` Flocq stdlib-classical, `0` custom axioms), strict axiom gate & `10/10` (`24/24` local) switch lock green |
| Layer 2 (Kani / Creusot) | `crates/atome-mc-{kernel,transport,cuda,data,adapter}` | **Kani (`28/28`):** kernel `10/10` + transport `5/5` + cuda `6/6` + data `4/4` + adapter `3/3`. **Creusot:** frontend green (`0` errors, `0/0` warnings locked), `185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on disk), `0/0` `#[trusted]` |
| Layer 3 (`opgraph` / CUDA) | `opgraph/`, `crates/atome-mc-cuda/` | **Active in CI:** all `6/6` `.cu` kernels (`9` `__global__`) + C++20 host emulation (`479/479` checks, `40+40` CTA schedules) & `27/27` CUDA tests (`BitwiseParityHarness` `0` mismatches, `0` ULP diff); symbolic `ExprDag` mutation harness, `cudarc` FFI & live-GPU Faial/sanitizer remain at `MC-5` |
| Style, rustdoc & drift locks | Workspace lints, `doc-check`, `scripts/check_*.sh` | **Active in CI & `make check-all`:** `rustfmt`, `clippy -D warnings`, `rustdoc -D warnings`, SPDX/column checks, `#[trusted]` (`0/0`), Creusot warnings (`0/0`), bridge map (`36` rows), status-claim drift lock |

## Documentation

- [Workspace overview (`doc/OVERVIEW.md`)](doc/OVERVIEW.md) — directory layout, data flow, and dependency policy
- [Architecture guide (`doc/ARCHITECTURE-GUIDE.md`)](doc/ARCHITECTURE-GUIDE.md) — vertical Mermaid diagrams of proof stack, GPU loop, and CI
- [Implementation checklist (`doc/TODO.md`)](doc/TODO.md) — milestone-ordered engineering backlog
- [Roadmap (`doc/ROADMAP.md`)](doc/ROADMAP.md) — `MC-1`…`MC-8` milestone status map
- [Bounded problem (`doc/PROBLEM.md`)](doc/PROBLEM.md) — in-scope vs out-of-scope guarantees
- [Proof layers (`doc/PROOF-LAYERS.md`)](doc/PROOF-LAYERS.md) — exact Layer 1/2/3 verification obligations and prove census
- [Bridge map (`doc/BRIDGE-MAP.md`)](doc/BRIDGE-MAP.md) — 36-row theorem-to-artifact bijection
- [TCB boundaries (`doc/TCB-BOUNDARIES.md`)](doc/TCB-BOUNDARIES.md) — trust matrix, seams, threat model, and mandatory caveats
- [Verification gates (`doc/TESTING-AND-PROMOTION.md`)](doc/TESTING-AND-PROMOTION.md) — live status of Gates 1–6, coverage floor, and mutation baselines
- [Validation thresholds (`doc/VALIDATION-THRESHOLDS.md`)](doc/VALIDATION-THRESHOLDS.md) — numeric benchmark gates & oracle-promotion rule
- [Rocq guide (`rocq/README.md`)](rocq/README.md) · [Creusot artifacts (`verif/README.md`)](verif/README.md) · [Gate scripts (`scripts/README.md`)](scripts/README.md) · [Changelog (`CHANGELOG.md`)](CHANGELOG.md) · [Security (`SECURITY.md`)](SECURITY.md)

## Companion Repositories

- [`.github`](https://github.com/atome-project/.github) · [`atome-core`](https://github.com/atome-project/atome-core) · [`atome-nuclear`](https://github.com/atome-project/atome-nuclear) · [`atome-ndgen`](https://github.com/atome-project/atome-ndgen) · [`atome-results`](https://github.com/atome-project/atome-results) · [`atome-articles`](https://github.com/atome-project/atome-articles) · [`atome-proof-layering`](https://github.com/atome-project/atome-proof-layering)

## Licenses

- **Source code:** MIT License ([`LICENSE`](LICENSE)).
- **Documentation and non-code assets:** CC-BY 4.0 ([`doc/LICENSE`](doc/LICENSE)).
