# Roadmap — `atome-mc` (Paper 3 Research Track)

Independent continuous-energy Monte Carlo research crate, kept
decoupled from the deterministic production engine. The full plan
(including the independence / oracle-promotion strategy) lives in the
monorepo at `../toward-mc.md`; this file is the milestone status map.

## Milestones

| Milestone | Version | Goal | Status |
| :--- | :--- | :--- | :--- |
| MC-0 | 0.1.0 | Single-crate scaffold | Done (2026-12-23) |
| Scaffold | 0.1.0 | Implementation scaffold: full workspace, every file spec'd | Done (2026-12-24) |
| MVP | 0.1.0 | Runnable tested CPU fixed-source MC vertical slice (toy data) | Done (2026-12-24) |
| MVP+ | 0.1.0 | Deferred-area MVP specs + compaction/Woodcock kernel slices | Done (2026-12-24) |
| Correctness hardening | 0.1.0 | C1–C5/M1–M6 code fixes; seeded disjoint RNG and normalized tallies | Done (2026-12-25) |
| MC-1 | 0.2.0 | Verified geometry & tracking substrate (CPU) | **Offline complete (`100%` Creusot + `28/28` Kani):** MC-1a pure-Rust substrate complete (`atome-mc-adapter` isolates `f64 -> int` hex quantization); MC-1b: Kani `28/28` (`kernel 10 + transport 5 + cuda 6 + data 4 + adapter 3`), Creusot frontend green (`0/0` warnings locked), **`185/185` `.coma` files proved (`0` unproved; `185/189` on disk, `0/0` `#[trusted]`)**; upstream `atome-core 0.1.0` contract reuse & CI `creusot-replay` remain |
| MC-2 | 0.3.0 | CE nuclear data (Schema 3.x-CE, two ingestion paths) | **Offline complete:** BOTH `Hdf5BundleReader` (Schema `3.0.0-ce`, streaming SHA-256) AND independent `AsciiAceReader` + `PathCrossValidator` (`u238_300k.ace` vs `bundle.h5`: `2,155` pts, `max_rel_diff = 9.96e-10 < 1e-8`; `fe56_300k.ace` modern `2.0.1`; `98.4%` ACE mutant kill rate) + URR `ProbabilityTable::sample_band` implemented; Rocq `L1_MC_XsSearch.v` (`MC-XS-1..3`, `28` `Qed.`) & `L1_MC_Prng.v` (`MC-PRNG-1..4`, `35` `Qed.`) **proved & in CI**; external `8`-nuclide real `JEFF-3.3` archive cross-validation remains |
| MC-3 | 0.4.0 | Collision physics, estimators, eigenvalue (CPU gold) | **Offline complete:** exact MF=4 two-body elastic kinematics (isotropic/tabular/Legendre, pole-safe 3D rotation), discrete inelastic level scattering, MF=5 Watt & tabular CE fission spectra, URR lookup, full multi-region Woodcock delta-tracking loop (`demo delta` `0.28 sigma` analog parity), eigenvalue power iteration, Wilks 95/95, and **all `21/21` Layer 1 Rocq rows proved (`156` `Qed.`, `84/84` audited: `72` closed + `12` Flocq stdlib-classical, `0` custom axioms, in CI)**; external real-data CE campaigns & optional continuum measure-theoretic Rocq generalizations remain |
| MC-4 | 0.5.0 | Tier 1 CPU qualification vs OpenMC / ICSBEP | **Offline specs & builders complete:** typed `DeckSpec`/`TIER1_SPECS` for all `4` Tier 1 benchmarks (`icbep-jezebel`, `icbep-godiva`, `icbep-flattop`, `icbep-zppr`), `build_tier1_sphere_model_with_tables` (external `JEFF-3.3` plug-in ready), and `demo jezebel` `[toy-xs offline baseline]`; external `JEFF-3.3` HDF5 bundles & CPU OpenMC `0.15.3` qualification runs remain |
| MC-5 | 0.6.0 | Native CUDA event-based transport + Layer 3 suite | **Offline host & emulation complete:** host SoA runtime (`96 B/n`), `6/6` header-free `.cu` kernels (`9` `__global__`), `479/479` C++20 emulation checks (`40+40` CTA schedules), `27/27` CUDA tests (`0` ULP diff, `BitwiseParityHarness` `0` mismatches), and Rocq `L1_MC_{Compaction,Reduction}.v` (`MC-COMP-1..3`, `MC-RED-1..2`) proved & in CI; live GPU execution, `cudarc` driver FFI, `opgraph` symbolic `ExprDag` mutation harness & Faial DRF remain |
| MC-6 | 0.7.0 | Tier 2 Superphénix campaign + roofline performance | Planned (awaiting live GPU & external `JEFF-3.3` bundle) |
| MC-7 | 0.8.0 / 1.0.0-rc | Oracle promotion + Tier 3 fusion + Paper 3 | Planned |
| MC-8 | post-1.0 | Depletion, DAGMC, photon/electron transport | Deferred |

Each milestone's tasks, proof obligations, and acceptance gates are
specified in `../toward-mc.md` Section 5 and in the per-module docs
under `crates/`. Numeric pass/fail gates: [`VALIDATION-THRESHOLDS.md`](VALIDATION-THRESHOLDS.md).
Verification obligations: [`PROOF-LAYERS.md`](PROOF-LAYERS.md) and [`BRIDGE-MAP.md`](BRIDGE-MAP.md).

## Phase Summary

- **Phase 1 — CPU truth (`MC-1`…`MC-4`):** offline verified CPU substrate,
  dual CE ingestion, full CE collision/Woodcock transport, and Tier 1
  builders complete (`248` workspace tests passing); awaiting external
  `JEFF-3.3` bundles and CPU OpenMC `0.15.3` qualification runs.
- **Phase 2 — GPU engine (`MC-5`…`MC-6`):** host SoA, `6/6` `.cu` kernels,
  and C++20 host emulation (`479/479`) complete; awaiting live GPU
  `cudarc` FFI, `ExprDag` mutation harness, Faial DRF, `compute-sanitizer`,
  and Superphénix roofline.
- **Phase 3 — Promotion (`MC-7`):** dual-oracle transition, per-domain
  OpenMC replacement, fusion extension, Paper 3 submission.
