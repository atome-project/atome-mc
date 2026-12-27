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
| MC-1 | 0.2.0 | Verified geometry & tracking substrate (CPU) | **Complete (`100%` Creusot + `19/19` Kani, CI active):** MC-1a pure-Rust substrate complete (`atome-mc-adapter` isolates `f64 -> int` hex quantization); MC-1b: Kani `19/19` real-code symbolic harnesses (`kernel 11 + adapter 3 + cuda 5`), Creusot frontend green (`0/0` warnings locked, zero `extern_spec!`), **`185/185` `.coma` files proved (`0` unproved; `185/189` on disk; `99` non-derive `.coma`, `83` contracted non-derive fns; `0/0` `#[trusted]`)**, CI `creusot-replay` enabled; upstream `atome-core 0.1.0` contract reuse remains post-publish |
| MC-2 | 0.3.0 | CE nuclear data (Schema 3.x-CE, two ingestion paths) | **Offline complete:** BOTH `Hdf5BundleReader` (Schema `3.0.0-ce`, streaming SHA-256) AND independent `AsciiAceReader` + `PathCrossValidator` (`u238_300k.ace` vs `bundle.h5`: `2,155` pts, `max_rel_diff = 9.96e-10 < 1e-8`; `fe56_300k.ace` modern `2.0.1`; `98.4%` ACE mutant kill rate) + URR `ProbabilityTable::sample_band` implemented; Rocq `L1_MC_XsSearch.v` (`MC-XS-1..3`, `28` `Qed.`) & `L1_MC_Prng.v` (`MC-PRNG-1..4`, `35` `Qed.`) **proved & in CI**; external `8`-nuclide real `JEFF-3.3` archive cross-validation remains |
| MC-3 | 0.4.0 | Collision physics, estimators, eigenvalue (CPU gold) | **Offline complete:** exact MF=4 two-body elastic kinematics (isotropic/tabular/Legendre, pole-safe 3D rotation), discrete inelastic level scattering, MF=5 Watt & tabular CE fission spectra, URR lookup, full multi-region Woodcock delta-tracking loop (`demo delta` `0.28 sigma` analog parity), eigenvalue power iteration, Wilks 95/95, and **all `21/21` Layer 1 Rocq rows proved (`156` `Qed.`, `84/84` audited: `72` closed + `12` Flocq stdlib-classical, `0` custom axioms, in CI)**; external real-data CE campaigns & optional continuum measure-theoretic Rocq generalizations remain |
| MC-4 | 0.5.0 | Tier 1 CPU qualification vs OpenMC / ICSBEP | **Offline specs & builders complete:** typed `DeckSpec`/`TIER1_SPECS` for all `4` Tier 1 benchmarks (`icbep-jezebel`, `icbep-godiva`, `icbep-flattop`, `icbep-zppr`), `build_tier1_sphere_model_with_tables` (external `JEFF-3.3` plug-in ready), and `demo jezebel` `[toy-xs offline baseline]`; external `JEFF-3.3` HDF5 bundles & CPU OpenMC `0.15.3` qualification runs remain |
| MC-5 | 0.6.0 | Native CUDA event-based substrate + Layer 3 suite | **Complete (core substrate):** host SoA runtime (`96 B/particle`), dynamic `cudarc` FFI + SHA-256 PTX disk cache (`--features cuda`), `2/2` header-free core `.cu` kernels (`5` `__global__`), `407` C++20 emulation checks (`40+40` CTA schedules), **`3/3` symbolic `ExprDag` + `8/8` (`100%`) mutation-kill**, `make faial-drf` (`2/2` `.cu`, CI `faial-drf:2026.12`), and Rocq `L1_MC_{Compaction,Reduction}.v` proved & in CI |
| MC-6 | 0.7.0 | Tier 2 Superphénix campaign + roofline performance | **Offline 9-state builder ready:** typed `TIER2_SPX_SPECS`, `SpxWoodcockPinZone` (`HexLattice`), and `build_tier2_spx_model_with_tables` (`7` hom + `2` het, smoke-tested offline); awaiting external `JEFF-3.3` bundle & live GPU roofline |
| MC-7 | 0.8.0 / 1.0.0-rc | Oracle promotion + Tier 3 fusion + Paper 3 | **Offline fusion physics ready:** MF=6 Kalbach-Mann/continuum tabular scattering + `Li-6`/`Li-7` TBR/KERMA heating tallies; awaiting external `JEFF-4.0`, dual-oracle releases & Paper 3 |
| MC-8 | post-1.0 | Depletion, DAGMC, photon/electron transport | Deferred |

Each milestone's tasks, proof obligations, and acceptance gates are
specified in `../toward-mc.md` Section 5 and in the per-module docs
under `crates/`. Numeric pass/fail gates: [`VALIDATION-THRESHOLDS.md`](VALIDATION-THRESHOLDS.md).
Verification obligations: [`PROOF-LAYERS.md`](PROOF-LAYERS.md) and [`BRIDGE-MAP.md`](BRIDGE-MAP.md).

## Phase Summary

- **Phase 1 — CPU truth (`MC-1`…`MC-4`):** physics-agnostic verified CPU
  substrate complete in `atome-mc` (`3` member crates); nuclear CE ingestion,
  transport, and Tier 1–3 decks live in `atome-nuclear/crates/atome-continuous-mc`.
- **Phase 2 — GPU engine (`MC-5`…`MC-6`):** host SoA, `cudarc` dynamic FFI,
  `2/2` core `.cu` kernels, `407` C++20 emulation checks, `3/3` `ExprDag` +
  `8/8` (`100%`) mutation-kill, and `faial-drf` complete and L4-verified (`8/8`
  clean `compute-sanitizer` runs with `atome-astro`).
- **Phase 3 — Promotion (`MC-7`):** offline Tier 3 fusion MF=6 + TBR/KERMA
  tallies complete; awaiting dual-oracle transition, per-domain OpenMC
  replacement, external `JEFF-4.0`, and Paper 3 submission.
