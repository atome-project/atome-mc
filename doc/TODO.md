# Implementation TODO — `atome-mc`

Actionable, milestone-ordered checklist for building **`atome-mc`**. Structured so offline pure-Rust, formal-proof, and host-emulation engineering progresses without external-data or GPU hardware blockers.

For the full strategy, see `../toward-mc.md`; for verification obligations, see [`PROOF-LAYERS.md`](PROOF-LAYERS.md) and [`BRIDGE-MAP.md`](BRIDGE-MAP.md); for numeric pass/fail gates, see [`VALIDATION-THRESHOLDS.md`](VALIDATION-THRESHOLDS.md).

---

## Where We Stand Today

**Status (2026-12-27):** `atome-mc` is the physics-agnostic `3`-crate verified
Monte Carlo substrate (`atome-mc-kernel`, `atome-mc-adapter`, `atome-mc-cuda`).
Domain-specific solvers live in `atome-nuclear/crates/atome-continuous-mc` and
`atome-astro/crates/atome-astro-rt`:
- **Layer 1 (Rocq 9.3.1):** **`156` `Qed.`** across all `7` modules, `0`
  `Admitted`, **`84/84` audited theorems** (`72` closed + `12` Flocq
  stdlib-classical, **`0` custom axioms**), discharging all `21/21` Layer 1
  rows in [`BRIDGE-MAP.md`](BRIDGE-MAP.md) (with `MC-WILKS-1`'s continuous
  measure-theoretic IID coverage noted as post-MVP), enforced in CI on
  `ghcr.io/atome-project/rocq:9.3.1`.
- **Layer 2 (Kani + Creusot):** Kani **`19/19` real-code symbolic harnesses**
  (`kernel 11/11` + `adapter 3/3` + `cuda 5/5`, zero toy models or
  concrete-only harnesses); Creusot frontend green (`0` errors, **`0/0`
  warnings locked**, zero `extern_spec!`), **`185/185` `.coma` files proved
  (`100%`, `0` unproved; `185/189` on disk; `99` non-derive `.coma`, `83`
  contracted non-derive fns)**, `185` replayed `.json` sessions (`0/0`
  `#[trusted]`), enabled in CI `creusot-replay`
  (`ghcr.io/atome-project/creusot-why3:0.16`).
- **Layer 3 (Core CUDA substrate):** Dynamic `cudarc` FFI (`--features cuda`),
  `2/2` core `.cu` kernels (`compact_queue.cu` with bank-conflict-free
  padded `uint64_t` Blelloch scan, `reduce_tallies.cu`, `5` `__global__`),
  persistent `GpuCompactWorkspace` and `GpuReduceWorkspace`, `407` C++20
  checks, `3/3` symbolic `ExprDag` + `8/8` (`100%`) mutation-kill, and
  `make faial-drf` (`2/2` `.cu` files, CI
  `ghcr.io/atome-project/faial-drf:2026.12`) are all green.

**Next steps (domain & hardware runs):**
1. **Nuclear/fusion CE MC qualification:** Run `atome-nuclear/crates/atome-continuous-mc`
   with real `JEFF-3.3`/`JEFF-4.0` Schema `3.0.0-ce` bundles against CPU OpenMC
   `0.15.3`.
2. **Live-GPU hardware verification:** Keep `compact_queue.cu` and
   `reduce_tallies.cu` clean under `compute-sanitizer` (`memcheck`/`racecheck`/
   `synccheck`/`initcheck`) across `L4`/`A100`/`G4` Blackwell (`sm_120`).

**Standalone workspace:** `atome-mc` has zero sibling cross-repo path
dependencies and zero native C/HDF5 dependencies in default builds.

```bash
# Inner dev loop:
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
make doc-check
make check-all
make cuda-check
ATOME_REQUIRE_CXX=1 make opgraph
```

---

## Track 0 — `MC-1a`: Lightweight Pure-Rust Kernel (Complete)

### 0.1 Counter-based PRNG (`crates/atome-mc-kernel/src/rng.rs`)
- [x] Implement fallible `CounterRng` for `SplitMix64` (`next_word`, `next_f64` using the top 52 bits with `2^-52` granularity) and seeded bounded `from_range` streams.
- [x] Implement random-access `Allocate` for `StreamAllocator`: checked `(batch, history)` ordinals own disjoint `[base, base + stride)` ranges.
- [x] Add unit tests: canonical known-answer vectors, allocated-offset equivalence, replay determinism, disjoint words, schedule independence, overflow, and exhaustion errors.
- [x] Add runnable kernel and transport doc-tests.

### 0.2 CSG Surfaces (`crates/atome-mc-kernel/src/geometry.rs`, Part A)
- [x] Add checked constructors for `Direction`, `Plane`, `Sphere`, `Cylinder` (including ghost side-hit rejection).
- [x] Implement `Surface` for `SurfaceKind` (`level`, `intersect`, `normal`).
- [x] Add analytic intersection and degenerate constructor tests.

### 0.3 Cell Algebra & Hexagonal Lattice (`crates/atome-mc-kernel/src/geometry.rs`, `atome-mc-adapter`)
- [x] Add `MAX_CSG_DEPTH` and depth-bounded `Cell::contains(&self, surfaces, p)`.
- [x] Implement `LatticeQuery` (`locate`, `center`) for `HexLattice` (`MAX_HEX_RINGS = 256`, `f64 -> int` boundary isolated in `atome-mc-adapter`).
- [x] Add unit tests across rings `0, 1, 2, 5, 255, 256` and extreme finite / `NaN` / `Inf` checks.

### 0.4 Particle Tracking (`crates/atome-mc-kernel/src/tracking.rs`)
- [x] Implement `Tracker` (`distance_to_boundary`, `locate`, `advance`, `cross_surface`) with `MAX_SURFACE_CROSSINGS` and `ParticleLife`.
- [x] Reject non-positive/non-finite `energy` or `weight` in `ParticleState::new`.
- [x] Integrate multi-cell / hex-lattice tracking (`LatticeTracker` in `atome-mc-adapter`) and sphere/hex path-length tests.

### 0.5 CE Grid Search & Interpolation (`crates/atome-mc-kernel/src/search.rs`)
- [x] Implement `BracketSearch` (`bracket`, linear-linear `interpolate`, `interpolate_log_log`) and `2,000`-trial `SplitMix64` property tests.

### 0.6 Estimators, Woodcock & Compaction (`crates/atome-mc-kernel/src/{estimator,woodcock,compact}.rs`)
- [x] Implement `TallyStore` (track-length, collision, surface-current), `Majorant::new`/`from_tables` + `DeltaTracker::step`, and `Compactor::plan`/`apply` with `2,000`-trial `SplitMix64` property tests.

### 0.7 Lightweight CLI Self-Test (`crates/atome-mc-cli/`)
- [x] Add zero-dep `std::env::args` dispatch (`decks`, `--deck <name> --info`, `--self-test`, `demo slab|eigenvalue|delta|jezebel`) with warning-free `make check-all`.

---

## Track 1 — `MC-1b`: Layer 2 Creusot & Kani

- [x] Activate `creusot-std = "0.16"` in `Cargo.toml` and `crates/atome-mc-kernel/Cargo.toml` (LGPL exceptions approved in `deny.toml`).
- [ ] Replace ad-hoc kernel helpers where appropriate with reused verified contracts (`C2`, `C16`, `C17`/`C23`, `C19`) once `atome-core 0.1.0` publishes.
- [x] Land Creusot `#[requires]`/`#[ensures]`/`#[invariant]` contracts & `Invariant` impls across `compact`, `rng`, `estimator`, `geometry`, `tracking`, `woodcock`, `search`, `error`, `lib` — **Done 2026-12-26:** **`185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on disk)**, **`0/0` warnings locked**, `185` replayed `.json` sessions (`0/0` `#[trusted]`), including `TallyStore::with_capacity` and the `ValidatedGrid<'a>` witness in `search.rs`.
- [x] Enable CI `creusot-replay` (`ghcr.io/atome-project/creusot-why3:0.16`).
- [x] Add real-code symbolic Kani harnesses (`19/19`: `11` kernel + `3` adapter + `5` cuda; zero toy/concrete-only harnesses).
- [x] Update `doc/BRIDGE-MAP.md` `L2` rows (`MC-PRNG-5`, `MC-COMP-4`, `MC-GEO-1`/`2`, `MC-WOOD-5`, `MC-EST-4`, `MC-XS-4`) to live proved state (`185/185` proved, `0` unproved; `99` non-derive `.coma`, `83` contracted non-derive fns; `MC-WILKS-3` host crate pending).

---

## Track 2 — `MC-2`: CE Nuclear Data & First Rocq Proofs (`atome-ndgen` Schema `3.x-CE`)

- [x] Define and implement Schema `3.0.0-ce` in `atome-ndgen` (`build-ce` CLI, SHA-256-sealed `bundle.h5` + `manifest.json`).
- [x] Implement `atome-mc-data`: streaming SHA-256 `Hdf5BundleReader` (`bundle.rs`), independent `AsciiAceReader` + `PathCrossValidator` (`ace.rs`, `u238_300k.ace` vs `bundle.h5` `2,155` pts `max_rel_diff = 9.96e-10 < 1e-8`, `fe56_300k.ace` modern `2.0.1`, `98.4%` ACE mutant kill rate), URR `ProbabilityTable::sample_band` (`schema.rs`), and unionized-grid macro-xs builder (`xs.rs`).
- [ ] Pass external `8`-nuclide real `JEFF-3.3` archive cross-validation (`U-238`, `Pu-239`, `U-235`, `Na-23`, `Fe-56`, `B-10`, `Li-6`, `Li-7`) between ACE and `atome-ndgen` paths.
- [x] Prove `rocq/theories/L1_MC_XsSearch.v` (`MC-XS-1..3`, `28` `Qed.`, incl. Flocq `binary64` `interp_error_bound`) and `L1_MC_Prng.v` (`MC-PRNG-1..4`, `35` `Qed.`, incl. exact full period `splitmix64_full_period`).
- [x] Replace scaffold guard in `scripts/check_rocq_assumptions.sh` with fail-closed `Print Assumptions` audit (`84/84` theorems: `72` closed + `12` Flocq stdlib-classical, `0` custom axioms).
- [x] Activate `rocq-replay` in CI (`ghcr.io/atome-project/rocq:9.3.1`).

---

## Track 3 — `MC-3`: CPU Gold Transport & Unbiasedness Proofs

- [x] Implement `atome-mc-transport` offline physics & loops: analog + full multi-region Woodcock delta-tracking (`history.rs`, `woodcock.rs`, `RegionMap`, `MultiRegionTotalXs`, `MAX_DELTA_STEPS`, `tests/delta_tracking.rs`), exact MF=4 two-body elastic kinematics (isotropic/tabular/Legendre, pole-safe 3D rotation), discrete inelastic level scattering, MF=5 exact 4-draw Watt & tabular CE fission spectra, URR probability-table lookup (`collision.rs`), `eigenvalue.rs` power iteration + Shannon entropy, and `tally.rs` batch `sigma` + Wilks 95/95.
- [x] Prove `L1_MC_Woodcock.v` (`MC-WOOD-1..4`, `20` `Qed.`), `L1_MC_Estimators.v` (`MC-EST-1..3`, `18` `Qed.`, incl. `surface_current_consistent`), and `L1_MC_Wilks.v` (`MC-WILKS-1` core + `MC-WILKS-2`, `19` `Qed.`). Optional post-MVP: continuum measure-theoretic generalizations (`mathcomp-analysis`).
- [x] Switch CI `rocq-replay` to `make check-axioms-strict` (`156` `Qed.`, `0` `Admitted`, green in `make check-all` and CI).
- [x] Verify infinite-medium analytic `k_inf`, track-length vs collision agreement within `sigma`, and multi-region analog vs Woodcock parity (`demo delta` `0.28 sigma`).

---

## Track 4 — `MC-4`: Tier 1 ICSBEP Qualification vs OpenMC

- [x] Add typed Tier 1 ICSBEP deck specs & offline builders in `atome-mc-cli` (`decks.rs`, `main.rs`): `icbep-jezebel` (`PU-MET-FAST-001`), `icbep-godiva` (`HEU-MET-FAST-001`), `icbep-flattop` (`PU-MET-FAST-006`), `icbep-zppr` (`ZPPR-LMFR-EXP-002`), `build_tier1_sphere_model_with_tables`, and `demo jezebel` `[toy-xs offline baseline]`.
- [ ] Run external `JEFF-3.3` HDF5 bundles and verify `|Delta k| <= 10 pcm` vs CPU OpenMC `0.15.3` and within ICSBEP evaluation uncertainty vs experiment.
- [ ] Export fixed-seed reproducibility fixtures to `atome-results`.

---

## Track 5 — `MC-5`: Native CUDA Event-Based Engine + Layer 3 `opgraph` + Parity

- [x] Implement host `atome-mc-cuda`: SoA particle bank (`96 B/n <= 128 B/n`), event queues (`EventEngine`, swapped `EventScratch`), `CheckedLaunch` + `KernelSig`, and `BitwiseParityHarness` (`27/27` tests, `0` ULP diff, `0` mismatches).
- [x] Implement all `6` header-free C++20 `.cu` kernels (`10` `__global__`: `xs_lookup`, `advance_track`, `surface_cross`, `collision`, `compact_queue`, `reduce_tallies`) + `407`-check C++20 host emulation (`40+40` CTA schedules, active in CI `opgraph`).
- [x] Prove `L1_MC_Compaction.v` (`MC-COMP-1..3`, `10` `Qed.`) and `L1_MC_Reduction.v` (`MC-RED-1..2`, `26` `Qed.`, incl. Flocq `binary64` `two_pass_error_bound`).
- [x] Complete `opgraph/` symbolic `19`-opcode `ExprDag` equivalence & `8/8` (`100%`) mutation-kill across both core `.cu` kernels (`2/2`: `compact_queue.cu`, `reduce_tallies.cu`) + `make faial-drf` (`2/2` `.cu` files, CI `faial-drf`).
- [x] Wire `cudarc` dynamic-loading driver/NVRTC FFI + SHA-256 `PtxDiskCache` behind `--features cuda` (pinning `NVRTC_HARDENED_FLAGS`).
- [ ] Pass live-GPU bitwise parity (`0` mismatches) + `compute-sanitizer` on NVIDIA hardware.

---

## Track 6 — `MC-6`: Tier 2 Superphénix 9-State Campaign & Roofline

- [x] Offline builder prep: `TIER2_SPX_SPECS`, `SpxWoodcockPinZone` (`HexLattice`), and `build_tier2_spx_model_with_tables` (`7` hom + `2` het, plug-in ready for external `JEFF-3.3` tables, smoke-tested offline).
- [ ] Run `7` hom + `2` het Superphénix states vs VPS OpenMC CE (`|Delta rho| <= 2–4 pcm` hom, `<= 5 pcm` het, pin RMS `<= 0.5%`).
- [ ] Characterize `sm_120` (+ `H100`/`L4`) with `ncu` roofline, Woodcock rejection fraction, bank scaling `10^5–10^8`, and energy-sorting ablation.

---

## Track 7 — `MC-7`: Dual-Oracle Promotion, Tier 3 Fusion & Paper 3 (`1.0.0-rc`)

- [x] Offline Tier 3 fusion physics prep: MF=6 coupled energy-angle scattering (`KalbachMannParams` + `ContinuumAngleBin`) and `Li-6`/`Li-7` `TritiumBreedingTally` + `NuclearHeatingTally` (`crates/atome-mc-transport/src/{collision,fusion}.rs`).

- [ ] Run dual-oracle mode in `atome-results` (`N >= 3` consecutive releases, divergence `<= 2 sigma`).
- [ ] Validate pin form-factor parity and enable `--oracle atome-mc` per validated domain.
- [ ] Validate Tier 3 fusion (`JEFF-4.0`, `|Delta TBR| <= 0.002`, nuclear heating `<= 0.5%`).
- [ ] Fill Paper 3 tables, finalize `cargo package`, archive SWHID, tag `1.0.0`.

---

## Track 8 — `MC-8`: Post-`1.0` Extensions

- [ ] On-device CRAM-16 MC depletion, DAGMC ray tracing, photon/electron transport, multi-GPU scaling, on-the-fly Doppler broadening.

---

## Parallel-Work Synchronization Matrix

| Parallel Repo | Does It Block Offline Work? | Next Hand-off Point |
| :--- | :---: | :--- |
| `atome-core` | **No** | `MC-1b`: reuse `0.1.0` contracts (`C2`, `C16`, `C17`/`C23`, `C19`, `C30`) after crates.io publish |
| `atome-nuclear` | **No** | `MC-5`: mirror `CheckedLaunch` / `opgraph` / `NVRTC_FLAGS.md` patterns (zero solver coupling) |
| `atome-ndgen` | **No** | `MC-2`: external `8`-nuclide `JEFF-3.3` Schema `3.0.0-ce` bundle + ACE cross-validation |
| `atome-results` | **No** | `MC-4` / `MC-7`: Tier 1 `JEFF-3.3` fixtures, dual-oracle dashboard, `--oracle` promotion |
