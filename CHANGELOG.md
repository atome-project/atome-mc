# Changelog (`atome-mc`)

All notable changes to `atome-mc` are documented here. Release numbering follows the milestone map in [`doc/ROADMAP.md`](doc/ROADMAP.md).

## [0.2.0] - 2026-12-31

### Performance & Hygiene (2026-12-31)
- **CPU Pass 3 (Apple M2 PMU):** Eliminated write-allocate RFO and dTLB thrashing in host staging (`bank_push` `2.31×`, `bank_compact` `1.68×`, dTLB MPKI `-98.6%` to `0.38`, MemSpec `0.2 MPMI`, `4.41 IPC`, `0.9%` TMA Disc).
- **L4 `sm_89` Pass 2 GPU cert:** `0`-spill compilation, `0`-hazard `compute-sanitizer` (memcheck/racecheck/synccheck/initcheck), and Faial DRF verification across physics-agnostic MC kernels.
- **Error, logging & documentation hygiene:** Decoded CUDA kernel status with enriched diagnostics, routed script errors to stderr, and added crate-root doc-tests (`atome-mc-kernel` stays frozen at `0.1.0`).

### Changed
- Bumped `atome-mc`, `atome-mc-adapter`, and `atome-mc-cuda` to `0.2.0`
  (`atome-mc-kernel` stays frozen at `0.1.0` with zero modifications to its
  source, `Cargo.toml`, `rocq/`, `verif/`, or `why3find.proofs/`).
- **Domain boundary split across `atome-mc`, `atome-nuclear`, and `atome-astro`:**
  - `atome-mc` now holds **100% physics-agnostic verified Monte Carlo**
    crates only (`atome-mc-kernel`, `atome-mc-adapter`, and pure-Rust
    `atome-mc-cuda`: `ParticleBank`, `CheckedLaunch`/`Registry`, dynamic
    `cudarc` driver/PTX cache, canonical 256-lane `reduce`, `compact_queue.cu`,
    and `reduce_tallies.cu`), eliminating `libhdf5` and nuclear domain
    coupling from `atome-mc` (`19/19` real-code symbolic Kani harnesses:
    `kernel 11/11 + adapter 3/3 + cuda 5/5`; `185/185` Creusot `.coma`;
    `156` `Qed.` / `84/84` Rocq theorems; `407` C++20 emulation checks +
    `3/3` `ExprDag` + `8/8` `100%` mutation-kill; `31`-row `BRIDGE-MAP.md`).
  - Moved nuclear & fusion CE Monte Carlo crates (`data`, `transport`,
    nuclear GPU queues/parity & 4 `.cu` kernels, ICSBEP & Superphénix
    9-state CLI decks, `11` nuclear Kani harnesses, and full 6-kernel
    `opgraph` suite) into `atome-nuclear/crates/atome-continuous-mc`.
  - Wired sibling `atome-astro` (`crates/atome-astro-rt`) to reuse both
    `atome-mc-kernel` and pure-Rust `atome-mc-cuda`.

### Added (Full local verification closure, Layer 3 ExprDag/Faial & Phases 2–4 offline prep — 2026-12-26)
- **Layer 2 Creusot 100% proved & CI-enabled (`atome-mc-kernel`):**
  - Closed all `22` remaining unproved files with zero `extern_spec!` and
    `0/0` `#[trusted]` (matching the `atome-core`/`atome-nuclear`
    `#[cfg(not(creusot))]` IEEE-754 leaf pattern): **`185/185` `.coma` files
    proved & replayed (`100%`, `0` unproved; `185/189` on disk** with `4`
    derived `AssertEq` closures), transparently reporting **`99` non-derive
    algorithmic `.coma` files** and **`83` contracted non-derive functions**
    (`181` contract attributes + `4` `Invariant` impls), **`0/0` Creusot
    frontend warnings locked**, and live CI `creusot-replay`
    (`ghcr.io/atome-project/creusot-why3:0.16`) wired into `ci-gate`.
- **Layer 2 Kani real-code symbolic expansion (`29/29` across all 5 library crates):**
  - Deleted concrete-only `check_compact_apply_concrete` and replaced all `5`
    toy control-flow models with direct production-code symbolic `kani::any()`
    calls across all `5` library crates: `atome-mc-kernel` (`11/11`),
    `atome-mc-adapter` (`3/3`), `atome-mc-data` (`4/4`),
    `atome-mc-transport` (`5/5`), and `atome-mc-cuda` (`6/6`), verified via
    `make kani` and CI `layer2`.
- **Layer 3 `opgraph` symbolic `ExprDag` + `100%` mutation-kill + Faial DRF:**
  - Ported non-reassociating `19`-opcode `opgraph::Real64` (`opgraph/cpp/expr_dag.h`,
    `opgraph/cpp/opgraph_harness.cpp`, `opgraph/src/lib.rs`,
    `opgraph/tests/opgraph_equiv.rs`) verifying exact canonical DAG,
    branch-trace, metadata, and CTA-permutation equivalence across all `6/6`
    live `.cu` kernels plus **`16/16` (`100%`) mutation-kill** (`4`
    foundational ExprDag + `2` live-kernel mutations per `.cu` file) while
    preserving `4,242` C++20 host emulation checks (`40+40` CTA schedules).
  - Added `scripts/check_faial_drf.sh`, `make faial-drf`, and CI `faial-drf`
    (`ghcr.io/atome-project/cuda-verify:latest`) wired into `ci-gate`.
- **Offline Phases 2–4 prep (`MC-5`/`MC-6`/`MC-7`):**
  - `atome-mc-cuda::driver`: dynamic `cudarc` (`0.19.10`, `dynamic-loading`)
    driver/NVRTC FFI behind `--features cuda`, `GpuArch`/`GpuDeviceInfo`, and
    SHA-256 `PtxDiskCache` unconditionally pinning `NVRTC_HARDENED_FLAGS`
    (`--std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true`),
    zero warnings on macOS without a GPU.
  - `atome-mc-cli::decks`: Tier 2 Superphénix 9-state offline builder
    (`TIER2_SPX_SPECS`, `7` hom + `2` het hybrid macro-surface +
    `HexLattice` `SpxWoodcockPinZone`, `build_tier2_spx_model_with_tables`
    ready for external `JEFF-3.3` tables).
  - `atome-mc-transport::{collision,fusion}`: Tier 3 Fusion MF=6 coupled
    energy-angle scattering (`KalbachMannParams` exact overflow-free inverse
    CDF + `ContinuumAngleBin` tabular sampler) and `Li-6`/`Li-7`
    `TritiumBreedingTally` + `NuclearHeatingTally` (exact SI `eV -> J` +
    Wilks 95/95).
  - Astrophysics & cosmology radiative-transfer consumer separated cleanly
    into sibling repository `atome-astro` (keeping `atome-mc` focused on
    Paper 3 nuclear/fusion transport).

### Added (Wave 1 & Wave 2 offline proofs, CE physics, ACE ingestion & Creusot sweep — 2026-12-26)
- **Layer 1 Rocq (`156` `Qed.`, `84/84` audited theorems, `0` `Admitted`, `0` custom axioms):**
  - Discharged all `4` remaining offline `BRIDGE-MAP.md` obligations (`21/21`
    Layer 1 rows now have proved theorems; `MC-WILKS-1`'s continuous
    measure-theoretic IID coverage remains transparently noted as post-MVP):
    - `MC-PRNG-2` (`L1_MC_Prng.v`, `35` `Qed.`): `splitmix64_full_period`
      (exact period `2^64`, pure `ZArith`, closed).
    - `MC-EST-3` (`L1_MC_Estimators.v`, `18` `Qed.`):
      `surface_current_consistent` (exact `capture + surface_current == 1`,
      `signed_crossing_cancel`, pure `QArith`, closed).
    - `MC-XS-3` (`L1_MC_XsSearch.v`, `28` `Qed.`): `interp_error_bound`
      (Flocq `binary64` `error_N_FLT` / `FLT_format_plus_small` with explicit
      finiteness/no-overflow hypotheses, stdlib-classical only).
    - `MC-RED-2` (`L1_MC_Reduction.v`, `26` `Qed.`): `two_pass_error_bound`
      (Flocq `binary64` Pass 1 + Pass 2 `gamma_u` / `higham_gamma` bounds +
      `two_pass_f64_cta_perm_independent`, stdlib-classical only).
  - `make check-assumptions` passes `84/84` (`72` closed + `12` Flocq
    stdlib-classical, `0` custom axioms); `make check-rocq-switch` `24/24`
    locally (`10/10` CI).
- **Layer 2 Creusot proof & contract sweep (`atome-mc-kernel`):**
  - Proved `.coma` files rose from `145/188` (`77.1%`) to **`176/198`
    (`88.9%`)**, cutting unproved files from `43` to **`22`** (all `22`
    strictly on the honest `f64` extern-function boundary), backed by `194`
    replayed `.json` sessions in `why3find.proofs/` (`28` stale orphan
    sessions pruned; `4` trivial 0-VC `Eq` markers require no `.json`).
  - Proved user-written contracts expanded from `19` to **`70`** (`67`
    attributes [`3` `#[requires]`, `43` `#[ensures]`, `21` `#[invariant]`]
    + `3` `Invariant` type invariants, `0/0` `#[trusted]`): `compact.rs`
    100% proved (`MC-COMP-4`), `rng.rs` `StreamAllocator` `Invariant` +
    `#[logic]` `stream_ranges_disjoint` (`MC-PRNG-5`), `estimator.rs`
    `TallyStore` `Invariant` + `register`/`score`/`score_mut` (`MC-EST-4`),
    `geometry.rs` `HexLattice` `Invariant` + `pin_count`/`cell_id`/axial
    bijections + `Cell::contains_at_depth` (`MC-GEO-1`), `tracking.rs`
    `CsTracker::distance_to_boundary`/`advance` (`MC-GEO-2`), `woodcock.rs`
    `Majorant::at`/`from_tables`/`DeltaTracker::new` (`MC-WOOD-5`),
    `search.rs` `GridSearch::interpolate`, `error.rs` 100% proved, and
    `count_to_f64`.
  - **Upgrade #2 (2026-12-26):** Closed 100% of Creusot proofs
    (**`183/183` proved, `0` unproved**; `183/187` `.coma` files on disk
    with `4` derived `AssertEq` closures), added the Creusot-proved
    `ValidatedGrid<'a>` witness in `search.rs`, proved
    `TallyStore::with_capacity`, and tightened
    `scripts/check_creusot_warnings.sh` lock to **`0/0`**. Kani suite
    stands at **`28/28`** harnesses (`10` kernel + `5` transport + `6`
    cuda + `4` data + `3` adapter).
- **Offline `MC-2` independent ACE ingestion & URR helper (`atome-mc-data`):**
  - Implemented `AsciiAceReader` (legacy 1.0 & modern `2.0.0`/`2.0.1` ASCII
    Type-1 CE neutron ACE, checked `NXS`/`JXS`/`XSS` offsets, non-overlapping
    block tracking, `IE`/`NE` partial-grid zero-padding, fail-closed on all
    unsupported blocks/MTR channels) and `PathCrossValidator` (`MT 1/2/18/102`
    overlap union-grid comparison).
  - Added SHA-256-sealed offline fixtures `u238_300k.ace` (cross-validated
    against `tests/fixtures/ce/bundle.h5`: `2,155` points,
    `max_rel_diff = 9.96e-10 < 1e-8`) and `fe56_300k.ace` (modern `2.0.1`,
    threshold `IE = 4`); `cargo mutants` on `ace.rs` achieved **`98.4%`**
    kill rate (`241/245` viable mutants caught).
  - Added `ProbabilityTable::validate`/`sample_band` and
    `TemperatureTable::sample_urr_total_xs` in `schema.rs`.
- **Offline `MC-3` CE collision physics & multi-region Woodcock delta-tracking (`atome-mc-transport`):**
  - Implemented exact MF=4 two-body elastic kinematics (`elastic_two_body_scatter`,
    isotropic/tabular/Legendre CM cosines, pole-safe `rotate_direction`),
    discrete inelastic level scattering (`inelastic_discrete_scatter`),
    exact 4-draw MF=5 Watt fission spectra (`sample_watt_spectrum`, U-235 &
    Pu-239 constants) and tabular CDF sampling (`sample_tabular_cdf`), and
    URR band sampling (`sample_urr_total_xs`, `lookup_urr_total_xs`
    delegating to `ProbabilityTable::validate`/`sample_band` with overlap
    rejection).
  - Implemented `RegionMap` (`slab_x_regions`, `concentric_spheres`),
    `MultiRegionTotalXs`, `MAX_DELTA_STEPS`, and `CpuTransport` Woodcock
    delta-tracking drivers (`run_delta_history`,
    `run_delta_history_with_fission`, `run_delta_batch`,
    `run_delta_fixed_source`) with `tests/delta_tracking.rs` (`4/4` PASS).
- **Offline `MC-4` Tier 1 ICSBEP builders & CLI demos (`atome-mc-cli`):**
  - Added typed `DeckSpec`, `Tier1GeometrySpec`, `TIER1_SPECS` for all `4`
    Tier 1 benchmarks (`icbep-jezebel`, `icbep-godiva`, `icbep-flattop`,
    `icbep-zppr`), `build_tier1_sphere_model` (offline toy baseline), and
    `build_tier1_sphere_model_with_tables` (ready for external `JEFF-3.3`
    bundles), plus `demo delta` (`0.28 sigma` analog parity) and
    `demo jezebel` (`[toy-xs offline baseline]`).
  - Workspace tests reached **`248` passed** (`206` unit/integration + `42`
    doc-tests, `0` failed), preserving exact bit-identity on `demo slab`
    (`0.082050` / `0.916564`) and `demo eigenvalue` (`1.887775 ± 0.003389`).

### Performance & Memory (Pass 3/4 CPU & CUDA — 2026-12-25)
- **CPU kernel, data & transport (`atome-mc-{kernel,adapter,data,transport}`):**
  100% bit-identical (`0` `unsafe`, `0` `#[trusted]`, `0` new external deps;
  `cargo bench -p atome-mc-transport --bench mc_cpu_bench`, ARM64 release):
  - Hot primitives: `SplitMix64::next_word` **2.63×** (`3.281 -> 1.247 ms`),
    `next_f64` **1.76×**; branchless `GridSearch::bracket` **2.18×**
    (`31.016 -> 14.217 ms`), `bracket+interp` **2.25×**; `HexLattice::locate`
    **1.58×**, `distance_to_cell_boundary` **2.16×**; `TableLookup::macro_xs`
    **1.96×**, monotonic `macro_xs_on_grid` **9.24×**
    (`22.710 -> 2.458 ms`), `xs::union_grid` **6.00×** (`7.237 -> 1.206 ms`).
  - End-to-end transport & peak memory (`/usr/bin/time -l`): `demo slab`
    (`100k` hist) **2.55×** (`11.124 -> 4.358 ms`, **-53.9%** instructions,
    **-46.3%** cycles); `demo eigenvalue` (`4×10k`) **2.24×**
    (`15.712 -> 7.030 ms`, **-27.8%** max RSS `6.242 -> 4.506 MB`,
    **-31.3%** peak footprint `5.440 -> 3.736 MB`, **-48.0%** instructions)
    via split-borrow zero-alloc scoring, reusable `BatchScratch`, and a
    bit-exact `O(1)` unit-weight resampling fast path.
  - Memory & verification hygiene: `Hdf5BundleReader::open` now uses
    `O(64 KiB)` streaming SHA-256 verification (with streaming mismatch test
    hardening catching `2/2` `verify_file_streaming` mutants) and direct
    rank-checked `read_raw()`; `Compactor::apply` preallocates exact
    capacity (`16 -> 1` alloc/call); compile-time `HALF_SQRT_3` tightened
    `scripts/check_creusot_warnings.sh` from `71/71` to `70/70`.
- **CUDA host runtime & `.cu` kernels (`atome-mc-cuda`, `opgraph`):**
  100% bit-exact (`0` ULP diff across all digests & tally bits, `0` `unsafe`,
  `0` new external deps):
  - Host benchmarks (`cargo bench -p atome-mc-cuda --bench mc_cuda_bench`):
    `ParticleBank` `96 B/neutron` (`<= 128 B/n` budget), `push`
    **1.18× / 1.10×**, `compact_into` **3.32× / 2.06×** (`65,536` / `262,144`
    lanes); `EventEngine` (`100k` hist) **1.60×–1.64×**
    (`37.87–39.19 -> 23.66–23.86 ms`) with **-40.7% to -42.9%** peak RSS
    (`18.56–18.71 -> 10.68–11.09 MB`) via reusable swapped `EventScratch`
    buffers; zero-alloc `canonical_reduce_f64` **1.57×** (`17.14 GB/s`),
    `reduce_tallies` **1.60×** (`17.38 GB/s`).
  - C++20 `.cu` kernel emulation (`--bench`, `n = 65,536`,
    `-O2 -ffp-contract=off`): `xs_lookup.cu` **1.30×**, `advance_track.cu`
    **1.07×**, `surface_cross.cu` **1.85×**, `collision.cu` **1.12×**;
    bank-conflict-free padded Blelloch + `#ifdef __CUDACC__` single-barrier
    warp-ballot scan in `compact_queue.cu`; coalesced two-pass SMEM
    reduction in `reduce_tallies.cu` (`479/479` emulation checks, `40+40`
    CTA schedules, multi-chunk `66,000`-lane Pass 2 parity); renamed
    `opgraph/cpp/cuda_host_shim.hpp` -> `opgraph/cpp/cuda_host_shim.h`.

### Changed (CI, scripts, `.gitignore`, and governance docs audit — 2026-12-25)
- **`.gitignore`:** Added `mutants.out/`, `mutants.out.old/`, and
  `opgraph/cpp/build/` + `opgraph/**/*.o` host emulation artifacts.
- **`.github/workflows/ci.yml`:**
  - Installed native HDF5 + `pkg-config` (`libhdf5-dev pkg-config` on
    Ubuntu, `brew install hdf5 pkg-config` on macOS) across
    `fast-checks`, `layer2`, and `msrv` so `hdf5-metno` builds cleanly.
  - Upgraded `rocq-replay` to run live verification inside
    `ghcr.io/atome-project/rocq:9.3.1` (`make check-rocq-switch`,
    `make rocq`, `make check-axioms-strict`, `make check-assumptions`,
    `make check-bridge-map`, fail-closed with `ATOME_REQUIRE_ROCQ=1`).
  - Added `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
    and `./scripts/check_status_claims.sh` to `fast-checks`; scoped
    `CARGO_ENCODED_RUSTFLAGS` cleanly to `fast-checks` and
    `windows-check`.
  - Upgraded `opgraph` job and `make opgraph` to install `clang++` and
    compile/run all `6/6` `.cu` kernels + the `479`-check C++20 host
    emulation & `40+40`-CTA-schedule suite (`ATOME_REQUIRE_CXX=1`).
  - Updated `layer2` Kani step (`kernel 8 + transport 1 = 9/9`) and
    documented the optional `creusot-replay` container job template
    (local-only until the remaining `43` unproved Creusot files close).
  - Scoped `windows-check` honestly to pure-Rust crates
    (`atome-mc-kernel`, `atome-mc-adapter`), documenting that the
    HDF5-linked crates run with native `libhdf5` on Ubuntu and macOS.
- **Scripts & `Makefile`:**
  - Added `make doc-check` and wired it into `make check-all`.
  - Updated `scripts/check_rocq_switch.sh` to always enforce the `10/10`
    mandatory base packages (matching `ghcr.io/atome-project/rocq:9.3.1`)
    and automatically verify the `14` optional `mathcomp-analysis`
    packages (`24/24` locally) when installed or when
    `ATOME_REQUIRE_MATHCOMP_ANALYSIS=1` is set; eliminated a `pipefail`
    + `grep -q` `SIGPIPE` race in `check_rocq_switch.sh`,
    `check_rocq_assumptions.sh`, `check_rust_style.sh`, and `weekly.yml`.
  - Tightened `scripts/check_creusot_warnings.sh` lock from `total=74`
    to `total=70` / `extern=70` (zero Cargo manifest warnings).
  - Extended `scripts/check_status_claims.sh` to drift-lock `Qed.`
    (`96`), audited theorem (`54`), and Kani (`9/9`) counts across
    `doc/TESTING-AND-PROMOTION.md`, `doc/TODO.md`, `doc/TCB-BOUNDARIES.md`,
    and `rocq/README.md`.
- **Documentation sync & polish:** Synchronized `README.md`,
  `rocq/README.md`, `scripts/README.md`, `doc/OVERVIEW.md`,
  `doc/ARCHITECTURE-GUIDE.md`, `doc/TESTING-AND-PROMOTION.md`,
  `doc/TCB-BOUNDARIES.md`, `doc/TODO.md`, `doc/PROOF-LAYERS.md`,
  `doc/BRIDGE-MAP.md`, `doc/ROADMAP.md`, and `doc/PROBLEM.md` to live
  verified counts (`96` `Qed.`, `54/54` theorems closed, `9/9` Kani,
  `145/188` Creusot `.coma` files proved (`43` unproved), `6` member crates + facade) with zero broken
  local markdown links.

### Added (Kani harness expansion - 2026-12-25)
- Two new bounded Kani harnesses, **7/7 -> 9/9 verified** (`make
  kani`: kernel 8/8 + transport 1/1, 0 failures):
  `check_delta_step_decisions` (Woodcock step event accounting in a
  caller-bounded loop; real `DeltaTracker::new` getter zeros;
  0.3 s) and `check_compact_apply_concrete` (real `plan` + `apply`
  on four concrete flag tables: kept-subsequence element-wise
  agreement, determinism, three plain-message corrupt-plan
  fail-closed checks; 43.5 s).
- Measured non-convergence recorded in the harness module doc: a
  real-code `TallyStore::register` harness on symbolic keys does not
  converge in CBMC within 270 s (iterator `position` closure chain),
  and `apply`'s `format!` error paths do not converge — estimator
  and format!-path checks stay with unit tests, Rocq, and Creusot.

### Added (Layer-1 proof mass expansion - 2026-12-25)
- Rocq Layer 1: **43 -> 96 Qeds across all 7 theory files**; every
  `.v` now has code-position Qeds (`check_rocq_axioms.sh --strict`
  green and wired into `make check-all`). Print Assumptions audit
  extended 14 -> **54 headline theorems, all closed under the global
  context** (zero axioms).
- `L1_MC_Estimators.v` (7 Qeds): finite slab model; MC-EST-1/2
  estimator unbiasedness (`track_length_unbiased`,
  `collision_unbiased`), `geom_identity`, `total_probability`,
  reflection witnesses (p=1/2, N=4 -> 15/16).
- `L1_MC_Woodcock.v` (20 Qeds): finite delta-tracking model;
  MC-WOOD-1..4 (`woodcock_unbiased`, `rejection_correct`,
  `virtual_fraction_bound`, `majorant_construction_sound` +
  nonlinear counterexample), two-region slab witness (both
  expectations 55/64).
- `L1_MC_Wilks.v` (17 new Qeds): power monotonicity in the exponent
  (`wilks_power_bound_general`: all n >= 59), finite weighted
  probability model, MC-WILKS-2 Bonferroni union bound
  (`wilks_bonferroni_union` + budget form) with reflection witnesses.
- `L1_MC_Reduction.v` (9 Qeds): MC-RED-1 two-pass arrival
  invariance (`two_pass_cta_arrival_independent`, exact arithmetic)
  with the spec's [1;2;3;4;5] block-size-2 witness (result 15),
  proved by reflection and via the theorem.
- mathcomp-analysis 1.20.0 installed in the locked `atome-rocq`
  switch; switch lock regenerated, tracked packages 10 -> 24
  (all verified). Measure-theoretic generalizations remain post-MVP
  development work (library prerequisite now met).
- Proof engineering findings recorded in file headers: nsatz uses
  Qeq hypotheses (inductive steps need no rewrite chains); Qle goals
  need manual QArith order-lemma chains; setoid rewriting works in
  Qle goals (Qle_comp).


### Added (MC-1b contract expansion + eq__refines resolution - 2026-12-25)
- Mutation testing adopted: cargo-mutants v27.1.0 installed; baseline
  on `atome-mc-data` 156 mutants → **125 caught / 11 missed / 20
  unviable** after adding `clamp_absorption` boundary tests (was
  119/17/20). Results and known survivors recorded in
  `doc/TESTING-AND-PROMOTION.md`; cross-repo path-dependency workaround
  documented there.
- +8 proved Creusot `ensures` beyond rng.rs: `TallyKey::new` field-echo,
  f64 getter pattern (`Sphere::radius`, `Cylinder::radius`,
  `HexLattice::pitch`/`rings` — f64 projections prove fine in ensures),
  and `DeltaTracker` counters. Kernel user-written proved contracts:
  2 → 19. Finding recorded: f64 *validator* Ok-path ensures compile but
  cannot prove (extern `is_finite` preconditions); f64 *getter* ensures
  prove.
- eq__refines class resolved per the atome-core org pattern:
  `PartialEq`/`Eq` derives gated out under `cfg(creusot)` for the 9
  keep-types that creusot code never compares (`#[cfg_attr(not(creusot),
  derive(PartialEq, Eq))]`, mirroring atome-core `cutout.rs`/`error.rs`).
  Full prove census: **52 → 43 unproved files**. The estimator trio
  (`TallyId`/`TallyKey`/`EstimatorKind`) keeps PartialEq — load-bearing
  for `TallyStore::position` equality scans.
- `scripts/check_status_claims.sh` + `make check-status-claims` (wired
  into `check-all`): drift lock verifying doc status claims (Qed total,
  Kani N/N, bridge rows, coverage floor) against live-measured values.
  Caught its first real drift (CHANGELOG Kani phrasing) on day one.

### Added (MC-2 HDF5 bundle reader - 2026-12-25)
- `atome-mc-data::bundle`: SHA-256-sealed Schema 3.0.0-ce HDF5 reader
  implemented against the real `atome-ndgen build-ce` producer layout
  (the module doc spec pre-dated the producer and was corrected to the
  producer authority). Fail-closed: sidecar digest, schema-version
  check, known-member allowlists under `/nuclides`, xs/mt_list set
  equality, validating `TemperatureTable::new` reuse, ZAI→name mapping
  (full element table). 6 tests incl. an independent fixture
  (`tests/fixtures/ce/`, U-238 at 300/900 K, 1312-point union grid,
  generated via `atome-ndgen build-ce` from the ndgen fixture tape).
- Dependencies activated: `hdf5-metno 0.15` (safe API, verified against
  system HDF5 2.3.0; `hdf5 0.8` cannot locate Homebrew HDF5 2.x) and
  `sha2 0.10`. `deny.toml`: ISC allowlisted per the file's own
  MC-2 note (libloading, build-only transitive dep of hdf5-metno-sys;
  permissive, OSI-approved, MIT-equivalent) — flagged for owner review.
- ACE reader (`ace.rs`) and the 8-nuclide cross-validation gate remain
  open MC-2 work.

### Added (MC-1b first Creusot contracts + warning lock - 2026-12-25)
- New `scripts/check_coverage_floor.sh` + `make check-coverage`:
  one-sided line-coverage floor lock, measured 85.94% workspace TOTAL
  (76.51% regions, 89.01% functions) on 2026-12-25; fails only on
  regression below the floor.
- rng.rs: 9 Creusot `ensures` landed and **proved** (zero regressions,
  module unproved count held at baseline): StreamRange getters
  (batch/history/base/stride), `SplitMix64::counter`, `from_state`
  (counter == 0), and `Result`-path match-ensures on
  `StreamAllocator::new` (Ok preserves layout), `allocate` (Ok echoes
  batch/history/stride), `from_range` (Ok counter == 0).
- New `scripts/check_creusot_warnings.sh`: locks the Creusot frontend
  warning census (total + extern-fn classes); drift in either direction
  fails until a reviewed lock update. Wired into `make check-all` as
  `check-creusot-warnings`.
- Prove census recorded in `doc/PROOF-LAYERS.md`: 52 unproved files of
  211 (~159 fully proved with zero contracts; 212 proofs stored);
  failure classes documented (derive refines, extern machinery,
  residual bounds/overflow).

### Added (MC-1b Creusot infrastructure + adapter move - 2026-12-25)
- New crate `atome-mc-adapter`: the f64->int quantization boundary
  (hex `locate`/`cube_round`/`distance_to_cell_boundary`,
  `LatticeQuery`, `LatticeTracker`, `LatticeStep`; ~500 lines + 9
  tests) moved out of the Creusot-verified kernel (org pattern:
  atome-core `atome-mesh` <-> `atome-kernel`). Creusot frontend now
  compiles the kernel with **0 errors** (error journey 74 -> 0).
- `cargo creusot init` done: `why3find.json` created; prover list
  fixed (cvc4 wrong-architecture binary and missing colibri2 removed;
  alt-ergo/z3/cvc5 retained); why3 prover definitions detected into
  the Creusot why3 config. Fast frontend gate:
  `cargo creusot -p atome-mc-kernel --dry-run-why3find` (exit 0).
- Creusot warning triage: 118 -> 77. Spurious expansion artifacts
  (`missing_docs` at derive sites, `dead_code` on accessor-read
  fields) scoped-allowed with reasons under `cfg(creusot)` only;
  remaining warnings are extern-fn-no-contract markers (creusot-std
  0.16 boundary) documented in `doc/PROOF-LAYERS.md`.
- woodcock.rs: `slice::windows` -> index loop (no `IteratorSpec`
  under Creusot); `&dyn TotalXs` -> `&impl TotalXs` (dyn forbidden).
- Doc catch-up pass: BRIDGE-MAP/PROOF-LAYERS/README/TESTING/TODO/
  ROADMAP statuses synchronized with the proved/verified state;
  adapter + kernel module headers updated for the moved items.

### Added (MC-1b Kani harness suite - 2026-12-25)
- All 7 TODO Track 1 Kani harnesses landed and verified (7/7 total;
  `make kani`: kernel 6/6 + transport 1/1, 0 failures):
  `check_stream_allocator_disjoint`, `check_track_loop_terminates`,
  `check_hex_bijection_roundtrip`, `check_compact_symbolic_flags`,
  `check_bracket_symbolic_grid`, `check_cell_eval_terminates`,
  `check_eigenvalue_cycle_terminates`.
- Real-code harnesses: `check_hex_bijection_roundtrip` (fully
  symbolic integer bijection, both directions) and
  `check_compact_symbolic_flags` (real `Compactor::plan`, fully
  symbolic flags); the rest are documented control-flow models with
  reachability covers (`kani::cover!`).
- New `crates/atome-mc-transport/src/kani_harnesses.rs` with
  `#[cfg(kani)]` wiring; `make kani` now covers both crates.
- Solver-scope notes recorded in harness docs: derived `Vec`
  PartialEq and `apply` under symbolic flags do not converge in
  CBMC; those sides stay with unit tests / Rocq / Creusot.
  `geometry.rs` hex conversion helpers widened to `pub(crate)` for
  harness access.

### Added (MC-3 Layer-1 MVP proof slice — 2026-12-25)
- **Rocq proofs landed for the implemented code** (user-selected scope:
  MVP slice + timeboxed hard-theorem attempt). 43 `Qed.`, zero
  `Admitted`, zero axioms — `scripts/check_rocq_assumptions.sh` now
  implements the fail-closed `Print Assumptions` audit (14 headline
  theorems, all "Closed under the global context").
- `rocq/theories/L1_MC_Compaction.v`: scan/offsets/gather definitions
  with `prefix_sum_correct`, `stable_gather_exact`,
  `compaction_deterministic` (MC-COMP-1..3) + reflection witnesses.
- `rocq/theories/L1_MC_Prng.v`: `mix64`/`splitmix64_step` bijection over
  Z/2^64Z (bit-level xor-shift injectivity + odd-multiplier
  invertibility via Bezout/Gauss), `stream_range_disjoint`,
  `stream_word_disjoint`, `stream_deterministic` (MC-PRNG-1/3/4) +
  canonical SplitMix64 vectors and the allocated-offset witness.
- `rocq/theories/L1_MC_XsSearch.v`: binary-search `bracket` model over
  Q with `bracket_correct`, `bracket_unique`, `bracket_tie_rule`
  (MC-XS-1/2) + the spec's [1;2;4;8] grid witnesses.
- `rocq/theories/L1_MC_Wilks.v`: Wilks 95/95 sample-size arithmetic
  ((95/100)^59 <= 1/20) by reflection. Coverage theorem remains
  post-MVP (no probability library in the locked switch).
- Witnesses use `vm_compute` reflection: the locked switch builds Rocq
  without the native compiler, so `native_compute` falls back to
  `vm_compute` (documented in each file header).
- Woodcock/estimator unbiasedness: timeboxed attempt concluded honest
  post-MVP (measure-theoretic probability unavailable in the locked
  switch); status headers updated in their spec files.


### Added (quality pass — 2026-12-24)
- **`thiserror = "2"` activated for `atome-mc-data` only** (first external
  dependency; resolved from the shared cargo cache). Collision-checked
  against Creusot/Rocq before activating: thiserror's derive proc-macro is
  incompatible with Creusot (creusot-rs/creusot#454), so it was added only
  to the crate with **no** Creusot obligations and no default-member status.
  `atome-mc-kernel` (creusot default-member) and `atome-mc-transport`
  (documented Creusot obligations + BRIDGE-MAP MC-WILKS-3) keep manual
  `Display` impls; `transport/src/error.rs` documents the two MC-1b
  reconciliation options. Rocq proofs are unaffected (Layer-1 theorems map
  to artifacts by file path). Matches the org two-tier pattern
  (atome-core/atome-nuclear: manual impls in verified kernel crates,
  thiserror in non-verified crates). `deny.toml` allow-list extended with
  Apache-2.0 (thiserror is MIT OR Apache-2.0) and Unicode-3.0
  (unicode-ident, transitive via thiserror → syn → proc-macro2, is
  "(MIT OR Apache-2.0) AND Unicode-3.0").
- **`#![deny(clippy::indexing_slicing)]` in `atome-mc-kernel`** (MC-1 plan
  obligation + sibling discipline, cf. atome-core `simd_lane`): 11 non-test
  indexing sites now carry scoped allows citing their bounding invariants;
  test mods carry a uniform scoped allow.
- **Doc-drift repair:** crate READMEs (kernel/data/transport/cli) status
  sections rewritten to the implemented state; stale module docs fixed
  (`Surface` trait, `HexLattice` multi-cell note, "Planned contents" →
  "Contents"); `toward-mc.md` header status updated; `doc/TODO.md`
  next-steps repointed (Track 0 complete).
- **4 new doctests** (sibling `# Examples` discipline): `LatticeTracker::
  advance`, `union_grid`, `wilks_upper_bound`, `shannon_entropy`.
- **Wilks delegation note** in `tally.rs`: delegate to Creusot-verified
  `atome_kernel::wilks` (C20) when the dependency activates at MC-1b.

### Added (MC-1/MC-2/MC-3 pure-Rust scope — 2026-12-24 session)
- **MC-1 continuation:** `LatticeTracker` hex multi-cell advancement
  (implicit Voronoi cell boundaries, outer-boundary-wins-ties leakage,
  fail-closed axial flight) with analytic cell-walk tests;
  `Geometry::sphere` / `Geometry::hex_cell` builders with analytic
  path-length tests; `HexLattice::cell_id` dense pin ordinal encoding;
  `distance_to_cell_boundary` / `distance_to_lattice_boundary` queries.
- **MC-1a completion:** log-log interpolation (`interpolate_log_log`,
  exact on power laws) and deterministic 2,000-trial `SplitMix64`
  property tests for search (containment/adjacency/edge hits/
  monotonicity), compaction (stable gather equivalence), and majorant
  domination; surface-current scoring helper (signed net crossings).
- **MC-2 kernel/data side:** `union_grid` (sorted bit-dedup merge) and
  `TableLookup::macro_xs_on_grid` (per-nuclide interpolation on the
  union grid); toy fissile nuclide (MT 1/2/18/102, constant ν = 2.5,
  analytic `TOY_K_INF = 1.875`).
- **MC-3 CPU gold (toy data):** fission/capture collision channels
  (`P(fission) = Σ_f/Σ_t`, constant-ν floor+Bernoulli multiplicity,
  `MAX_FISSION_NU = 16` cap); `HistoryOutcome::Fission` carries the
  site position; `run_history_with_fission` (provided `run_history`
  keeps fixed-source behavior); one-group infinite-medium eigenvalue
  power iteration (`EigenvalueController`: batch `k = F/N`,
  deterministic weight-proportional bank resampling on counter-based
  streams, convergence rule, Shannon entropy, fail-closed empty bank /
  overflow / non-convergence) matching analytic `k_inf` within 5σ in
  `tests/eigenvalue.rs`; Wilks 95/95 one-sided upper tolerance bounds
  (`wilks_upper_bound`, n ≥ 59) wired into `TallySummary`;
  surface-current tallies wired into the transport loop (analytic slab
  validation); `MaterialTotalXs` Woodcock adapter + per-grid majorant
  construction (`Majorant::from_tables`, pointwise-max with the
  interpolation-monotonicity validity argument); `demo eigenvalue` CLI.
- **API changes (pre-1.0):** `CollisionPhysics::sample` takes
  `fission_nu: Option<f64>`; `HistoryLoop::run_history` is now a
  provided method over new required `run_history_with_fission`;
  `HistoryOutcome::Fission` gains a `position` field; `FissionModel`
  and `EigenvalueConfig` are sealed behind validating constructors;
  `EigenvalueController` gains `k_history`.

### Correctness hardening
- Fixed finite-cylinder ghost hits and added validating surface constructors.
- Normalized active-batch tallies per source history, separated estimator kinds, widened counters to `u64`, and stabilized variance with two-pass/Welford accumulation.
- Replaced hashed RNG derivation and seed XOR with private-state, seeded, bounded random-access ranges; added schedule-independence and exhaustion tests.
- Removed duplicate boundary ray-casts, completed absorption MT channels and data validation, aligned Schema `3.0.0-ce`, rejected zero histories, and added two runnable doctests.
- Prevented `HexLattice::locate` overflow on extreme finite coordinates, sealed lattice fields behind validating construction, and added outer-ring roundtrip coverage.
- Added a `1e-12` relative roundoff allowance for absorption versus total, with clamped absorption/fission outputs and continued rejection of substantive inconsistencies.

### Added (Skeleton Completion — 2026-12-24)
- Out-of-tree **Dune** (`3.21` / `rocq 0.11`) Rocq build (`rocq/dune-project`, `rocq/theories/dune`, `_RocqProject`, `_CoqProject`) mapped to `AtomeMc` on the shared `atome-rocq` `10/10`-package lock (`rocq/atome-rocq.opam.switch`).
- Upgraded `scripts/check_rocq_style.sh` (exact 80-col unique canonical banners, ASCII `<=`/`>=`, stray artifact guard) and `scripts/check_rocq_switch.sh` (`10`-package lock verification with scaffold guard).
- Governance & documentation parity with `atome-core` and `atome-nuclear`: `CHANGELOG.md`, `SECURITY.md`, `doc/LICENSE` (CC-BY 4.0), `doc/PROBLEM.md`, `doc/ARCHITECTURE-GUIDE.md` (vertical Mermaid diagrams), `doc/TODO.md` (`MC-1a` light-start checklist), deepened `doc/TCB-BOUNDARIES.md`, `opgraph/NVRTC_FLAGS.md`, and `.clang-format`.
- Added `#![forbid(unsafe_code)]` to `crates/atome-mc-kernel/src/lib.rs`.
- Extended `.github/workflows/ci.yml` with `hygiene`, `msrv` (`1.89.0`), and `windows-check` wired into `ci-gate`.

## [0.1.0] — 2026-12-24 (Scaffold)
- Rebuilt single-crate `MC-0` stub into 5-crate workspace + facade (`atome-mc`, `atome-mc-kernel`, `atome-mc-data`, `atome-mc-transport`, `atome-mc-cuda`, `atome-mc-cli`).
- Added API specs, 6 `.cu` kernel specs, 7 Rocq Layer 1 theorem specs, 36-row `doc/BRIDGE-MAP.md`, `doc/TCB-BOUNDARIES.md`, `doc/VALIDATION-THRESHOLDS.md`, and offline `make check-all`.

## Planned Release Map
- `0.2.0` (`MC-1`): Verified geometry, tracking, PRNG, search & compaction substrate (`MC-1a` pure-Rust + `MC-1b` Creusot/Kani).
- `0.3.0` (`MC-2`): Continuous-energy nuclear data (Schema `3.x-CE` + independent ACE path) & `L1_MC_XsSearch.v` / `L1_MC_Prng.v`.
- `0.4.0` (`MC-3`): CPU gold collision physics, estimators, eigenvalue & `L1_MC_{Woodcock,Estimators,Wilks}.v`.
- `0.5.0` (`MC-4`): Tier 1 ICSBEP fast qualification vs OpenMC & experiment.
- `0.6.0` (`MC-5`): Native CUDA event-based backend + `L1_MC_{Compaction,Reduction}.v` + `opgraph/` + Faial + blocking bitwise parity.
- `0.7.0` (`MC-6`): Tier 2 Superphénix 9-state campaign & roofline (`sm_120`, `H100`/`L4`).
- `0.8.0` / `1.0.0-rc` (`MC-7`): Dual-oracle promotion, Tier 3 fusion (JEFF-4.0), & Paper 3.
