# Bridge Map — theorem-to-artifact bijection

Machine-checked by `scripts/check_bridge_map.sh`: every row's artifact
paths must exist on disk, and every theorem id must be unique.

**Status (2026-12-26):** `atome-mc` is the **100% physics-agnostic verified
Monte Carlo substrate** (`atome-mc-kernel`, `atome-mc-adapter`, and
pure-Rust `atome-mc-cuda`). **All `21/21` Layer 1 Rocq rows have proved
theorems** (`156` `Qed.` across all `7` theory files, `0` `Admitted`,
`84/84` audited theorems via `make check-assumptions`: `72` closed + `12`
Flocq stdlib-classical, `0` custom axioms; `check_rocq_axioms.sh --strict`
green and enforced in CI via `ghcr.io/atome-project/rocq:9.3.1`;
`MC-WILKS-1`'s continuous measure-theoretic IID coverage remains
transparently noted as post-MVP). Layer 2: Kani **`19/19` real-code symbolic
harnesses** (`kernel 11/11 + adapter 3/3 + cuda 5/5`); Creusot frontend
green (`0` errors, `0/0` warnings locked, zero `extern_spec!`), **`185/185`
`.coma` files proved (`100%`, `0` unproved; `185/189` on disk; `99`
non-derive `.coma`, `83` contracted non-derive fns)**, `185` replayed
`.json` sessions (`0/0` `#[trusted]`, live CI `creusot-replay`). Layer 3: both core physics-agnostic `.cu` kernels
(`crates/atome-mc-cuda/kernels/compact_queue.cu`,
`crates/atome-mc-cuda/kernels/reduce_tallies.cu`) pass C++20 host emulation (`407` checks, `40+40` CTA
schedules), **`3/3` symbolic `ExprDag` equivalence + `8/8` (`100%`)
mutation-kill**, `make faial-drf` (live CI `faial-drf`), and `cudarc`
dynamic FFI (`--features cuda`).

*Domain-specific nuclear/fusion MC rows (`MC-WILKS-3` and nuclear `.cu`
kernels `xs_lookup`, `advance_track`, `surface_cross`, `collision`) moved
into `atome-nuclear/crates/atome-continuous-mc`; astrophysics & cosmology
radiative transfer lives in `atome-astro`.*

| Id | Headline theorem | Layer | Artifact(s) | Status |
| :--- | :--- | :--- | :--- | :--- |
| MC-PRNG-1 | `mix64_bijective` + `splitmix64_step_bijective` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-25 (closed) |
| MC-PRNG-2 | `splitmix64_full_period` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-26 (closed, pure `ZArith`) |
| MC-PRNG-3 | `stream_range_disjoint` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-25 (closed) |
| MC-PRNG-4 | `stream_deterministic` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-25 (closed) |
| MC-PRNG-5 | stream allocator disjointness (Creusot) | L2 | `crates/atome-mc-kernel/src/rng.rs` | Kani verified; Creusot `StreamAllocator` `Invariant` + `new`/`allocate`/`from_range`/`next_word` + `#[logic]` `stream_ranges_disjoint` proved 2026-12-26 |
| MC-XS-1 | `bracket_correct` | L1 Rocq | `rocq/theories/L1_MC_XsSearch.v` | proved 2026-12-25 (closed) |
| MC-XS-2 | `bracket_unique` + `bracket_tie_rule` | L1 Rocq | `rocq/theories/L1_MC_XsSearch.v` | proved 2026-12-25 (closed) |
| MC-XS-3 | `interp_error_bound` | L1 Rocq | `rocq/theories/L1_MC_XsSearch.v` | proved 2026-12-26 (Flocq `binary64`, stdlib-classical only) |
| MC-XS-4 | bracket search panic-freedom (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/search.rs` | Real-code symbolic Kani `GridSearch::bracket` verified; Creusot `ValidatedGrid<'a>` witness + `bracket_indices` + `bracket_ordered_u64` + `interpolate` proved 2026-12-26 |
| MC-WOOD-1 | `woodcock_unbiased` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-2 | `rejection_correct` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-3 | `virtual_fraction_bound` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-4 | `majorant_construction_sound` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-5 | majorant validity check (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/woodcock.rs` | Kani delta-step verified; Creusot `Majorant::validate_shapes` + `DeltaTracker` + ghost `Real` lemmas proved 2026-12-26 |
| MC-EST-1 | `track_length_unbiased` | L1 Rocq | `rocq/theories/L1_MC_Estimators.v` | proved 2026-12-25 (finite model, closed) |
| MC-EST-2 | `collision_unbiased` | L1 Rocq | `rocq/theories/L1_MC_Estimators.v` | proved 2026-12-25 (finite model, closed) |
| MC-EST-3 | `surface_current_consistent` | L1 Rocq | `rocq/theories/L1_MC_Estimators.v` | proved 2026-12-26 (finite model, pure `QArith`, closed) |
| MC-EST-4 | estimator weight preconditions (Creusot) | L2 | `crates/atome-mc-kernel/src/estimator.rs` | Creusot `TallyStore` `Invariant` + `register`/`score`/`score_mut` + `TallyKey::new` proved 2026-12-26 |
| MC-COMP-1 | `prefix_sum_correct` | L1 Rocq | `rocq/theories/L1_MC_Compaction.v` | proved 2026-12-25 (closed) |
| MC-COMP-2 | `stable_gather_exact` | L1 Rocq | `rocq/theories/L1_MC_Compaction.v` | proved 2026-12-25 (closed) |
| MC-COMP-3 | `compaction_deterministic` | L1 Rocq | `rocq/theories/L1_MC_Compaction.v` | proved 2026-12-25 (closed) |
| MC-COMP-4 | compaction overflow freedom (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/compact.rs` | **100% proved in Creusot** 2026-12-26 (`plan` + `apply` + `apply_indices`) + Kani verified |
| MC-RED-1 | `two_pass_cta_arrival_independent` | L1 Rocq | `rocq/theories/L1_MC_Reduction.v` | proved 2026-12-25 (exact arithmetic, closed) |
| MC-RED-2 | `two_pass_error_bound` | L1 Rocq | `rocq/theories/L1_MC_Reduction.v` | proved 2026-12-26 (Flocq `binary64`, stdlib-classical only) |
| MC-RED-3 | tally reduction DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/reduce_tallies.cu` | **Proved in `opgraph` 2026-12-26:** C++20 host emulation (`40+40` CTA schedules) + symbolic `ExprDag` (6 permuted CTA schedules) + `2/2` mutations killed + Faial DRF |
| MC-RED-4 | compaction scan DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/compact_queue.cu` | **Proved in `opgraph` 2026-12-26:** C++20 host emulation (`40+40` CTA schedules) + symbolic `ExprDag` (6 permuted CTA schedules) + `2/2` mutations killed + Faial DRF |
| MC-WILKS-1 | `wilks_one_sided_95_95_coverage` | L1 Rocq | `rocq/theories/L1_MC_Wilks.v` | arithmetic core (`n = 59`) + power monotonicity (`all n >= 59`) proved 2026-12-25 (closed); continuous measure-theoretic IID coverage post-MVP |
| MC-WILKS-2 | `wilks_bonferroni_union` | L1 Rocq | `rocq/theories/L1_MC_Wilks.v` | proved 2026-12-25 (finite weighted model, closed) |
| MC-GEO-1 | hex lattice bijection roundtrip (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/geometry.rs` `crates/atome-mc-adapter/src/lattice.rs` | Kani verified; Creusot `HexLattice` `Invariant` + `pin_count`/`cell_id`/axial bijections + `Cell::eval_signs`/`validate_refs` proved 2026-12-26 (`f64->int` `locate`/`center` in adapter) |
| MC-GEO-2 | tracking termination + typestate (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/tracking.rs` | Real-code symbolic Kani `CsTracker::advance` verified; Creusot `ParticleState::consume_crossing` + `ParticleLife::is_terminal`/`can_transition_to` proved 2026-12-26 |
| MC-GPU-1 | CUDA launch, bank, driver & canonical reduction substrate | Gate 3 | `crates/atome-mc-cuda/src/launch.rs` `crates/atome-mc-cuda/src/reduce.rs` `crates/atome-mc-cuda/src/driver.rs` `crates/atome-mc-cuda/src/bank.rs` | `18/18` default (`19/19` `--features cuda`) tests + `5/5` Kani harnesses + `40`-schedule golden `0x403507a786c22683` + dynamic `cudarc` FFI |

**Count:** 31 rows (21 Rocq L1 + 7 Creusot/Kani L2 + 3 Layer 3/gate).
The count is locked in CI; new rows require a PR that updates this map
and the corresponding artifact docs.
