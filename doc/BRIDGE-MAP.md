# Bridge Map — theorem-to-artifact bijection

Machine-checked by `scripts/check_bridge_map.sh`: every row's artifact
paths must exist on disk, and every theorem id must be unique. The
full identifier-level bijection (Rocq theorem name ↔ Rust/CUDA
identifier) is verified when the proofs land (`MC-2`/`MC-3`/`MC-5`),
mirroring proof-layering's `BRIDGE-MAP.md` discipline.

**Status (2026-12-26):** **All `21/21` Layer 1 Rocq rows have proved
theorems** (`156` `Qed.` across all `7` theory files, `0` `Admitted`,
`84/84` audited theorems via `make check-assumptions`: `72` closed + `12`
Flocq stdlib-classical, `0` custom axioms; `check_rocq_axioms.sh --strict`
green and enforced in CI via `ghcr.io/atome-project/rocq:9.3.1`;
`MC-WILKS-1`'s continuous measure-theoretic IID coverage remains
transparently noted as post-MVP). Layer 2: Kani **`28/28` harnesses**
(`kernel 10/10 + transport 5/5 + cuda 6/6 + data 4/4 + adapter 3/3`);
Creusot frontend green (`0` errors, `0/0` warnings locked),
**`185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on
disk)**, `185` replayed `.json` sessions (`0/0` `#[trusted]`). Layer 3:
all `6/6` `.cu` kernels
pass C++20 host emulation (`479/479` checks, `40+40` CTA schedules) and
`27/27` CUDA parity tests (`0` mismatches); symbolic `ExprDag` mirrors
and live-GPU runs remain `MC-5`.

| Id | Headline theorem | Layer | Artifact(s) | Status |
| :--- | :--- | :--- | :--- | :--- |
| MC-PRNG-1 | `mix64_bijective` + `splitmix64_step_bijective` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-25 (closed) |
| MC-PRNG-2 | `splitmix64_full_period` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-26 (closed, pure `ZArith`) |
| MC-PRNG-3 | `stream_range_disjoint` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-25 (closed) |
| MC-PRNG-4 | `stream_deterministic` | L1 Rocq | `rocq/theories/L1_MC_Prng.v` | proved 2026-12-25 (closed) |
| MC-PRNG-5 | stream allocator disjointness (Creusot) | L2 | `crates/atome-mc-kernel/src/rng.rs` | Kani verified; Creusot `StreamAllocator` `Invariant` + `new`/`allocate`/`from_range`/`next_word` + `#[logic]` `stream_ranges_disjoint` proved 2026-12-26 (`next_f64` on `f64` extern boundary) |
| MC-XS-1 | `bracket_correct` | L1 Rocq | `rocq/theories/L1_MC_XsSearch.v` | proved 2026-12-25 (closed) |
| MC-XS-2 | `bracket_unique` + `bracket_tie_rule` | L1 Rocq | `rocq/theories/L1_MC_XsSearch.v` | proved 2026-12-25 (closed) |
| MC-XS-3 | `interp_error_bound` | L1 Rocq | `rocq/theories/L1_MC_XsSearch.v` | proved 2026-12-26 (Flocq `binary64`, stdlib-classical only) |
| MC-XS-4 | bracket search panic-freedom (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/search.rs` | Kani model verified; Creusot `ValidatedGrid<'a>` witness (`new`/`len`/`is_empty`/`as_slice`/`bracket_indices`), free `bracket_indices`, `bracket_ordered_u64`, & `GridSearch::interpolate` proved 2026-12-26 |
| MC-WOOD-1 | `woodcock_unbiased` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-2 | `rejection_correct` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-3 | `virtual_fraction_bound` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-4 | `majorant_construction_sound` | L1 Rocq | `rocq/theories/L1_MC_Woodcock.v` | proved 2026-12-25 (finite model, closed) |
| MC-WOOD-5 | majorant validity check (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/woodcock.rs` | Kani delta-step verified; Creusot `Majorant::at`/`from_tables` + `DeltaTracker::new` proved 2026-12-26 (`Majorant::new`/`step` on `f64` extern boundary) |
| MC-EST-1 | `track_length_unbiased` | L1 Rocq | `rocq/theories/L1_MC_Estimators.v` | proved 2026-12-25 (finite model, closed) |
| MC-EST-2 | `collision_unbiased` | L1 Rocq | `rocq/theories/L1_MC_Estimators.v` | proved 2026-12-25 (finite model, closed) |
| MC-EST-3 | `surface_current_consistent` | L1 Rocq | `rocq/theories/L1_MC_Estimators.v` | proved 2026-12-26 (finite model, pure `QArith`, closed) |
| MC-EST-4 | estimator weight preconditions (Creusot) | L2 | `crates/atome-mc-kernel/src/estimator.rs` | Creusot `TallyStore` `Invariant` + `register`/`score`/`score_mut` + `TallyKey::new` + `PartialEq`/`Eq`/`Clone` proved 2026-12-26 (`f64` scoring on extern boundary) |
| MC-COMP-1 | `prefix_sum_correct` | L1 Rocq | `rocq/theories/L1_MC_Compaction.v` | proved 2026-12-25 (closed) |
| MC-COMP-2 | `stable_gather_exact` | L1 Rocq | `rocq/theories/L1_MC_Compaction.v` | proved 2026-12-25 (closed) |
| MC-COMP-3 | `compaction_deterministic` | L1 Rocq | `rocq/theories/L1_MC_Compaction.v` | proved 2026-12-25 (closed) |
| MC-COMP-4 | compaction overflow freedom (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/compact.rs` | **100% proved in Creusot** 2026-12-26 (`plan` C16 prefix-sum + `apply` unit-step & `out.len() == plan.kept`) + Kani verified |
| MC-RED-1 | `two_pass_cta_arrival_independent` | L1 Rocq | `rocq/theories/L1_MC_Reduction.v` | proved 2026-12-25 (exact arithmetic, closed) |
| MC-RED-2 | `two_pass_error_bound` | L1 Rocq | `rocq/theories/L1_MC_Reduction.v` | proved 2026-12-26 (Flocq `binary64`, stdlib-classical only) |
| MC-RED-3 | tally reduction DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/reduce_tallies.cu` | C++20 host emulation (`40+40` CTA schedules) green; symbolic `ExprDag` planned (`MC-5`) |
| MC-RED-4 | compaction scan DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/compact_queue.cu` | C++20 host emulation (`40+40` CTA schedules) green; symbolic `ExprDag` planned (`MC-5`) |
| MC-WILKS-1 | `wilks_one_sided_95_95_coverage` | L1 Rocq | `rocq/theories/L1_MC_Wilks.v` | arithmetic core (`n = 59`) + power monotonicity (`all n >= 59`) proved 2026-12-25 (closed); continuous measure-theoretic IID coverage post-MVP |
| MC-WILKS-2 | `wilks_bonferroni_union` | L1 Rocq | `rocq/theories/L1_MC_Wilks.v` | proved 2026-12-25 (finite weighted model, closed) |
| MC-WILKS-3 | batch statistics accumulation (Creusot) | L2 | `crates/atome-mc-transport/src/tally.rs` | planned (host crate not yet a Creusot member) |
| MC-GEO-1 | hex lattice bijection roundtrip (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/geometry.rs` `crates/atome-mc-adapter/src/lattice.rs` | Kani integer bijection verified; Creusot `HexLattice` `Invariant` + `pin_count`/`cell_id`/axial bijections/`hex_edge_normals`/`Geometry::sphere`/`Cell::contains_at_depth` proved 2026-12-26 (`f64` surface ops on extern boundary; `f64->int` `locate`/`center` in adapter) |
| MC-GEO-2 | tracking termination + typestate (Creusot/Kani) | L2 | `crates/atome-mc-kernel/src/tracking.rs` | Kani model verified; Creusot `CsTracker::distance_to_boundary`/`advance` + `ParticleLife::fmt` proved 2026-12-26 (`f64` stepping on extern boundary) |
| MC-GPU-1 | CPU↔GPU bitwise parity harness | Gate 3 | `crates/atome-mc-cuda/src/parity.rs` | host emulation parity active (`27/27` tests, `0` mismatches, `0` ULP); live GPU execution pending (`MC-5`) |
| MC-GPU-2 | xs_lookup DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/xs_lookup.cu` | C++20 host emulation green; symbolic `ExprDag` planned (`MC-5`) |
| MC-GPU-3 | advance_track DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/advance_track.cu` | C++20 host emulation green; symbolic `ExprDag` planned (`MC-5`) |
| MC-GPU-4 | surface_cross DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/surface_cross.cu` | C++20 host emulation green; symbolic `ExprDag` planned (`MC-5`) |
| MC-GPU-5 | collision DAG equivalence (Layer 3) | L3 | `crates/atome-mc-cuda/kernels/collision.cu` | C++20 host emulation green; symbolic `ExprDag` planned (`MC-5`) |

**Count:** 36 rows (21 Rocq L1 + 8 Creusot/Kani L2 + 7 Layer 3/gate).
The count is locked in CI; new rows require a PR that updates this map
and the corresponding artifact docs.
