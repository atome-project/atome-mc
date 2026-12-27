# Formal Proof Layers — `atome-mc`

Exact verification obligations, proof techniques, and toolchain for
each layer, mirroring `atome-proof-layering`. Theorem-to-artifact
mapping lives in [`BRIDGE-MAP.md`](BRIDGE-MAP.md); trust boundaries
and mandatory caveats live in [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md).

**Status (2026-12-26):**
- **Layer 1 (Rocq 9.3.1):** **All offline Layer 1 obligations proved across
  all `7` theory files (`21/21` Layer 1 `BRIDGE-MAP.md` rows):**
  `L1_MC_Compaction.v` (`10` `Qed.`), `L1_MC_Estimators.v` (`18` `Qed.`,
  `MC-EST-1..3` incl. `surface_current_consistent`), `L1_MC_Prng.v` (`35`
  `Qed.`, `MC-PRNG-1..4` incl. `splitmix64_full_period`),
  `L1_MC_Reduction.v` (`26` `Qed.`, `MC-RED-1..2` incl. Flocq `binary64`
  `two_pass_error_bound`), `L1_MC_Wilks.v` (`19` `Qed.`, `MC-WILKS-1`
  arithmetic core + monotonicity for all `n >= 59`, `MC-WILKS-2` finite
  Bonferroni union), `L1_MC_Woodcock.v` (`20` `Qed.`, `MC-WOOD-1..4`), and
  `L1_MC_XsSearch.v` (`28` `Qed.`, `MC-XS-1..3` incl. Flocq `binary64`
  `interp_error_bound`). **`156` `Qed.` total**, `0` `Admitted`, **`84/84`
  audited theorems** via `make check-assumptions` (**`72` closed** under
  the global context + **`12` stdlib-classical** for Flocq `R`-based
  `binary64` theorems `MC-XS-3` and `MC-RED-2`, **`0` custom axioms**).
  `check_rocq_axioms.sh --strict` is green across all `7` files and
  enforced in CI inside `ghcr.io/atome-project/rocq:9.3.1`. Switch lock
  enforces `10/10` mandatory base packages in CI and `24/24` locally
  (`+14` optional `mathcomp-analysis 1.20.0` packages).
- **Layer 2 (Kani + Creusot):** Kani **`19/19` real-code symbolic harnesses**
  (`atome-mc-kernel` `11/11` + `atome-mc-adapter` `3/3` + `atome-mc-cuda`
  `5/5`; zero toy models or concrete-only harnesses). Creusot `0.16` frontend
  green (`0` errors, **`0/0` warnings locked** in
  `scripts/check_creusot_warnings.sh`, zero `extern_spec!`, `0/0` `#[trusted]`),
  **`185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on disk**
  with `4` derived `AssertEq` closures — transparently **`99` non-derive
  algorithmic `.coma` files** and **`83` contracted non-derive functions**
  carrying `181` contract attributes + `4` `Invariant` impls), backed by
  **`185` replayed `.json` sessions** in `why3find.proofs/`, enforced in CI
  `creusot-replay` (`ghcr.io/atome-project/creusot-why3:0.16`).
- **Layer 3 (`opgraph` / Faial DRF / CUDA):** C++20 host emulation (`407`
  checks, `40+40` CTA schedules), `3/3` symbolic `19`-opcode `ExprDag`
  equivalence tests + **`8/8` (`100%`) mutation-kill** across both core
  `.cu` kernels (`2/2`: `compact_queue.cu`, `reduce_tallies.cu`, `5`
  `__global__`), `make faial-drf` (`2/2` `.cu` files, CI
  `ghcr.io/atome-project/faial-drf:2026.12`), and `cudarc` dynamic FFI behind
  `--features cuda`.

## Layer 1 — Rocq / Flocq / Interval (`rocq/theories/`)

Toolchain: Rocq `9.3.1`, `rocq-stdlib 9.2.0`, `coq-flocq 4.2.2`,
`coq-interval 4.11.5`, shared locked opam switch `atome-rocq`.

| Module | `Qed.` | Audited | Proved Scope / Optional Post-MVP |
| :--- | :---: | :---: | :--- |
| `L1_MC_Prng.v` | `35` | `14` (`14` closed) | **Proved (`MC-PRNG-1..4`):** `mix64`/step bijection over `Z/2^64Z`, exact full period `2^64` (`splitmix64_full_period`, pure `ZArith`), stream range/word disjointness, determinism + `vm_compute` & non-vacuity witnesses |
| `L1_MC_XsSearch.v` | `28` | `9` (`3` closed + `6` Flocq) | **Proved (`MC-XS-1..3`):** binary-search bracket correctness, uniqueness, right-tie rule, and Flocq `binary64` `interp_error_bound` (`error_N_FLT` / `FLT_format_plus_small`, explicit finite/no-overflow hypotheses) + midpoint/non-vacuity witnesses. *Post-MVP:* log-log FP bound |
| `L1_MC_Woodcock.v` | `20` | `13` (`13` closed) | **Proved (finite model, `MC-WOOD-1..4`):** `woodcock_unbiased`, `rejection_correct`, `virtual_fraction_bound`, `majorant_construction_sound` + nonlinear counterexample + two-region slab witness (`55/64`). *Optional post-MVP:* continuum measure-theoretic unbiasedness |
| `L1_MC_Estimators.v` | `18` | `16` (`16` closed) | **Proved (finite model, `MC-EST-1..3`):** `track_length_unbiased`, `collision_unbiased`, `surface_current_consistent` (`capture + surface_current == 1`, `signed_crossing_cancel`, `p=1/2, N=4` witness `15/16 + 1/16 = 1`). *Optional post-MVP:* continuum measure |
| `L1_MC_Compaction.v` | `10` | `4` (`4` closed) | **Proved (`MC-COMP-1..3`):** scan length, exclusive-prefix sum, stable gather, determinism + witnesses. *Post-MVP:* malformed-plan totality & GPU scan model |
| `L1_MC_Reduction.v` | `26` | `15` (`9` closed + `6` Flocq) | **Proved (`MC-RED-1..2`):** exact-arithmetic `two_pass_cta_arrival_independent` and Flocq `binary64` `two_pass_error_bound` (Pass 1 + Pass 2 `gamma_u` / `higham_gamma` bounds matching `reduce_tallies.cu` + `two_pass_f64_cta_perm_independent` + witnesses) |
| `L1_MC_Wilks.v` | `19` | `13` (`13` closed) | **Proved (`MC-WILKS-1` core + `MC-WILKS-2`):** Wilks 95/95 arithmetic core (`n = 59`), power monotonicity (`all n >= 59`), finite-model Bonferroni union + witnesses. *Post-MVP:* continuous measure-theoretic IID coverage (`mathcomp-analysis`) |

Discipline (non-negotiable):

- Zero `Admitted` at code position; `check_rocq_axioms.sh --strict` is
  green across all `7` files and wired into both `make check-all` and CI
  `rocq-replay`.
- `Print Assumptions` audit on every headline theorem (`84/84`): pure
  `Z`/`Q`/`nat` theorems (`72`) report `Closed under the global context`;
  Flocq `R`-based `binary64` theorems (`12`) depend strictly on standard
  Rocq stdlib classical-reals axioms (`0` custom axioms).
- Concrete `vm_compute` reflection or non-vacuity witnesses for every
  probabilistic and floating-point statement.
- 80-column style, SPDX headers, and locked opam switch.

### Specification Discipline Preserved Across Proofs

- For one allocator layout and seed, disjoint PRNG counter indices imply
  distinct states and output words (`mix64` and odd `GOLDEN` step are
  bijective with exact period `2^64`). This algorithmic fact is not an
  entropy-quality claim.
- Interior exact grid points have two geometric brackets; Rust chooses
  the right bracket, so uniqueness means functional determinism.
- Grid-max majorants do not prove between-grid validity for nonlinear
  xs (`majorant_nonlinear_counterexample`). Linear brackets need endpoint
  domination of both linear functions.
- Two-pass reduction is invariant under CTA **arrival** order, not
  arbitrary input-lane order. CPU and GPU share canonical block order.
- Wilks 95/95 is specified as a one-sided maximum bound with `n = 59`
  under continuous IID sampling; the continuous measure-theoretic
  coverage step remains transparently noted as post-MVP.
- Floating-point error bounds (`MC-XS-3`, `MC-RED-2`) carry explicit
  finiteness, no-overflow, and small-count hypotheses; "unconditional" is
  never claimed for overflow or log-log domains.

## Layer 2 — Creusot 0.16 / Why3 + Kani

| Target | Property | Live Status (2026-12-26) |
| :--- | :--- | :--- |
| `compact.rs` | Checked offsets, C16 prefix-sum, stable gather (`MC-COMP-4`) | **100% proved in Creusot** (`plan` prefix-sum + `apply` unit-step & `out.len() == plan.kept`) + Kani plan & concrete apply verified |
| `rng.rs` | Allocator disjointness & exhaustion (`MC-PRNG-5`) | **Proved in Creusot** (`StreamAllocator` `Invariant`, strengthened `new`/`allocate`/`from_range`/`next_word`, `#[logic]` `stream_ranges_disjoint`) + Kani verified (`next_f64` on `f64` extern boundary) |
| `estimator.rs` | Store invariants & registration (`MC-EST-4`) | **Proved in Creusot** (`TallyStore` `Invariant`, `register`/`score`/`score_mut`, `TallyKey::new`, `PartialEq`/`Eq`/`Clone` refines); `f64` accumulation methods on extern boundary |
| `geometry.rs` | Hex lattice bijection & CSG depth guard (`MC-GEO-1`) | **Proved in Creusot** (`HexLattice` `Invariant`, `pin_count`, `cell_id`, axial/ring-sector bijections, `hex_edge_normals`, `Geometry::sphere`, `Cell::contains_at_depth`) + Kani integer bijection verified; `f64` surface intersections on extern boundary; `f64 -> int` `locate`/`center` in `atome-mc-adapter` |
| `tracking.rs` | Bounded advance & typestate (`MC-GEO-2`) | **Proved in Creusot** (`CsTracker::distance_to_boundary`, `advance`, `ParticleLife::fmt`) + Kani model verified; `f64` stepping on extern boundary |
| `woodcock.rs` | Majorant construction & step accounting (`MC-WOOD-5`) | **Proved in Creusot** (`Majorant::at`, `Majorant::from_tables`, `DeltaTracker::new`) + Kani delta-step decision accounting verified; `Majorant::new`/`step` on `f64` extern boundary |
| `search.rs` | Interpolation & bracket search (`MC-XS-4`) | **Proved in Creusot** (`ValidatedGrid<'a>` `Invariant` + `new`/`len`/`is_empty`/`as_slice`/`bracket_indices`, free `bracket_indices`, `bracket_ordered_u64`, `GridSearch::interpolate`) + Kani model verified |
| `error.rs` / `lib.rs` | Error display & count conversion | **`error.rs` 100% proved** (`McError::fmt`), `count_to_f64` proved |
| `eigenvalue.rs` / `tally.rs` | Host power-iteration cycle & batch stats (`MC-WILKS-3`) | Kani `check_eigenvalue_cycle_terminates` verified in CI (`atome-mc-transport`); host-crate Creusot obligations pending |

Kani harnesses are all real-code symbolic `kani::any()` proofs (**`19/19`**:
kernel `11/11` + adapter `3/3` + cuda `5/5`),
calling production `Compactor::apply`, `GridSearch::bracket`, `Cell::contains`,
`DeltaTracker::step`, `Majorant::from_tables`/`at`, `CsTracker::advance`,
`TallyStore::register`/`score`, `HexLattice::locate`/`center`,
`CheckedLaunch`, `ParticleBank` SoA alignment, and `canonical_reduce_f64`
directly. `scripts/check_trusted_count.sh` locks `#[trusted]` leaves at `0/0`.

Creusot frontend warning census (`scripts/check_creusot_warnings.sh`,
locked in `make check-all`): **`0/0`** (down from `118 -> 70 -> 56 -> 0`).

Creusot prove census (`cargo creusot --replay -p atome-mc-kernel`):
**`185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on
disk** in `verif/atome_mc_kernel_rlib/`, with `4` derived `AssertEq`
closure `.coma` files requiring no `.json`), transparently comprising
**`99` non-derive algorithmic `.coma` files** and **`83` contracted
non-derive functions** (`181` contract attributes + `4` `Invariant` impls),
backed by **`185` replayed `.json` sessions** in `why3find.proofs/`
(`0/0` `#[trusted]`, `0` `extern_spec!`), wired into CI `creusot-replay`.

## Layer 3 — `opgraph` + Faial

- **Active today (`make opgraph`, `make faial-drf`, CI `opgraph` & `faial-drf`):**
  standalone C++20 `-O2 -ffp-contract=off -Wall -Wextra -Werror` compilation
  of both core `.cu` kernels (`2/2`, `5` `__global__`), `407`-check C++20 host
  emulation (`40+40` permuted CTA schedules, `0` ULP diff), **`3/3` symbolic
  `19`-opcode `ExprDag` equivalence tests + `8/8` (`100%`) mutation-kill**,
  `make faial-drf` (`2/2` `.cu` files, CI
  `ghcr.io/atome-project/faial-drf:2026.12`), and `cudarc` dynamic FFI
  (`--features cuda`) pinning `NVRTC_HARDENED_FLAGS`.
- **Hardware-gated (`MC-5`/`MC-6`):** live-GPU execution, `compute-sanitizer`
  (`memcheck`/`racecheck`/`initcheck`), and `ncu` roofline characterization.
- Equivalence is path-wise; NVRTC/PTXAS/driver/hardware remain in the
  TCB.

## Gates and Mandatory Caveats

Gate status is tracked in [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md).
Every citing document must preserve these qualifiers:

1. Unbiasedness is an expectation statement, not convergence.
2. PRNG proofs cover algorithms, not empirical entropy quality.
3. Woodcock unbiasedness is conditional on majorant validity.
4. GPU equivalence is path-wise and hardware/compiler remain trusted.
5. Wilks coverage is probabilistic and model-dependent.
6. No regulatory certification claim is made.
