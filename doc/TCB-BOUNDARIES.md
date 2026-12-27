# Threat Model & Trusted Computing Base (TCB) — `atome-mc`

Assurance boundaries, residual trust assumptions, explicit non-goals, hypothesis-preservation contracts, and **mandatory mathematical/statistical caveats** for everything verified inside `atome-mc`. Mirrors the discipline of `atome-core` and `atome-nuclear`.

**Status (2026-12-26):**
- **Layer 1 (Rocq 9.3.1):** **Active & proved across all `21/21` Layer 1 rows** — `156` `Qed.` across all `7` theory modules, `0` `Admitted`, `84/84` audited theorems (`72` closed under the global context + `12` Flocq stdlib-classical for `binary64` `MC-XS-3`/`MC-RED-2`, **`0` custom axioms**), enforced in CI (`ghcr.io/atome-project/rocq:9.3.1`) with the `10/10` mandatory (+ `14` optional `mathcomp-analysis` locally = `24/24`) switch lock. Optional continuum measure-theoretic generalizations (incl. `MC-WILKS-1` continuous IID coverage) remain transparently noted as post-MVP.
- **Layer 2 (Kani + Creusot):** **Active in CI (`185/185` Creusot + `19/19` Kani)** — Kani `19/19` real-code symbolic harnesses (`atome-mc-kernel` `11/11`, `atome-mc-adapter` `3/3`, `atome-mc-cuda` `5/5`); Creusot `0.16` frontend green (`0` errors, `0/0` warnings locked, zero `extern_spec!`), `185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on disk with `4` derived `AssertEq` closures; `99` non-derive `.coma` files, `83` contracted non-derive functions), `185` replayed `.json` sessions (`0/0` `#[trusted]`, live CI `creusot-replay`); `#![forbid(unsafe_code)]` enforced on `atome-mc-kernel`; `atome-mc-adapter` isolates `f64 -> int` quantization outside Creusot.
- **Layer 3 (`opgraph` / Faial DRF / CUDA):** **Active in CI** — both core header-free `.cu` kernels (`compact_queue.cu`, `reduce_tallies.cu`, `5` `__global__`) compile and pass `407` C++20 host-emulation checks (`40+40` permuted CTA schedules), **`3/3` symbolic `19`-opcode `ExprDag` equivalence + `8/8` (`100%`) mutation-kill**, `make faial-drf` (`2/2` `.cu` files, CI `ghcr.io/atome-project/faial-drf:2026.12`), and `cudarc` dynamic FFI (`--features cuda`, scoped audited `UNSAFE` presence/version probes only).
- **Dual Ingestion, Provenance & Style:** Both `Hdf5BundleReader` (streaming SHA-256 verification on Schema `3.0.0-ce`) AND independent `AsciiAceReader` + `PathCrossValidator` (`u238_300k.ace` vs `bundle.h5`: `max_rel_diff = 9.96e-10 < 1e-8`; `98.4%` ACE mutant kill rate), workspace lints, `rustdoc -D warnings`, `#[trusted]` count lock (`0/0`), `0/0` Creusot warning lock, `36`-row bridge-map check, and status-claim drift lock are all **active today**.

---

## 1. Trusted Computing Base Matrix

| Component | Verification mechanism | Assured property | Residual TCB (unproved) |
| :--- | :--- | :--- | :--- |
| Layer 1 (`rocq/theories/`, `AtomeMc`) | **Active:** Rocq `9.3.1` + Flocq `4.2.2` + Interval `4.11.5`, shared `atome-rocq` switch (`10/10` CI / `24/24` local); `156` `Qed.`, `84/84` audited theorems (`72` closed + `12` Flocq stdlib-classical, `0` custom axioms) | **Proved:** `mix64`/step bijection, exact full period `2^64`, & stream disjointness (`MC-PRNG-1..4`); bracket correctness, right-tie rule, & Flocq `binary64` `interp_error_bound` (`MC-XS-1..3`); finite-model Woodcock (`MC-WOOD-1..4`, **conditional** on majorant validity) & estimator unbiasedness + `surface_current_consistent` (`MC-EST-1..3`); compaction correctness (`MC-COMP-1..3`); exact two-pass arrival invariance & Flocq `binary64` `two_pass_error_bound` (`MC-RED-1..2`); Wilks arithmetic core (`n >= 59`) + finite Bonferroni union (`MC-WILKS-2`). *Optional post-MVP:* continuum measure-theoretic unbiasedness/Wilks IID coverage | Rocq kernel; stdlib classical-reals axioms for the `12` Flocq theorems; specification fidelity between `.v` models and Rust/CUDA code; unproved post-MVP continuum measure obligations |
| Layer 2 (`atome-mc-kernel`, `atome-mc-adapter`, `atome-mc-data`, `atome-mc-transport`, `atome-mc-cuda`) | **Active in CI:** Kani `0.68.0` (`19/19` real-code symbolic harnesses across all 3 library crates), Creusot `0.16` / Why3 (`185/185` `.coma` files proved [`100%`, `0` unproved; `185/189` on disk; `99` non-derive `.coma`, `83` contracted non-derive fns], `185` replayed `.json` sessions, `0/0` warnings locked, CI `creusot-replay`), `#![forbid(unsafe_code)]` on kernel | Memory/typestate safety; `compact.rs` 100% proved; `StreamAllocator` `Invariant` & `stream_ranges_disjoint`; `TallyStore` `Invariant` & `with_capacity`/`register`/`score`/`score_mut`; `ValidatedGrid<'a>` witness in `search.rs`; `HexLattice` `Invariant` & axial bijections; `CsTracker::distance_to_boundary`/`advance`; `Majorant::at`/`from_tables`; real-code symbolic IEEE-754 & structural Kani proofs across all 3 crates | `rustc`/LLVM; `creusot-std`; Why3; Alt-Ergo/Z3/CVC5; CBMC bounds; host-crate `tally.rs` (`MC-WILKS-3`); `atome-mc-adapter` quantization boundary |
| Layer 3 (`opgraph/` + Faial DRF) | **Active in CI:** C++20 `-ffp-contract=off -Werror` host emulation (`6/6` `.cu` kernels, `407` checks, `40+40` CTA schedules), `8/8` symbolic `19`-opcode `ExprDag` + `16/16` (`100%`) mutation-kill, and `faial-drf` (`ghcr.io/atome-project/cuda-verify:latest`) | Host-emulated kernel semantics, non-reassociating DAG & branch-trace parity, `100%` mutation-kill, CTA-arrival invariance, and Faial static DRF on all `6/6` `.cu` kernels | NVRTC, PTXAS, CUDA driver, GPU hardware; concrete-input branch paths only |
| Parity harness (`atome-mc-cuda/src/parity.rs`) | Fixed-seed CPU↔GPU bitwise comparison (`27/27` tests, `0` ULP diff) | Bit-reproducibility of tallies across execution backends | Correctness of the CPU reference itself (anchored by Tier 1 experiment) |
| Dual ingestion & provenance (`atome-mc-data/src/{bundle,ace}.rs`) | **Active:** Streaming SHA-256 bundle seals (`sha2` + safe `hdf5-metno`), independent `AsciiAceReader` + `PathCrossValidator` (`98.4%` ACE mutant kill rate, offline `U-238`/`Fe-56` fixtures) | Byte integrity, structural validity of Schema `3.0.0-ce` HDF5 & ASCII ACE tables, and path-vs-path cross-validation | SHA-256 collision resistance; `libhdf5` C library; OS filesystem; external `8`-nuclide `JEFF-3.3` archive cross-validation pending |
| Style, rustdoc & drift locks | **Active:** Workspace lints, `doc-check`, `scripts/check_*.sh` | SPDX headers; column limits; zero `unsafe` in workspace; `#[trusted]` lock (`0/0`); Creusot warning lock (`0/0`); status-claim drift lock | — |

---

## 2. Explicit Non-Goals

1. **No proof of statistical convergence rates.** Layer 1 proves unbiasedness in expectation; finite-sample convergence is empirical (batch statistics, benchmark campaigns).
2. **No proof of PRNG entropy quality.** The `SplitMix64` theorems cover the algorithm (bijection, exact period `2^64`, disjointness), not statistical quality; TestU01-class empirical suites remain required evidence.
3. **No static GPU data-race-freedom proof beyond Faial checks** on host-emulated models; live-GPU race checking is `compute-sanitizer` racecheck.
4. **No verified GPU compiler or hardware.** NVRTC, PTXAS, drivers, and GPU silicon remain in the TCB.
5. **No monolithic physics-validation proof.** Benchmark agreement (Tiers 1–3) is empirical evidence, not a theorem.
6. **No regulatory certification claim.** Formal verification strengthens assurance but does not replace regulatory qualification (e.g., ASME NQA-1 / ISO 19443).

---

## 3. Mandatory Mathematical & Statistical Caveats

Any proof summary, report, or paper excerpt citing these results must preserve the following qualifiers:

1. **Unbiasedness != convergence.** `L1_MC_Estimators.v` and `L1_MC_Woodcock.v` prove estimators are unbiased *in expectation over the probability space*. They do not prove finite-sample convergence; every reported `k_eff`/tally value carries batch-statistics `sigma`.
2. **Woodcock unbiasedness is conditional on majorant validity.** If `Sigma_maj(E) < Sigma_t(x, E)` anywhere (data or grid error), the unbiasedness theorem's hypothesis is violated. Majorant construction is therefore a verified-critical component (`majorant_construction_sound`, Creusot `Majorant::at`/`from_tables` in `woodcock.rs`).
3. **PRNG proofs cover the algorithm, not entropy quality.** `SplitMix64` bijection/period theorems say nothing about statistical quality of the stream for physics quantities.
4. **GPU equivalence is path-wise.** Layer 3 `opgraph` equivalence holds on exercised branch paths, not universally over all inputs; hardware/compiler remain in the TCB.
5. **Wilks coverage is probabilistic** (`95/95` statement), inheriting the `atome-core` `L1_4` qualifier discipline; Bonferroni aggregation bounds union risk, it does not eliminate it, and the continuous measure-theoretic IID coverage proof remains post-MVP.
6. **Determinism is bitwise, not numerical.** Counter-based streams + fixed-order reductions give bit-reproducibility across schedules; floating-point accuracy vs exact mathematics is bounded separately by the explicit-hypothesis Flocq `error_N_FLT` theorems (`MC-XS-3`, `MC-RED-2`).

---

## 4. Per-Module Hypothesis-Preservation Matrix

| Layer 1 Module | Key Formal Preconditions | Where Discharged at Runtime / Layer 2 | Residual Unverified Gap |
| :--- | :--- | :--- | :--- |
| `L1_MC_Prng.v` | One allocator layout and master seed; disjoint counter ranges `[base, base + stride)`, no 64-bit wrap | `StreamAllocator` `Invariant` + `stream_ranges_disjoint` (Creusot `rng.rs`), Kani `check_stream_allocator_disjoint` | Empirical entropy quality (TestU01); cross-layout range composition; `next_f64` `f64` extern cast |
| `L1_MC_XsSearch.v` | Strictly increasing energy grid, finite query `E` inside `[E_min, E_max]`, no FP overflow | `BracketSearch` (`search.rs`), Creusot `GridSearch::interpolate`, `atome-mc-data` constructor checks, Kani `check_bracket_symbolic_grid` | Tabulation fidelity vs physical cross-sections; `bracket` `f64` extern boundary; log-log FP bound |
| `L1_MC_Woodcock.v` | `Sigma_maj(E) >= Sigma_t(x, E)` for all `x, E` (**verified-critical**) | `Majorant::at`/`from_tables` (Creusot `woodcock.rs`), `MultiRegionTotalXs::majorant_over_tables`, runtime check + `MAX_DELTA_STEPS`, Kani `check_delta_step_decisions` | Unseen data errors if bypassed; `Majorant::new`/`step` `f64` extern boundary; continuum measure extension |
| `L1_MC_Estimators.v` | Strictly positive particle weight & path length, finite discretization | `TallyStore` `Invariant` + `register`/`score`/`score_mut` (Creusot `estimator.rs`) + `tracking.rs` invariants | Finite-sample convergence rate; `f64` scoring extern boundary; continuum measure extension |
| `L1_MC_Compaction.v` | Non-overflowing `usize`/`u32` scan sums | `compact.rs` **100% proved in Creusot** (`plan` + `apply`) + Kani `check_compact_symbolic_flags` & `check_compact_apply_concrete` | GPU device scan (`compact_queue.cu` live-GPU execution) |
| `L1_MC_Reduction.v` | Ascending pass-2 block order, finite inputs, Higham small-count bound, `--fmad=false --ftz=false` | `opgraph/` (`40+40` CTA schedules) + [`../opgraph/NVRTC_FLAGS.md`](../opgraph/NVRTC_FLAGS.md) | Device compiler flag enforcement on live GPU |
| `L1_MC_Wilks.v` | I.i.d. batch means, finite uniform witness, `risk <= alpha_per_tally` | `atome-mc-transport/src/tally.rs` (planned `atome-uq` delegation) | Probabilistic `95/95` guarantee; continuous measure-theoretic IID coverage proof (post-MVP) |

---

## 5. Layer 1 → Layer 2 → Layer 3 Semantic Seam Contracts

| Seam Boundary | What Crosses the Seam | Mechanized Enforcement | What Remains Outside |
| :--- | :--- | :--- | :--- |
| **Rocq `Q`/`Z`/`nat`/`R` ↔ Creusot `Real`/`Int`** | Algorithm definitions, loop variants, bounds | [`BRIDGE-MAP.md`](BRIDGE-MAP.md) + `scripts/check_bridge_map.sh` (`36` rows) | Automated extraction / refinement proof |
| **Creusot `Real` ↔ IEEE-754 `f64`** | Checked runtime helpers, NaN/Inf/overflow guards | Kani (`19/19` real-code symbolic harnesses) + `SplitMix64` `2,000`-trial property tests | `atome-mc-adapter` quantization |
| **Rust Mirrors ↔ Live `.cu` (`opgraph/`)** | C++20 host emulation (`407` checks) & `19`-opcode `ExprDag` mirrors + `16/16` (`100%`) mutation-kill | `make opgraph` (`-ffp-contract=off -Werror`, `40+40` CTA schedules) + `make faial-drf` (`6/6` `.cu` files) | Unexercised branch paths |
| **CPU Gold ↔ GPU Event-Based (`parity.rs`)** | Fixed-seed tallies & fission bank | Blocking bitwise parity harness (`27/27` tests, `0` mismatches, `0` ULP) | Correctness of CPU physics model (anchored by ICSBEP) |
| **Host `opgraph` ↔ GPU Hardware** | Compiled PTX kernels & launch configurations | `CheckedLaunch` / `KernelSig`, `make cuda-sanitize` | NVRTC, PTXAS, CUDA driver, GPU silicon |

---

## 6. Threat Model: Concrete Failure Modes & Mitigations

| Failure Mode | Impact | Detecting Gate / Control | Residual Risk |
| :--- | :--- | :--- | :--- |
| **Oracle circularity** | Shared code/data bug hides in C–E | ICSBEP experimental anchor + dual `AsciiAceReader`/`Hdf5BundleReader` ingestion (`PathCrossValidator`) + dual-oracle transition | Unknown common-mode evaluation error |
| **Woodcock majorant underestimation** | Silently biased delta-tracking `k_eff` | Verified `majorant_construction_sound` + Creusot `Majorant::from_tables` + runtime check + `demo delta` analog cross-check | Corrupted input tables if checksum bypassed |
| **Silent `Admitted` / custom `Axiom`** | Invalidates Layer 1 soundness | **Active:** `check_rocq_axioms.sh --strict` + `check_rocq_assumptions.sh` (`84/84`: `72` closed + `12` stdlib-classical, `0` custom axioms) in `make check-all` and CI `rocq-replay` | None (fail-closed) |
| **GPU nondeterminism / race condition** | Breaks bitwise CPU↔GPU parity | Counter-based PRNG + fixed two-pass reduction + `40+40` CTA schedules + planned Faial + `cuda-sanitize` + `parity.rs` | Hardware/driver defects |
| **`#[trusted]` or `unsafe` creep** | Silently expands Layer 2 TCB | `#![forbid(unsafe_code)]` on `atome-mc-kernel` + `check_trusted_count.sh` (`0/0`) | None (fail-closed) |
| **Doc-vs-code claim drift** | Stale status or overclaims in docs/papers | **Active:** `scripts/check_status_claims.sh` (`qed=156`, `theorems=84`, `kani=29`, `rows=36`, `coma=189`, `cwarn=0`) + mandatory caveats (Section 3) + Gate 5 review | Human editorial oversight on prose qualifiers |
