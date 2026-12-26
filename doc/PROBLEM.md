# Bounded Verification Problem (`atome-mc`)

Defines the exact mathematical and software verification scope for **`atome-mc`** — the independent continuous-energy Monte Carlo research engine (Paper 3).

---

## 1. In Scope (Verified Deterministic Substrate)

1. **Counter-based PRNG exactness (`L1_MC_Prng.v`, `rng.rs`):** `SplitMix64` step bijectivity over `Z/2^64Z`, full period `2^64`, disjoint random-access counter-range allocation for one seed/layout, and deterministic `(batch, history)` streams with bounded event counters.
2. **CE energy-grid search & interpolation (`L1_MC_XsSearch.v`, `search.rs`):** Unique binary-search bracket on strictly increasing grids (`C2`), explicit-hypothesis `error_N_FLT` rounding bounds (finite/positive inputs, no overflow) on linear and log-log interpolation, and monotonicity preservation.
3. **Estimator & delta-tracking expectations (`L1_MC_Woodcock.v`, `L1_MC_Estimators.v`):** Unbiasedness in expectation of track-length, collision, and Woodcock delta-tracking estimators over finite-discretization probability spaces (**conditional** on majorant validity `Sigma_maj(E) >= Sigma_t(x, E)`).
4. **Geometry, tracking & compaction safety (`atome-mc-kernel`):** Panic-free CSG intersection and bounded-depth cell evaluation, hexagonal lattice inverse bijections (`C17`/`C23`), crossing-budget termination (`MAX_SURFACE_CROSSINGS`), `ParticleLife` typestate transitions, and exclusive prefix-sum compaction (`C16`, `L1_MC_Compaction.v`).
5. **Deterministic reductions & Wilks UQ (`L1_MC_Reduction.v`, `L1_MC_Wilks.v`):** Two-pass CTA-permutation-invariant reductions with explicit-hypothesis Flocq `error_N_FLT` bounds (finite inputs, no overflow, Higham small-count bound, `--ftz=false`), and probabilistic 95/95 Wilks coverage + Bonferroni union aggregation across batch tallies.
6. **CUDA↔Rust equivalence & replay (`opgraph/`, `parity.rs`):** Non-reassociating symbolic `ExprDag` and branch-trace equality for all `6` `.cu` kernels, Faial DRF checks, and blocking fixed-seed CPU↔GPU bitwise tally parity.

---

## 2. Out of Scope (Empirical or External TCB)

- **Statistical convergence rates:** Unbiasedness in expectation does not prove finite-sample variance reduction or convergence speed.
- **PRNG statistical entropy quality:** Algorithmic bijection/period theorems do not replace empirical randomness batteries (e.g., TestU01-class suites).
- **Physical nuclear data accuracy:** Evaluation errors in JEFF-3.3 / JEFF-4.0 are outside proof scope (mitigated empirically by Tier 1 ICSBEP benchmarks and dual ACE/HDF5 ingestion).
- **Compiler, driver & GPU silicon:** `rustc`, LLVM, NVRTC, PTXAS, CUDA runtime/driver, and hardware remain in the TCB.
- **Regulatory certification:** Formal proofs do not constitute nuclear safety-licensing qualification (e.g., ASME NQA-1 / ISO 19443).
