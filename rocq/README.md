# `atome-mc/rocq/` — Layer 1 Formal Proofs (`AtomeMc`)

Out-of-tree **Dune** (`3.21` / `rocq 0.11`) Rocq `9.3.1` + Flocq `4.2.2` +
Interval `4.11.5` build for the `7` Monte Carlo Layer 1 theory modules.

**Status (2026-12-26): All offline Layer 1 obligations proved across all `7`
modules (`21/21` Layer 1 rows in `doc/BRIDGE-MAP.md`).**
`156` `Qed.` total, `0` `Admitted`, `0` custom axioms — `84/84` audited
theorems pass `make check-assumptions`: **`72` closed** under the global
context (pure `ZArith`/`QArith`/`nat`) and **`12` stdlib-classical** (Flocq
`R`-based IEEE-754 `binary64` theorems `MC-XS-3` and `MC-RED-2` using only
standard Rocq stdlib classical-reals axioms). `make check-axioms-strict` is
green across all `7` files and enforced in both `make check-all` and the CI
`rocq-replay` job running in `ghcr.io/atome-project/rocq:9.3.1`.

## Shared Locked Opam Switch (`atome-rocq`)

All Atome repositories share the `atome-rocq` `opam` switch locked in
[`atome-rocq.opam.switch`](atome-rocq.opam.switch) (isolated from
`atome-ndgen`'s OxCaml switch). Override with `ROCQ_SWITCH=<name>` if needed.

- **Mandatory base stack (`10/10` packages):** `rocq-core` (`9.3.1`),
  `rocq-runtime` (`9.3.1`), `rocq-prover` (`meta.1`), `rocq-stdlib` (`9.2.0`),
  `coq-flocq` (`4.2.2`), `coq-interval` (`4.11.5`), `coq-coquelicot` (`3.4.5`),
  `rocq-mathcomp-ssreflect` (`2.6.0`), `rocq-bignums` (`9.0.0+rocq9.2`),
  `dune` (`3.25.0`). Matches `ghcr.io/atome-project/rocq:9.3.1` byte-for-byte
  and is enforced on every CI run.
- **Optional `mathcomp-analysis` stack (`14` packages, `24/24` total):**
  `rocq-mathcomp-analysis` (`1.20.0`) and its dependencies for optional
  measure-theoretic continuum generalizations. `scripts/check_rocq_switch.sh`
  automatically enforces all `24/24` packages whenever `rocq-mathcomp-analysis`
  is installed locally OR when `ATOME_REQUIRE_MATHCOMP_ANALYSIS=1` is set.

```bash
opam switch create atome-rocq ocaml-base-compiler.5.3.0
opam repo add --all-switches --set-default coq-released https://rocq-prover.org/opam/released
opam switch import --switch=atome-rocq rocq/atome-rocq.opam.switch
ROCQ_SWITCH=atome-rocq make check-rocq-switch   # 24/24 locally, 10/10 in base CI container
```

## Commands (from repo root)

- `make rocq` — out-of-tree Dune build under `rocq/_build/default/theories/`
- `make rocq-clean` — remove compiled build artifacts under `rocq/`
- `make check-axioms` / `make check-axioms-strict` — fail-closed axiom & `Qed.` audit
- `make check-assumptions` — fail-closed `Print Assumptions` audit on all `84/84` theorems (`72` closed + `12` stdlib-classical, `0` custom axioms; set `ATOME_REQUIRE_ROCQ=1` to forbid skipping)
- `make check-rocq-switch` — verify `10/10` mandatory (+ `14` optional analysis) opam package versions
- `make check-bridge-map` — verify the `36`-row theorem-to-artifact map

## Modules

| File | `Qed.` | Audited Theorems | Scope Proved / Optional Post-MVP |
| :--- | :---: | :---: | :--- |
| `theories/L1_MC_Prng.v` | `35` | `14` (`14` closed) | **Proved:** `MC-PRNG-1..4` — `mix64`/step bijection over `Z/2^64Z`, exact full period `2^64` (`splitmix64_full_period`, pure `ZArith`), range & word disjointness, determinism + witnesses |
| `theories/L1_MC_XsSearch.v` | `28` | `9` (`3` closed, `6` Flocq stdlib-classical) | **Proved:** `MC-XS-1..3` — binary-search bracket correctness, uniqueness, right-tie rule, and Flocq `binary64` `interp_error_bound` (`error_N_FLT` / `FLT_format_plus_small`) + witnesses. *Post-MVP:* log-log FP bound |
| `theories/L1_MC_Woodcock.v` | `20` | `13` (`13` closed) | **Proved (finite model):** `MC-WOOD-1..4` (`woodcock_unbiased`, `rejection_correct`, `virtual_fraction_bound`, `majorant_construction_sound` + nonlinear counterexample + witnesses). *Optional post-MVP:* continuum measure-theoretic generalization |
| `theories/L1_MC_Estimators.v` | `18` | `16` (`16` closed) | **Proved (finite model):** `MC-EST-1..3` (`track_length_unbiased`, `collision_unbiased`, `surface_current_consistent` + particle conservation `capture + surface_current == 1`, `signed_crossing_cancel`, witnesses). *Optional post-MVP:* continuum measure |
| `theories/L1_MC_Compaction.v` | `10` | `4` (`4` closed) | **Proved:** `MC-COMP-1..3` (`offsets_length`, `prefix_sum_correct`, `stable_gather_exact`, `compaction_deterministic` + witnesses). *Post-MVP:* corrupt-plan totality & GPU scan model |
| `theories/L1_MC_Reduction.v` | `26` | `15` (`9` closed, `6` Flocq stdlib-classical) | **Proved:** `MC-RED-1..2` — exact-arithmetic `two_pass_cta_arrival_independent` and Flocq `binary64` `two_pass_error_bound` (`gamma_u` / `higham_gamma` + `two_pass_f64_cta_perm_independent` + witnesses) |
| `theories/L1_MC_Wilks.v` | `19` | `13` (`13` closed) | **Proved:** `MC-WILKS-1` arithmetic core (`n = 59`) + power monotonicity (`all n >= 59`), `MC-WILKS-2` finite-model Bonferroni union + witnesses. *Post-MVP:* continuous measure-theoretic IID coverage |
| **Total** | **`156`** | **`84/84`** | **All `7` files green (`0` `Admitted`, `72` closed + `12` stdlib-classical, `0` custom axioms)** |

## Conventions

- Line 1: `(* SPDX-License-Identifier: MIT *)`, max `80` columns (`scripts/check_rocq_style.sh`).
- Canonical exact 80-column unique section banners: `(* - <name> section ... - *)`.
- ASCII comparisons (`<=` / `>=`) only; zero stray `.vo`/`.glob`/`.aux` files in `rocq/theories/`.
- Zero `Admitted` at code position; every headline theorem is mapped in [`../doc/BRIDGE-MAP.md`](../doc/BRIDGE-MAP.md).
- Concrete `vm_compute` reflection or non-vacuity witnesses required for every probabilistic and floating-point statement.
