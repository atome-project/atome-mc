# Verification Gates & Audit Status — `atome-mc`

The six verification gates (adapted from `atome-proof-layering`) and
their live status. Gates activate milestone by milestone; a gate that
has not activated yet is marked *pending*, never silently skipped.

## Gate Status Summary (2026-12-26)

| Gate | Name | Status |
| :--- | :--- | :--- |
| 1 | Zero unapproved axioms, locked deps, fresh bridge map | **Active (local + CI)** — `156` `Qed.` across all `7` modules, `0` `Admitted`, **`84/84` audited theorems** (`72` closed + `12` Flocq stdlib-classical, `0` custom axioms), all `21/21` Layer 1 rows proved (`MC-WILKS-1` continuous coverage noted post-MVP), `--strict` axiom gate green & in `make check-all`, switch lock verified (`10/10` CI / `24/24` local), bridge map `36` rows OK |
| 2 | Layer 2 regression, deductive replay, bounded model checking | **Active in CI (Kani `19/19` + Creusot `100%`)** — Kani **`19/19` real-code symbolic** (`kernel 11/11 + adapter 3/3 + cuda 5/5`); Creusot frontend green (`0` errors, **`0/0` warnings locked**, zero `extern_spec!`), **`185/185` `.coma` files proved (`100%`, `0` unproved; `185/189` on disk; `99` non-derive `.coma`, `83` contracted non-derive fns)**, `185` replayed `.json` sessions (`0/0` `#[trusted]`), CI `creusot-replay` enabled |
| 3 | Symbolic host equivalence + Faial DRF + live-GPU validation + **CPU↔GPU bitwise parity** | **Active in CI (emulation + `ExprDag` + Faial DRF + parity)** — `6/6` transport `.cu` (`10` `__global__`), C++20 host emulation (`407` checks, `40+40` CTA schedules), **`8/8` symbolic `ExprDag` + `16/16` (`100%`) mutation-kill**, `make faial-drf` (`6/6` `.cu`, CI `faial-drf`), `cudarc` dynamic FFI (`--features cuda`), and `27/27` (`28/28` CUDA) parity tests (`96 B/n` SoA, `0` mismatches, `0` ULP); live-GPU `compute-sanitizer` remains hardware-gated |
| 4 | Formatting, rustdoc, warning-free builds, `unsafe`/`#[trusted]` discipline | **Active (local + CI)** — `fmt-check`, `clippy -D warnings`, `doc-check` (`RUSTDOCFLAGS="-D warnings"`), `#[trusted]` (`0/0`), Creusot warnings (`0/0`), coverage (`85.94%`), and status-claim drift locks enforced |
| 5 | Honest TCB, hypotheses & caveat alignment | **Active** — caveats, hypothesis matrix, and threat model published in [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md) |
| 6 | Standalone workspace & CI gate | **Active (9 CI jobs in `ci-gate`)** — standalone crates.io builds (zero sibling path deps), native HDF5 on Ubuntu/macOS, `rocq-replay` container, Kani (`19/19` real-code symbolic harnesses across all 3 crates), `creusot-replay` (`185/185`), `opgraph` (`407` emulation + `8/8` `ExprDag` + `16/16` mutation-kill), `faial-drf` (`6/6`), MSRV `1.89.0`, `hygiene`, and pure-Rust `windows-check` wired into `ci-gate` |

## Gate Details

### Gate 1 — Zero Unapproved Axioms, Locked Dependencies, Fresh Bridge Map

- **Commands:** `make rocq`, `make check-axioms`, `make check-axioms-strict`,
  `make check-assumptions`, `make check-rocq-switch`, `make check-bridge-map`.
- **Live status:** All `7` modules in `rocq/theories/` contain code-position
  `Qed.` proofs (`156` `Qed.` total, `0` `Admitted`, `0` custom axioms). Both
  `check_rocq_axioms.sh` and `check_rocq_axioms.sh --strict` are green and
  wired into `make check-all`.
- **Assumptions audit:** `make check-assumptions` compiles fresh closed and
  Flocq audit theories and verifies all **`84/84` audited theorems**: **`72`
  closed** under the global context (pure `Z`/`Q`/`nat`) and **`12`
  stdlib-classical** (Flocq `R`-based `binary64` theorems `MC-XS-3` and
  `MC-RED-2` using only standard Rocq stdlib classical-reals axioms, `0`
  custom axioms).
- **Opam switch lock:** `scripts/check_rocq_switch.sh` always enforces the
  `10/10` mandatory base packages matching `ghcr.io/atome-project/rocq:9.3.1`
  byte-for-byte, and automatically verifies the `14` optional
  `mathcomp-analysis` packages (`24/24` total) whenever
  `rocq-mathcomp-analysis` is installed locally or
  `ATOME_REQUIRE_MATHCOMP_ANALYSIS=1` is set.
- **CI execution:** `.github/workflows/ci.yml` runs `rocq-replay` directly
  inside `ghcr.io/atome-project/rocq:9.3.1` with `ATOME_REQUIRE_ROCQ=1`
  (fail-closed).
- `check_bridge_map.sh` verifies all `36` [`BRIDGE-MAP.md`](BRIDGE-MAP.md)
  rows reference existing artifacts and have unique IDs.

### Gate 2 — Layer 2 Regression, Deductive Replay, Bounded Model Checking

- **Commands:** `make kani`, `make creusot-frontend`,
  `make check-creusot-warnings`, `make creusot`, `cargo test --workspace`,
  `cargo clippy --workspace --all-targets -- -D warnings`.
- **Workspace test suite:** **`263` tests passing** (`221` unit/integration
  + `42` doc-tests, `0` failed), plus `8` standalone `opgraph` `ExprDag` /
  mutation-kill tests — covering offline ACE-vs-HDF5 cross-validation
  (`u238_300k.ace` vs `bundle.h5`: `2,155` points, `max_rel_diff = 9.96e-10
  < 1e-8`), MF=4/5/6/URR collision physics, Tier 3 fusion TBR/KERMA tallies,
  multi-region analog-vs-Woodcock delta-tracking parity, Tier 1 ICSBEP +
  Tier 2 Superphénix 9-state builders, and `27/27` (`28/28` CUDA)
  emulation/parity tests.
- **Kani (`19/19` real-code symbolic harnesses):** `11/11` in `atome-mc-kernel`,
  `3/3` in `atome-mc-adapter`, and `5/5` in `atome-mc-cuda` (`19/19` total;
  zero toy/concrete harnesses).
- **Creusot (`185/185` proved, `100%`):** `cargo creusot init`
  is complete (`why3find.json`, Alt-Ergo / Z3 / CVC5 configured).
  `make creusot-frontend` (`cargo creusot -p atome-mc-kernel --dry-run-why3find`)
  passes with `0` errors and its warning census is locked at **`0/0`** by
  `scripts/check_creusot_warnings.sh` (in `make check-all`). Full prove
  census: **`185/185` `.coma` files proved (`100%`, `0` unproved;
  `185/189` on disk** with `4` derived `AssertEq` closure `.coma` files
  requiring no `.json`; **`99` non-derive algorithmic `.coma` files** and
  **`83` contracted non-derive functions**), backed by `185` replayed `.json`
  sessions in `why3find.proofs/` (`0/0` `#[trusted]`, `0` `extern_spec!`),
  and replayed live in CI `creusot-replay`.

### Gate 3 — Symbolic Host Equivalence + Faial DRF + Live-GPU Validation + Parity

- **Commands:** `ATOME_REQUIRE_CXX=1 make opgraph`, `make faial-drf`,
  `make cuda-check`, `make cuda-sanitize` (GPU hosts), parity harness
  (`atome-mc-cuda/src/parity.rs`).
- **Live status:** Both core `.cu` kernels (`2/2`, `5` `__global__`)
  pass standalone C++20 `-O2 -ffp-contract=off -Wall -Wextra -Werror`
  compilation, `407`-check C++20 host emulation (`40+40` CTA schedules),
  **`3/3` symbolic `19`-opcode `ExprDag` equivalence + `8/8` (`100%`)
  mutation-kill**, `make faial-drf` (`2/2` `.cu` files, CI
  `ghcr.io/atome-project/faial-drf:2026.12`), and `cudarc` dynamic FFI
  (`--features cuda`, pinning `NVRTC_HARDENED_FLAGS`).
- **Blocking parity rule:** The CPU↔GPU bitwise parity harness is a blocking
  gate (`0` mismatches, zero tolerance). No GPU result may be cited while it
  fails.

### Gate 4 — Formatting, Rustdoc, Warning-Free Builds & Discipline Locks

- **Commands:** `make fmt-check` (`rustfmt` + 90-col Rust + 79-col CUDA +
  80-col Rocq + `#[trusted]` count lock), `make clippy`, `make doc-check`
  (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`),
  `make check-creusot-warnings`, `make check-status-claims`,
  `make check-coverage`.
- **Active locks:**
  - Workspace lint wall mirrored from `atome-core` (`-D warnings` in CI);
    `unsafe_code = "deny"` workspace-wide and `#![forbid(unsafe_code)]` in
    `atome-mc-kernel`.
  - `#[trusted]` count locked at `0/0` by `scripts/check_trusted_count.sh`.
  - Creusot frontend warning census locked at **`0/0`** by
    `scripts/check_creusot_warnings.sh` (in `make check-all`).
  - Workspace line-coverage floor locked at `85.94%` by
    `scripts/check_coverage_floor.sh` (`make check-coverage`, one-sided).
  - Governance & onboarding doc claims drift-locked against live-measured
    `Qed.` (`156`), audited theorems (`84`), Kani (`19/19`), bridge-map
    rows (`36`), coverage floor (`85.94%`), Creusot `.coma` total (`189`),
    and Creusot warning lock (`0/0`) by `scripts/check_status_claims.sh`
    (in `make check-all` and CI).
- **Mutation testing (`cargo-mutants` v27.1.0):** Run directly against any
  workspace crate (`cargo mutants -p atome-mc-data -j 4`; `mutants.out/` and
  `mutants.out.old/` are gitignored, and with zero sibling cross-repo path
  dependencies no temporary symlink workaround is needed).
  - **`ace.rs` (`AsciiAceReader` + `PathCrossValidator`, 2026-12-26):**
    **`98.4%` kill rate** — `241/245` viable mutants caught (`259` total:
    `241` caught, `4` missed [2 defense-in-depth `jxs==0` checks already
    enforced downstream by `xss_slice`, 2 multi-field `NXS(9..=11)` clauses],
    `14` unviable, `0` timeouts).
  - **`bundle.rs` / `xs.rs` / `schema.rs` baseline (2026-12-25):**
    `400`-mutant suite recorded `267` caught / `89` missed / `36` unviable /
    `8` timeouts, with `verify_file_streaming` hardened to `2/2` caught / `0`
    missed; remaining survivors are primarily `JsonCursor` branches,
    equivalent fast-path fallbacks in `xs.rs`, and `4` test-helper `approx`
    functions.

### Gate 5 — Honest TCB, Hypotheses & Caveat Alignment

- [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md) records the trust matrix, six
  explicit non-goals, per-module hypothesis-preservation table, semantic seam
  contracts, and six mandatory mathematical/statistical caveats.
- Review requirement: any PR adding a theorem row to
  [`BRIDGE-MAP.md`](BRIDGE-MAP.md) must verify its hypothesis and caveat
  coverage in [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md).

### Gate 6 — Standalone Workspace & CI Gate

- `.github/workflows/ci.yml` aggregates nine jobs into one required
  `ci-gate`:
  - `fast-checks` (`ubuntu-latest`, `macos-latest` with native HDF5):
    `rustfmt`, style scripts, `check_trusted_count`, `check_bridge_map`,
    `check_status_claims`, `clippy -D warnings`, `rustdoc -D warnings`,
    `cargo test --workspace` (`263` tests), and `cargo check -p atome-mc
    --features cuda`.
  - `rocq-replay` (`ghcr.io/atome-project/rocq:9.3.1`): `check-rocq-switch`
    (`10/10`), `make rocq`, `check-axioms-strict`, `check-assumptions`
    (`84/84`), `check-bridge-map`.
  - `layer2` (`ubuntu-latest` + native HDF5): Kani `0.68.0` (`19/19`
    real-code symbolic harnesses across all 3 library crates).
  - `creusot-replay` (`ghcr.io/atome-project/creusot-why3:0.16`):
    `make creusot` (`185/185` proved, `0` unproved) +
    `make check-creusot-warnings` (`0/0`).
  - `opgraph` (`ubuntu-latest` + `clang` + Rust): standalone C++20 syntax
    check of both core `.cu` kernels (`2/2`) + `407`-check host emulation
    (`40+40` CTA schedules) + `3/3` symbolic `ExprDag` & `8/8` (`100%`)
    mutation-kill (`ATOME_REQUIRE_CXX=1 make opgraph`).
  - `faial-drf` (`ghcr.io/atome-project/faial-drf:2026.12`): `make
    faial-drf` (`ATOME_REQUIRE_FAIAL=1`, both core `.cu` kernels).
  - `hygiene` (`ubuntu-latest`): `shellcheck -S error scripts/*.sh`, `cargo
    deny check`, `cargo machete`.
  - `msrv` (`ubuntu-latest` + native HDF5): Rust `1.89.0` workspace check.
  - `windows-check` (`windows-latest`): pure-Rust crates (`atome-mc-kernel`,
    `atome-mc-adapter`; HDF5-linked crates are covered on Linux and macOS).
- **External dependencies:** Standalone crates.io workspace (zero sibling
  path dependencies). Active external crates: `creusot-std` (`0.16`),
  `hdf5-metno` (`0.15`), `sha2` (`0.10`), `thiserror` (`2`), optional
  `cudarc` (`0.19.10`, `--features cuda`, `dynamic-loading`), plus native
  system `libhdf5` (`pkg-config`) on Linux and macOS.
