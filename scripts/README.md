# `scripts/` — Style and Verification Gate Checkers

Executable gates for `atome-mc`. Every script is idempotent, runs from the
repository root, and exits non-zero on violation. Toolchain-dependent scripts
skip with an informative note on local machines lacking optional tools and fail
closed in CI when `ATOME_REQUIRE_ROCQ=1` is set — they never fail silently.

| Script | Checks | Active |
| :--- | :--- | :--- |
| `check_rust_style.sh` | SPDX line 1 (`.rs`/`.toml`); <= 90 cols (`.rs`); `--- UNSAFE ---` -> `SAFETY:` pairing | Active (local + CI) |
| `check_cuda_style.sh` | SPDX line 1; <= 79 cols (`.cu`) | Active (local + CI) |
| `check_faial_drf.sh` | Runs `faial-drf` across all `crates/atome-mc-cuda/kernels/*.cu` (`2/2`; fails closed when `ATOME_REQUIRE_FAIAL=1`, otherwise verifies header-free, zero `atomicAdd`, balanced `/*@...@*/`) | Active (`make faial-drf` + CI `faial-drf`) |
| `check_rocq_style.sh` | SPDX line 1; <= 80 cols (`.v`); canonical 80-col banners; ASCII `<=`/`>=`; no stray build files | Active (local + CI) |
| `check_rocq_axioms.sh` | No code-position `Admitted`/`admit.`/`Abort.`/`Axiom`/`Parameter`/`Conjecture`; `--strict` requires code-position `Qed.` in every `.v` | Active (`--strict` in `check-all` + CI) |
| `check_rocq_assumptions.sh` | Fail-closed `Print Assumptions` audit on all `84/84` audited theorems (`72` closed + `12` Flocq stdlib-classical, `0` custom axioms) | Active (`make check-assumptions` + CI `rocq-replay`) |
| `check_rocq_switch.sh` | Verifies `10/10` mandatory base packages against `rocq/atome-rocq.opam.switch` (+ `14` optional `mathcomp-analysis` packages = `24/24` when installed or `ATOME_REQUIRE_MATHCOMP_ANALYSIS=1`) | Active (`make check-rocq-switch` + CI `rocq-replay`) |
| `check_bridge_map.sh` | `doc/BRIDGE-MAP.md` artifact paths exist; theorem IDs unique; row count (`36`) | Active (local + CI) |
| `check_trusted_count.sh` | `#[trusted]` count in `crates/` equals `EXPECTED` (`0/0`) | Active (local + CI) |
| `check_creusot_warnings.sh` | Locks the `atome-mc-kernel` Creusot frontend warning census (`total` + `extern`; drift in either direction fails) | Active (`make check-all` when `cargo-creusot` installed) |
| `check_coverage_floor.sh` | One-sided workspace line-coverage floor (`85.94%`, `cargo-llvm-cov`) | Active (`make check-coverage`, manual/slow) |
| `check_status_claims.sh` | Drift lock comparing live `Qed.`, audited theorem, Kani, bridge-map, coverage, Creusot `.coma`, and Creusot warning counts against governance & onboarding docs | Active (`make check-all` + CI `fast-checks`) |

## Conventions

- **Code position** for Rocq keywords means *line start* (after optional
  whitespace). Comments must never start a line with an audited keyword (see
  [`../rocq/README.md`](../rocq/README.md)).
- TOML files are SPDX-checked but not column-checked (description lines may
  exceed 90 columns, matching `atome-core` practice).
- All scripts must pass `bash -n scripts/*.sh` and `shellcheck -S error scripts/*.sh`.
- Make targets wrapping these scripts: `make fmt-check`, `make doc-check`,
  `make check-axioms`, `make check-axioms-strict`, `make check-assumptions`,
  `make check-rocq-switch`, `make check-bridge-map`, `make check-trusted`,
  `make check-creusot-warnings`, `make check-coverage`, `make check-status-claims`,
  `make faial-drf`.
