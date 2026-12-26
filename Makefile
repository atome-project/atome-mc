# SPDX-License-Identifier: MIT
# atome-mc Makefile — mirrors atome-core/atome-nuclear target conventions.
# NOTE: targets do not pass --locked while Cargo.lock stays gitignored pre-1.0.
# Consider committing the lockfile at 1.0.0-rc (MC-7), mirroring
# atome-nuclear's binary-crate policy.
ROCQ_SWITCH ?= atome-rocq

.PHONY: help build test clippy doc-check fmt fmt-check check-all creusot creusot-prove creusot-frontend kani rocq \
        rocq-clean check-axioms check-axioms-strict check-assumptions \
        check-rocq-switch check-bridge-map check-trusted check-creusot-warnings check-coverage check-status-claims opgraph cuda-check \
        cuda-sanitize deny machete nextest msrv-check semver-check cov careful \
        package-check

help:
	@echo "atome-mc Makefile targets:"
	@echo "  build                Build the workspace"
	@echo "  test                 Run all workspace unit tests and doc-tests"
	@echo "  clippy               Workspace clippy with -D warnings"
	@echo "  doc-check            Workspace rustdoc build with RUSTDOCFLAGS='-D warnings'"
	@echo "  fmt                  Format Rust sources"
	@echo "  fmt-check            rustfmt + 90-col Rust/TOML + 79-col CUDA + 80-col Rocq + trusted lock"
	@echo "  rocq                 Build rocq/theories/*.v via the $(ROCQ_SWITCH) opam switch"
	@echo "  rocq-clean           Remove compiled Rocq build output under rocq/"
	@echo "  check-axioms         Fail closed on code-position Admitted/admit./Abort./Axiom/..."
	@echo "  check-axioms-strict  Same, plus require code-position Qed. in every .v"
	@echo "  check-assumptions    Print Assumptions audit on all 84 headline theorems"
	@echo "  check-rocq-switch    Verify installed opam packages (10 mandatory + 14 optional analysis)"
	@echo "  check-bridge-map     Verify doc/BRIDGE-MAP.md theorem-to-artifact bijection"
	@echo "  check-trusted        Verify the #[trusted] count lock in crates/"
	@echo "  check-creusot-warnings  Lock the Creusot frontend warning census (only falls)"
	@echo "  check-coverage         One-sided line-coverage floor lock (llvm-cov, slow)"
	@echo "  check-status-claims    Doc status claims vs live-measured values (drift lock)"
	@echo "  creusot              Replay Creusot proofs in atome-mc-kernel (local-only until 22 files close)"
	@echo "  creusot-prove        Full Creusot prove run (attempts all goals, stores proofs)"
	@echo "  creusot-frontend     Fast Creusot compile check (--dry-run-why3find, no prover)"
	@echo "  kani                 Run all 9 Kani harnesses (kernel 8 + transport 1)"
	@echo "  opgraph              Compile and run C++20 host emulation on all 6 .cu kernels (479 checks)"
	@echo "  cuda-check           Feature-gated CUDA check, clippy, and emulation tests"
	@echo "  cuda-sanitize        compute-sanitizer on GPU hosts (MC-5)"
	@echo "  deny                 cargo-deny policy check"
	@echo "  machete              Unused dependency check"
	@echo "  nextest              cargo-nextest + doc-tests"
	@echo "  msrv-check           Verify rust-version = 1.89"
	@echo "  semver-check         API compatibility check (informational pre-1.0)"
	@echo "  cov                  lcov coverage report"
	@echo "  careful              Extra nightly stdlib/UB assertions"
	@echo "  package-check        crates.io packaging (activates at MC-7; publish=false today)"
	@echo "  check-all            Run all fast local verification gates"

build:
	cargo build --workspace

test:
	cargo test --workspace

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

doc-check:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check
	./scripts/check_rust_style.sh
	./scripts/check_cuda_style.sh
	./scripts/check_rocq_style.sh
	./scripts/check_trusted_count.sh

rocq:
	@if command -v dune >/dev/null 2>&1 && command -v rocq >/dev/null 2>&1; then \
		cd rocq && dune build; \
	elif command -v opam >/dev/null 2>&1 && opam switch list --color=never --short 2>/dev/null | grep -qx "$(ROCQ_SWITCH)"; then \
		cd rocq && opam exec --switch="$(ROCQ_SWITCH)" -- dune build; \
	else \
		echo "error: neither 'dune'+'rocq' in PATH nor opam switch '$(ROCQ_SWITCH)' found."; \
		echo "Provision the isolated switch (see rocq/README.md) before 'make rocq'."; \
		exit 1; \
	fi

rocq-clean:
	rm -rf rocq/_build
	find rocq -type f \( -name '*.vo' -o -name '*.vok' -o -name '*.vos' -o -name '*.glob' -o -name '.*.aux' \) -delete

check-axioms:
	./scripts/check_rocq_axioms.sh

check-axioms-strict:
	./scripts/check_rocq_axioms.sh --strict

check-assumptions:
	ROCQ_SWITCH="$(ROCQ_SWITCH)" ./scripts/check_rocq_assumptions.sh

check-rocq-switch:
	ROCQ_SWITCH="$(ROCQ_SWITCH)" ./scripts/check_rocq_switch.sh

check-bridge-map:
	./scripts/check_bridge_map.sh

check-trusted:
	./scripts/check_trusted_count.sh

check-creusot-warnings:
	./scripts/check_creusot_warnings.sh

check-coverage:
	./scripts/check_coverage_floor.sh

check-status-claims:
	./scripts/check_status_claims.sh

creusot-frontend:
	@if command -v cargo-creusot >/dev/null 2>&1 && grep -qE '^[^#]*creusot-std' crates/atome-mc-kernel/Cargo.toml; then \
		cargo creusot -p atome-mc-kernel --dry-run-why3find; \
	else \
		echo "note: Creusot frontend check skipped (cargo-creusot not installed)."; \
	fi

creusot-prove:
	@if command -v cargo-creusot >/dev/null 2>&1 && grep -qE '^[^#]*creusot-std' crates/atome-mc-kernel/Cargo.toml; then \
		cargo creusot -p atome-mc-kernel; \
	else \
		echo "note: Creusot prove skipped (cargo-creusot not installed)."; \
	fi

creusot:
	@if command -v cargo-creusot >/dev/null 2>&1 && grep -qE '^[^#]*creusot-std' crates/atome-mc-kernel/Cargo.toml; then \
		cargo creusot --replay -p atome-mc-kernel; \
	else \
		echo "note: Creusot replay skipped (cargo-creusot not installed);"; \
		echo "      replay activates once MC-1b contracts land and proofs are committed."; \
	fi

kani:
	@if command -v cargo-kani >/dev/null 2>&1; then \
		cargo +stable kani -p atome-mc-kernel --output-format terse; \
		cargo +stable kani -p atome-mc-transport --output-format terse; \
	else \
		echo "note: cargo-kani not installed; skipping Kani check"; \
	fi

opgraph:
	@if command -v clang++ >/dev/null 2>&1; then \
		mkdir -p opgraph/build; \
		for f in crates/atome-mc-cuda/kernels/*.cu; do \
			clang++ -x c++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -fsyntax-only "$$f"; \
		done; \
		clang++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread \
			opgraph/cpp/mc_cuda_emulation_test.cpp -o opgraph/build/mc_cuda_emulation_test; \
		./opgraph/build/mc_cuda_emulation_test; \
	elif [ "$${ATOME_REQUIRE_CXX:-0}" = "1" ]; then \
		echo "error: clang++ not found (ATOME_REQUIRE_CXX=1)" >&2; \
		exit 1; \
	else \
		echo "note: clang++ not installed; skipping opgraph C++20 host emulation suite"; \
	fi

cuda-check:
	cargo check -p atome-mc --features cuda
	cargo clippy -p atome-mc --all-targets --features cuda -- -D warnings
	cargo test -p atome-mc-cuda

cuda-sanitize:
	@if command -v compute-sanitizer >/dev/null 2>&1; then \
		echo "compute-sanitizer suite activates at MC-5 on GPU hosts"; \
	else \
		echo "note: compute-sanitizer not found (GPU hosts only); activates at MC-5"; \
	fi

deny:
	@if command -v cargo-deny >/dev/null 2>&1; then \
		cargo deny check; \
	else \
		echo "note: cargo-deny not installed; skipping"; \
	fi

machete:
	@if command -v cargo-machete >/dev/null 2>&1; then \
		cargo machete; \
	else \
		echo "note: cargo-machete not installed; skipping"; \
	fi

nextest:
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		cargo nextest run --workspace; \
		cargo test --doc --workspace; \
	else \
		echo "note: cargo-nextest not installed; falling back to cargo test"; \
		cargo test --workspace; \
	fi

msrv-check:
	@if command -v cargo-msrv >/dev/null 2>&1; then \
		cargo msrv verify; \
	else \
		echo "note: cargo-msrv not installed; skipping"; \
	fi

semver-check:
	@if command -v cargo-semver-checks >/dev/null 2>&1; then \
		cargo semver-checks check-release; \
	else \
		echo "note: cargo-semver-checks not installed; skipping"; \
	fi

cov:
	@if command -v cargo-llvm-cov >/dev/null 2>&1; then \
		cargo llvm-cov --workspace --lcov --output-path lcov.info; \
	else \
		echo "note: cargo-llvm-cov not installed; skipping"; \
	fi

careful:
	@if cargo careful --version >/dev/null 2>&1; then \
		cargo careful test --workspace; \
	else \
		echo "note: cargo-careful not installed; skipping"; \
	fi

package-check:
	@echo "note: all atome-mc crates are publish = false until 1.0.0-rc (MC-7)."
	@echo "cargo package --workspace activates at MC-7 (toward-pub.md item C pattern)."

check-all: fmt-check clippy doc-check test check-axioms check-axioms-strict check-bridge-map check-trusted deny machete creusot-frontend check-creusot-warnings check-status-claims
	@echo "check-all: all fast verification gates green."
