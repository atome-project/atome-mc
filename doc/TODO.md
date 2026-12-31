# Implementation TODO — `atome-mc`

Open items for **`atome-mc`** (physics-agnostic `3`-crate verified Monte Carlo substrate). Domain-specific solvers live in `atome-nuclear/crates/atome-continuous-mc` and `atome-astro/crates/atome-astro-rt`.

For milestone status, see [`ROADMAP.md`](ROADMAP.md); for verification obligations, see [`PROOF-LAYERS.md`](PROOF-LAYERS.md) and [`BRIDGE-MAP.md`](BRIDGE-MAP.md); for numeric pass/fail gates, see [`VALIDATION-THRESHOLDS.md`](VALIDATION-THRESHOLDS.md).

---

## Completed Baseline (`0.2.0`)

- **Layer 1 (Rocq 9.3.1):** **`156` `Qed.`** across all `7` modules, `0` `Admitted`, **`84/84` audited theorems** (`72` closed + `12` Flocq stdlib-classical, `0` custom axioms), enforced via `ghcr.io/atome-project/rocq:9.3.1`.
- **Layer 2 (Kani + Creusot):** **`19/19` Kani harnesses** (`kernel 11 + adapter 3 + cuda 5`); Creusot **`185/185` `.coma` files proved (`185/189` on disk)**, `0/0` warnings, `0/0 #[trusted]`, enforced via `ghcr.io/atome-project/creusot-why3:0.16`.
- **Layer 3 (CUDA substrate):** Dynamic `cudarc` FFI (`--features cuda`), `2/2` core `.cu` kernels (`compact_queue.cu`, `reduce_tallies.cu`), `407` C++20 checks, `3/3` symbolic `ExprDag` + `8/8` mutation-kill, `make faial-drf` clean, and L4 (`sm_89`) silicon certified (`compute-sanitizer` 4-tool clean + Pass 2 GPU microbench archived).
- **Offline CPU/transport tracks (`MC-1`–`MC-7`):** `atome-mc-kernel` (`SplitMix64`, CSG, `Tracker`, `BracketSearch`, `TallyStore`, `Majorant`, `Compactor`), `atome-mc-adapter` (`HexLattice`), `atome-mc-cuda` (`96 B/n` SoA + `BitwiseParityHarness`), plus downstream `atome-continuous-mc` Schema `3.0.0-ce` HDF5/ACE readers, Tier 1–3 decks, and MF=6 fusion physics.

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
make check-all
make cuda-check
ATOME_REQUIRE_CXX=1 make opgraph
```

---

## Remaining Open Items

### Upstream Reuse & External `JEFF-3.3` / `JEFF-4.0` Validation
- [ ] Reuse `atome-core` verified contracts (`C2`, `C16`, `C17`/`C23`, `C19`) after `atome-core` publishes to crates.io.
- [ ] **Tier 0 (`MC-2`):** Pass `8`-nuclide real `JEFF-3.3` cross-validation (`U-238`, `Pu-239`, `U-235`, `Na-23`, `Fe-56`, `B-10`, `Li-6`, `Li-7`) between `AsciiAceReader` and `atome-ndgen` Schema `3.0.0-ce`.
- [ ] **Tier 1 (`MC-4`):** Run real `JEFF-3.3` ICSBEP benchmarks (`|Delta k| <= 10 pcm` vs OpenMC `0.15.3`) and archive fixtures in `atome-results`.
- [ ] **Tier 2 (`MC-6`):** Run `7` hom + `2` het Superphénix states vs VPS OpenMC CE (`<= 2–4 pcm` hom, `<= 5 pcm` het, pin RMS `<= 0.5%`) and capture Blackwell `sm_120` (+ optional `H100`) `ncu` roofline.
- [ ] **Tier 3 (`MC-7`):** Run dual-oracle mode (`N >= 3` releases, `<= 2 sigma`), validate `JEFF-4.0` fusion (`|Delta TBR| <= 0.002`, heating `<= 0.5%`), finalize Paper 3, and tag `1.0.0`.
- [ ] **Post-`1.0` (`MC-8`):** On-device CRAM-16 MC depletion, DAGMC ray tracing, photon/electron transport, multi-GPU scaling, and on-the-fly Doppler broadening.
