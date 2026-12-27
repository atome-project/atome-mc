# atome-mc-kernel

Creusot/Kani-targeted Monte Carlo substrate for `atome-mc`.
Deterministic, physics-light, allocation-careful kernels that every other crate
in the workspace builds on.

## Verification posture

- **Memory & bounds safety:** `#![forbid(unsafe_code)]`,
  `#![deny(clippy::indexing_slicing)]` (every indexing site carries a scoped
  allow citing its bounding invariant), and `0` `#[trusted]` annotations.
- **Quantization boundary:** `f64 -> int` hex-lattice queries (`locate`,
  `cube_round`, `distance_to_cell_boundary`, `LatticeTracker`) live in
  `atome-mc-adapter` so this crate stays free of `FloatToInt` casts that
  Creusot 0.16 cannot translate.
- **Deductive proofs (Creusot 0.16):** frontend green (`0` compile errors,
  `0/0` locked warnings), `185/185` `.coma` files proved (`100%`, `0`
  unproved; `185/189` on disk with `4` derived `AssertEq` closures) in
  `verif/atome_mc_kernel_rlib/` (`185` replayed `.json` sessions in
  `why3find.proofs/`).
- **Bounded model checking (Kani):** `11/11` kernel harnesses verified
  (`19/19` workspace-wide with `atome-mc-adapter` `3/3` and `atome-mc-cuda`
  `5/5`).
- **Mathematical proofs (Rocq Layer 1):** `156 Qed.` / `0 Admitted` across
  `rocq/theories/` (tracked in `../../doc/BRIDGE-MAP.md`).

## Modules

| Module | Provides | Verification links |
| :--- | :--- | :--- |
| `error` | `McError` (manual `Display`/`Error`, Creusot-compatible) | Creusot (`DeepModel`) |
| `geometry` | CSG surfaces (`Plane`, `Sphere`, `Cylinder`), cell algebra, `slab_x`/`sphere`/`hex_cell`, `HexLattice` `cell_id` + ring/sector bijections | Kani (`check_hex_bijection_roundtrip`, `check_cell_eval_terminates`), Creusot |
| `tracking` | `CsTracker` ray-to-boundary & surface crossing, `ParticleState` typestate, crossing budget | Kani (`check_track_loop_terminates`) |
| `rng` | Counter-based `SplitMix64` PRNG, checked `StreamAllocator` disjoint ranges | Rocq `L1_MC_Prng.v`, Kani (`check_stream_allocator_disjoint`), Creusot |
| `search` | Binary-search `Bracket` (`GridSearch`), linear + log-log interpolation | Rocq `L1_MC_XsSearch.v`, Kani (`check_bracket_symbolic_grid`) |
| `compact` | Checked prefix-sum `Compactor::plan` and stable `apply` | Rocq `L1_MC_Compaction.v`, Kani (`check_compact_symbolic_flags`, `check_compact_apply_concrete`) |
| `estimator` | `TallyStore` for track-length, collision, and signed surface-current tallies | Rocq `L1_MC_Estimators.v`, Creusot |
| `woodcock` | One-step `DeltaTracker`, `Majorant::from_tables`, `TrackingZone` | Rocq `L1_MC_Woodcock.v`, Kani (`check_delta_step_decisions`), Creusot |

See `../../doc/PROOF-LAYERS.md` and `../../doc/BRIDGE-MAP.md` for full proof
mapping and TCB boundaries.
