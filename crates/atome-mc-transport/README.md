# atome-mc-transport

Auditable history-based CPU reference transport for `atome-mc`.

This crate is the **gold reference**: every history derives its random stream
exclusively from `atome-mc-kernel::rng::StreamAllocator`, so fixed-seed results
are bit-reproducible across runs and form the bitwise parity target for the
event-based CUDA backend (`atome-mc-cuda`).

## Modules

| Module | Provides |
| :--- | :--- |
| `error` | `McTransportError` (manual `Display`/`Error` retained while host-controller Creusot obligations remain open; see `src/error.rs`) |
| `history` | `CpuTransport` fixed-source analog and Woodcock delta-tracking history loops (`run_history`, `run_delta_history`, `run_delta_history_with_fission`, `run_delta_fixed_source`), `TransportContext`, `RunConfig`, track-length / collision / surface-current scoring |
| `collision` | Analog capture / elastic / fission channel sampling, constant-ν `sample_multiplicity`, exact two-body MF=4 elastic kinematics (`elastic_two_body_scatter`, isotropic/tabular/Legendre CM cosine, pole-safe `rotate_direction`), discrete inelastic level scattering (`inelastic_discrete_scatter`), MF=5 Watt & tabular CDF fission spectra (`sample_watt_spectrum`, `sample_tabular_cdf`), and URR probability-table band selection (`sample_urr_total_xs`) |
| `eigenvalue` | `EigenvalueController` power iteration, deterministic weight-proportional bank resampling, convergence checks, Shannon entropy |
| `tally` | `BatchTally` duplicate-checked registration, two-pass batch statistics, and distribution-free `wilks_upper_bound` (95/95 requires `>= 59` batches) |
| `source` | `IsotropicSource` (`Point` and `Beam` sources; `Volume` and D-T fusion planned) |
| `woodcock` | `MaterialTotalXs`, position-dependent `MultiRegionTotalXs`, `RegionMap` (multi-region slabs & concentric reflected spheres), and `MAX_DELTA_STEPS` bridging `atome-mc-data` tables to `atome-mc-kernel::woodcock` |

## Verification links

- **Rocq Layer 1 (`156 Qed.`, `0 Admitted`):** `L1_MC_Estimators.v`,
  `L1_MC_Wilks.v`, and `L1_MC_Woodcock.v`.
- **Kani (`1/1` in this crate, `9/9` workspace-wide):**
  `check_eigenvalue_cycle_terminates` bounds power-iteration cycle exits.
- **Integration tests:** analytic slab leakage (`tests/slab.rs`), one-group
  infinite-medium `k_inf` (`tests/eigenvalue.rs`), and multi-region analog vs.
  Woodcock delta-tracking parity (`tests/delta_tracking.rs`).
- **Benchmarks:** zero-dependency release harness (`benches/mc_cpu_bench.rs`).
- **Mandatory statistical caveats:** `../../doc/TCB-BOUNDARIES.md`.
