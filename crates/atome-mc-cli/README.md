# atome-mc-cli

Benchmark runner CLI and Tier 1/2/3 deck registry for `atome-mc`.

Provides the built-in benchmark deck registry and typed Tier 1 ICSBEP builders
(`atome_mc_cli::decks`), kernel smoke checks (`--self-test`), and four
deterministic CPU demos (`demo slab`, `demo eigenvalue`, `demo delta`,
`demo jezebel`) with zero external CLI dependencies. Full external `JEFF-3.3`
bundle qualification runs (`clap`/`serde` manifests) and oracle fixture export
plug straight into `decks::build_tier1_sphere_model_with_tables`.

## Commands

```text
atome-mc demo slab [--histories N] [--seed S]        # analytic absorber slab
atome-mc demo eigenvalue [--histories N] [--seed S]  # analytic infinite-medium k_inf
atome-mc demo delta [--histories N] [--seed S]       # 2-region analog vs. Woodcock parity
atome-mc demo jezebel [--histories N] [--seed S]     # Tier 1 Jezebel [toy-xs offline baseline]
atome-mc decks                                       # list registered decks
atome-mc --deck <name> --info                        # deck & Tier 1 ICSBEP metadata
atome-mc --self-test                                 # kernel smoke checks
```

## Registered benchmark tiers (`src/decks.rs`)

- **Tier 1 (ICSBEP fast criticality — typed `DeckSpec` + offline sphere builders):**
  `icbep-jezebel` (`PU-MET-FAST-001`, bare Pu-239 sphere `R = 6.3849 cm`),
  `icbep-godiva` (`HEU-MET-FAST-001`, bare U-235 sphere `R = 8.7407 cm`),
  `icbep-flattop` (`PU-MET-FAST-006`, Pu/U reflected sphere `4.5332 / 24.142 cm`),
  `icbep-zppr` (`ZPPR-LMFR-EXP-002`, fast MOX/Na assembly).
- **Tier 2 (Superphénix 9-state campaign):** 7 homogeneous (`spx-cmp`,
  `spx-c1d`, `spx-nominal`, `spx-cmp-void`, `spx-cmp-ari`, `spx-cmp-dop600`,
  `spx-cmp-dop2500`) + 2 heterogeneous (`spx-cmp-het`, `spx-cmp-het-ari`).
- **Tier 3 (14.1 MeV D-T fusion blankets):** `fusion-dt-lipb`,
  `fusion-dt-ceramic`.

Acceptance gates per deck: `../../doc/VALIDATION-THRESHOLDS.md`.
