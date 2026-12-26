# atome-mc-data

Continuous-energy (CE) nuclear data for `atome-mc`: Schema `3.0.0-ce`
validation, SHA-256-sealed HDF5 bundle ingestion, unionized-grid cross-section
lookup, analytic toy benchmarks, and independent ACE qualification traits.

## Two ingestion paths (data-independence safeguard)

| Path | Module | Status |
| :--- | :--- | :--- |
| `atome-ndgen` HDF5 bundle (Schema `3.0.0-ce`, SHA-256-sealed) | `bundle` | **Active** — supports `<path>.sha256` sidecars and sibling `manifest.json` (`"bundle_sha256"` / `"sha256"`), validates AWR positivity, cross-checks ZAI datasets, sorts temperatures ascending, and rejects duplicates/unsupported groups |
| Independent ASCII ACE parsing | `ace` | **Active** — `AsciiAceReader` parses legacy 1.0 and modern `2.0.0`/`2.0.1` ASCII Type-1 CE neutron ACE tables with checked `NXS`/`JXS`/`XSS` offsets, zero-padded partial-grid reactions (`IE`/`NE`), and fail-closed rejection of unsupported blocks (`NU`, `AND`, `DLW`, `LUNR`, photon/secondary blocks); `PathCrossValidator` cross-validates `MT 1/2/18/102` against `Hdf5BundleReader` on SHA-256-sealed offline fixtures (`U-238` vs `bundle.h5`, `Fe-56` non-fissile); external 8-nuclide library qualification awaits external ACE files |

## Modules

| Module | Provides |
| :--- | :--- |
| `error` | `McDataError` (`thiserror` derive; non-Creusot crate) |
| `schema` | Schema `3.0.0-ce` types (`NuclideCe`, `TemperatureTable::new`, `TemperatureTable::sample_urr_total_xs`, `ReactionChannel`, `ProbabilityTable::sample_band`, `SecondaryDist`) |
| `bundle` | `Hdf5BundleReader` (safe `hdf5-metno` API, zero `unsafe`) + SHA-256 provenance verification |
| `ace` | `AsciiAceReader` (independent ASCII Type-1 ACE parser) and `PathCrossValidator` (`CrossValidate`) |
| `xs` | `TableLookup` micro/macro xs via verified `atome-mc-kernel::search`, `union_grid`, `macro_xs_on_grid` |
| `toy` | Fictitious constant-xs datasets (absorber / scatterer / fissile with analytic `k_inf`) for deterministic benchmarks |

Lookups route through `atome-mc-kernel::search` (Rocq `L1_MC_XsSearch.v`). Zero
`unsafe` code is used in this crate.
