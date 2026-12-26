// SPDX-License-Identifier: MIT

//! # atome-mc-data — continuous-energy nuclear data
//!
//! Schema `3.0.0-ce` data model, unionized-grid cross-section lookup, and two
//! independent ingestion paths:
//!
//! - [`bundle`]: SHA-256-sealed HDF5 bundles emitted by `atome-ndgen build-ce`
//!   (active production reader supporting `.sha256` sidecars and sibling
//!   `manifest.json`, with strict ZAI, AWR, and temperature invariants).
//! - [`ace`]: independent ASCII Type-1 ACE ingestion ([`ace::AsciiAceReader`])
//!   and bundle-vs-ACE cross-validation ([`ace::PathCrossValidator`]).
//!
//! ## Modules
//!
//! - [`error`]: `McDataError` domain error type (`thiserror`).
//! - [`schema`]: Schema `3.0.0-ce` validating types (`TemperatureTable::new`,
//!   URR `ProbabilityTable::sample_band`).
//! - [`bundle`]: SHA-256-verified HDF5 bundle reader (`Hdf5BundleReader`).
//! - [`ace`]: independent ASCII ACE reader (`AsciiAceReader`) and
//!   cross-validator (`PathCrossValidator`).
//! - [`xs`]: micro/macro cross-section lookup (`TableLookup`), `union_grid`,
//!   and `macro_xs_on_grid`.
//! - [`toy`]: fictitious constant-xs datasets for analytic verification tests.

// - modules section                                                                  - //

pub mod ace;
pub mod bundle;
pub mod error;
pub mod schema;
pub mod toy;
pub mod xs;

#[cfg(kani)]
mod kani_harnesses;
