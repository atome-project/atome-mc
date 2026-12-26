// SPDX-License-Identifier: MIT

//! # atome-mc-transport — CPU reference transport
//!
//! History-based continuous-energy Monte Carlo transport: the auditable
//! gold reference that the CUDA backend (`atome-mc-cuda`) must match bitwise
//! on fixed seeds.
//!
//! ## Modules
//!
//! - [`error`]: manual `McTransportError` domain error type.
//! - [`history`]: fixed-source analog and Woodcock delta-tracking history
//!   loops (`CpuTransport`), run context, batch diagnostics, and estimator
//!   scoring.
//! - [`collision`]: collision channel sampling, fission multiplicity, exact
//!   two-body MF=4 elastic kinematics, discrete inelastic level scattering,
//!   MF=5 Watt/tabular fission spectra, and URR probability-table sampling.
//! - [`eigenvalue`]: power iteration (`EigenvalueController`), deterministic
//!   bank resampling, and Shannon entropy diagnostics.
//! - [`tally`]: `BatchTally`, two-pass batch statistics, and Wilks 95/95
//!   order-statistic upper bounds.
//! - [`source`]: external source distributions (`Point`, `Beam`).
//! - [`woodcock`]: `MaterialTotalXs`, `MultiRegionTotalXs`, `RegionMap`, and
//!   majorant builders bridging `atome-mc-data` to `atome-mc-kernel::woodcock`.
//!
//! ## Determinism & verification
//!
//! All randomness derives from counter-based streams in `atome-mc-kernel::rng`
//! (`(batch, history)` disjoint ranges), so results are bit-reproducible
//! regardless of execution order. Rocq Layer 1 proves estimator unbiasedness,
//! Wilks order-statistic coverage, and Woodcock rejection (`156 Qed.`, `0 Admitted`);
//! Kani harness `check_eigenvalue_cycle_terminates` bounds power-iteration exits.

// - modules section                                                                  - //

pub mod collision;
pub mod eigenvalue;
pub mod error;
pub mod history;
pub mod source;
pub mod tally;
pub mod woodcock;

#[cfg(kani)]
mod kani_harnesses;
