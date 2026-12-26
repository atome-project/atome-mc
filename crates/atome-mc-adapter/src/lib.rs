// SPDX-License-Identifier: MIT

//! # atome-mc-adapter — quantization adapter (`f64 -> int` boundary)
//!
//! Owns the floating-point-to-integer quantization boundary that the
//! Creusot-verified `atome-mc-kernel` must not contain (Creusot 0.16 cannot
//! translate `FloatToInt` casts). This crate is intentionally excluded from
//! `[workspace.metadata.creusot]` and mirrors `atome-core`'s
//! `atome-mesh` <-> `atome-kernel` split.
//!
//! ## Modules
//!
//! - [`lattice`]: [`lattice::LatticeQuery`] implementation for
//!   `atome_mc_kernel::geometry::HexLattice` (`locate`, `center`,
//!   `distance_to_cell_boundary`) and multi-cell [`lattice::LatticeTracker`].
//!
//! ## Verification boundary
//!
//! Verified by analytic unit tests and runnable doc-tests rather than Creusot.
//! See `doc/PROOF-LAYERS.md` and `doc/BRIDGE-MAP.md`.

// - modules section                                                                  - //

pub mod lattice;

#[cfg(kani)]
mod kani_harnesses;
