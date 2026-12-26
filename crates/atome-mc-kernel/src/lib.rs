// SPDX-License-Identifier: MIT

//! # atome-mc-kernel — verified Monte Carlo substrate
//!
//! Creusot/Kani-targeted, physics-light kernels for continuous-energy
//! Monte Carlo transport. Every operation in this crate is deterministic
//! and replayable: given identical inputs and counter-based random streams,
//! results are bit-identical across runs and across CPU/GPU execution.
//!
//! ## Modules
//!
//! - [`error`]: manual `Display`/`Error` type (Creusot-compatible, no proc-macros).
//! - [`geometry`]: CSG surfaces, boolean cell algebra, hexagonal pin indexing.
//! - [`tracking`]: ray-to-boundary queries, cell search, particle typestate.
//! - [`rng`]: counter-based `SplitMix64` PRNG and disjoint stream allocation.
//! - [`search`]: binary-search energy brackets, linear and log-log interpolation.
//! - [`compact`]: deterministic prefix-sum queue compaction and stable gather.
//! - [`estimator`]: track-length, collision, and surface-current accumulators.
//! - [`woodcock`]: delta-tracking steps, pointwise-max majorants, hybrid zones.
//!
//! ## Verification contract
//!
//! - `#![forbid(unsafe_code)]`, `#![deny(clippy::indexing_slicing)]`, zero trusted.
//! - The `f64 -> int` quantization boundary (hex `locate` / `cube_round` /
//!   multi-cell lattice tracker) lives in `atome-mc-adapter` so this crate stays
//!   free of `FloatToInt` casts that Creusot 0.16 cannot translate.
//! - Creusot 0.16 contracts (`#[requires]`, `#[ensures]`, `#[invariant]`,
//!   `Invariant`, `DeepModel`) live inline; frontend is green (0 errors,
//!   56/56 `f64` extern warnings) with 176/198 Why3 `.coma` files proved
//!   (all 22 remaining unproved files sit on the honest `f64` extern boundary).
//! - Kani: 9/9 bounded harnesses verified workspace-wide (8 in this crate + 1 in
//!   `atome-mc-transport`).
//! - Rocq Layer 1: 156 `Qed.`, zero `Admitted` across 7 theories
//!   (`rocq/theories/L1_MC_*.v`; see `doc/BRIDGE-MAP.md`).
//!
//! ## Note on doc-tests
//!
//! Runnable examples live in each module's top-level documentation (`geometry`,
//! `tracking`, `rng`, `search`, `compact`, `estimator`, `woodcock`).

#![forbid(unsafe_code)]
// Creusot's expansion drops doc attributes at derive sites (spurious
// `missing_docs` warnings under `cargo creusot` only); normal builds
// keep the workspace `missing_docs` wall enforced by clippy -D warnings.
#![cfg_attr(
    creusot,
    allow(
        missing_docs,
        reason = "creusot drops doc attrs; normal builds keep the wall"
    )
)]
// Layer-2 discipline (`atome-core/layer2_rust/simd_lane`): no slice
// indexing without a proof-backed or structurally-checked bound. Every
// indexing site carries a scoped `#[allow(clippy::indexing_slicing, ...)]`
// citing the Creusot or structural invariant that guarantees the bound.
#![deny(clippy::indexing_slicing)]

// - numeric helpers section                                                          - //

/// Converts a `u64` counter to `f64` without an `as` cast.
///
/// The high and low 32-bit words are exactly representable, and their
/// power-of-two recombination rounds once to the nearest `f64`. Counts
/// through `2^53` are therefore exact; larger counts have the usual
/// `f64` spacing. This helper is scoped to diagnostic counters and tally
/// normalization, not to physics quantities.
#[inline]
#[must_use]
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size [u8; 8] from u64::to_le_bytes; indices 0..8 in bounds"
)]
pub fn count_to_f64(value: u64) -> f64 {
    // Little-endian split extracts exact low/high 32-bit words without
    // `as` casts or fallible `try_from` conversions.
    let bytes = value.to_le_bytes();
    let low = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let high = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

// - modules section                                                                  - //

pub mod compact;
pub mod error;
pub mod estimator;
pub mod geometry;
pub mod rng;
pub mod search;
pub mod tracking;
pub mod woodcock;

#[cfg(kani)]
mod kani_harnesses;
