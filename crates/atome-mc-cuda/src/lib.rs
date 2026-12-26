// SPDX-License-Identifier: MIT

//! # atome-mc-cuda — native event-based CUDA backend
//!
//! Event-based Structure-of-Arrays (`SoA`) Monte Carlo transport backend for
//! NVIDIA GPUs: fixed-capacity particle banks, double-buffered event queues,
//! canonical two-pass tally reductions, fail-closed `CheckedLaunch` kernel
//! validation, six header-free C++20 `.cu` kernels, and a blocking bitwise
//! CPU↔GPU parity harness.
//!
//! ## Modules
//!
//! - [`bank`]: `SoA` [`bank::ParticleBank`] (`96 B/neutron <= 128 B/neutron`
//!   device budget, zero-reallocation `clear` and `compact_into`).
//! - [`queues`]: double-buffered [`queues::EventQueues`], canonical 256-lane
//!   two-pass reduction (`L1_MC_Reduction.v` `MC-RED-1`), energy-sorting
//!   dispatch hooks, and the six-stage host [`queues::EventEngine`].
//! - [`launch`]: [`launch::CheckedLaunch`] and [`launch::Registry`] covering
//!   all six `.cu` modules (`xs_lookup`, `advance_track`, `surface_cross`,
//!   `collision`, `compact_queue`, `reduce_tallies`) with embedded `.cu`
//!   signature and Faial DRF contract verification.
//! - [`parity`]: [`parity::BitwiseParityHarness`] and
//!   [`parity::compare_banks_bitwise`] enforcing zero-tolerance `f64::to_bits`
//!   parity on tallies and particle banks.
//!
//! ## Embedded CUDA C++20 kernels (`kernels/*.cu`)
//!
//! All six `.cu` kernels are header-free C++20 sources compatible with both
//! NVRTC (`--std=c++20 --fmad=false --ftz=false --prec-div=true
//! --prec-sqrt=true`) and host C++20 emulation (`-std=c++20 -O2
//! -ffp-contract=off -Wall -Wextra -Werror`), using `__restrict__` coalesced
//! pointers, `__ldg` read-only cache helpers, `__launch_bounds__(256, 2)`,
//! branchless binary search in `xs_lookup.cu`, zero `atomicAdd` on parity
//! paths, and balanced Faial `/*@ ... @*/` DRF annotations.
//!
//! ## Safety & determinism
//!
//! This crate enforces `#![deny(unsafe_code)]` via workspace lints (zero
//! `unsafe` in Rust). Counter-based `SplitMix64` streams, deterministic
//! prefix-sum compaction, and ascending 256-lane two-pass reductions make
//! fixed-seed transport outputs bit-reproducible across CPU reference runs,
//! energy-sorted event queues, and arbitrary CTA arrival permutations.

// - modules section                                                                  - //

pub mod bank;
pub mod launch;
pub mod parity;
pub mod queues;

#[cfg(kani)]
mod kani_harnesses;
