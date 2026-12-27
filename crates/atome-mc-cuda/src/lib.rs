// SPDX-License-Identifier: MIT

//! # atome-mc-cuda — physics-agnostic deterministic CUDA substrate
//!
//! Reusable GPU building blocks shared across Monte Carlo domains
//! (`atome-nuclear/crates/atome-continuous-mc`, `atome-astro`, and future
//! particle/radiative-transfer consumers):
//!
//! - [`bank`]: `SoA` [`bank::ParticleBank`] (`96 B/particle <= 128 B/particle`
//!   device budget, zero-reallocation `clear` and `compact_into`).
//! - [`reduce`]: canonical two-pass 256-lane `f64` reduction matching Rocq
//!   `L1_MC_Reduction.v` (`MC-RED-1`) and `kernels/reduce_tallies.cu`,
//!   bit-invariant across arbitrary CTA arrival permutations.
//! - [`launch`]: [`launch::CheckedLaunch`], [`launch::Registry`], hardened
//!   [`launch::NVRTC_HARDENED_FLAGS`], and embedded core `.cu` kernels
//!   (`compact_queue.cu`, `reduce_tallies.cu`) with signature & Faial DRF
//!   contract verification.
//! - [`driver`]: dynamic `cudarc` driver/NVRTC FFI behind `--features cuda`,
//!   GPU compute-capability provenance, and SHA-256 disk PTX cache.
//!
//! ## Safety & purity
//!
//! Default builds are 100% pure Rust (`#![deny(unsafe_code)]`, zero nuclear
//! or `libhdf5` dependencies). Under `--features cuda`, only the dynamic
//! `libcuda` / `libnvrtc` presence and version probes in [`driver`] invoke
//! FFI inside audited `UNSAFE` blocks.

#![cfg_attr(
    feature = "cuda",
    allow(
        unsafe_code,
        reason = "dynamic cudarc driver and NVRTC FFI probes in driver"
    )
)]

// - modules section                                                                  - //

pub mod bank;
pub mod driver;
pub mod launch;
pub mod reduce;

#[cfg(kani)]
mod kani_harnesses;
