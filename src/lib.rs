// SPDX-License-Identifier: MIT

//! # atome-mc — physics-agnostic verified Monte Carlo substrate
//!
//! Pure-Rust, formally verified Monte Carlo engine shared across domain
//! repositories (`atome-nuclear/crates/atome-continuous-mc` for nuclear and
//! fusion transport, `atome-astro` for astrophysics and cosmology radiative
//! transfer).
//!
//! ## Workspace architecture
//!
//! - [`kernel`]: Creusot/Kani/Rocq-targeted deterministic Monte Carlo substrate
//!   (CSG geometry, ray tracking, counter-based `SplitMix64` streams,
//!   binary-search brackets, prefix-sum compaction, estimators, Woodcock
//!   delta-tracking). `#![forbid(unsafe_code)]`; `deny(clippy::indexing_slicing)`.
//! - [`adapter`]: floating-point-to-integer quantization boundary
//!   (hex-lattice `locate`/`center`/multi-cell tracking), kept outside the
//!   Creusot-verified kernel.
//! - [`cuda`]: physics-agnostic GPU substrate (`ParticleBank` `96 B/particle`
//!   `SoA`, `CheckedLaunch`/`Registry`, dynamic `cudarc` driver/NVRTC PTX disk
//!   cache behind `--features cuda`, canonical two-pass 256-lane `f64`
//!   reductions, and core `.cu` kernels `compact_queue.cu` + `reduce_tallies.cu`).
//!
//! ## Verification status
//!
//! - **Layer 1 (Rocq):** `156` `Qed.` across `7` theories (`0` `Admitted`,
//!   `84/84` audited headline theorems).
//! - **Layer 2 (Rust):** `19/19` real-code symbolic Kani harnesses verified
//!   (`kernel 11 + adapter 3 + cuda 5`); Creusot `185/185` `.coma` proved
//!   (`100%`, `0` unproved, `0/0` warnings, `0/0` `#[trusted]`).
//! - **Layer 3 (CUDA):** `compact_queue.cu` and `reduce_tallies.cu` verified via
//!   C++20 `40+40` CTA-schedule emulation, symbolic `ExprDag` equivalence,
//!   `100%` mutation-kill, and Faial DRF annotations.
//!
//! ```
//! use atome_mc::cuda::reduce::canonical_reduce_f64;
//! use atome_mc::kernel::geometry::{Geometry, Point};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let slab = Geometry::slab_x(10.0)?;
//! assert_eq!(slab.locate(&Point::new(4.0, 0.0, 0.0)), Some(0));
//! let sum = canonical_reduce_f64(&[1.0, 2.0, 3.0, 4.0])?;
//! assert_eq!(sum.to_bits(), 10.0_f64.to_bits());
//! # Ok(())
//! # }
//! ```

// - re-exports section                                                               - //

pub use atome_mc_adapter as adapter;
pub use atome_mc_cuda as cuda;
pub use atome_mc_kernel as kernel;

// - constants section                                                                - //

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-mc";

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "atome-mc");
    }
}
