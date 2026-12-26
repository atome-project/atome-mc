// SPDX-License-Identifier: MIT

//! # atome-mc — facade crate
//!
//! Continuous-energy Monte Carlo neutron transport workspace for the Atome
//! Project. This facade re-exports the core library crates behind a single
//! dependency, mirroring the `atome-sdk` pattern of `atome-nuclear`.
//!
//! ## Workspace architecture
//!
//! - [`kernel`]: Creusot/Kani-targeted deterministic Monte Carlo substrate
//!   (CSG geometry, ray tracking, counter-based `SplitMix64` streams,
//!   binary-search brackets, prefix-sum compaction, estimators, Woodcock
//!   delta-tracking). Zero `unsafe`; crate-wide `deny(clippy::indexing_slicing)`.
//! - `atome-mc-adapter`: floating-point-to-integer quantization boundary
//!   (hex-lattice `locate`/`center`/multi-cell tracking), kept outside the
//!   Creusot-verified kernel.
//! - [`data`]: continuous-energy nuclear data (Schema `3.0.0-ce` validation,
//!   SHA-256-sealed HDF5 bundle reader, unionized-grid lookup, toy analytic
//!   benchmarks, and ACE qualification traits).
//! - [`transport`]: auditable history-based CPU reference transport (fixed-source
//!   and eigenvalue power iteration, tallies, Wilks 95/95 bounds, delta-tracking
//!   adapter) — the bitwise reference for GPU parity.
//! - `cuda` (feature `cuda`): event-based CUDA backend and host parity harness.
//! - `atome-mc-cli`: benchmark deck registry, `--self-test`, and analytic demos.
//!
//! ## Verification status
//!
//! - **Layer 1 (Rocq):** 156 `Qed.` across 7 theories (`0 Admitted`,
//!   84/84 audited headline theorems).
//! - **Layer 2 (Rust):** 9/9 Kani harnesses verified (8 kernel + 1 transport);
//!   Creusot frontend green (0 errors, 176/198 proof files proved, 0 `#[trusted]`).
//!
//! ```
//! use atome_mc::data::toy;
//! use atome_mc::data::xs::{TableLookup, XsLookup};
//! use atome_mc::kernel::geometry::{Geometry, Point};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let slab = Geometry::slab_x(toy::TOY_SLAB_THICKNESS)?;
//! assert_eq!(slab.locate(&Point::new(50.0, 0.0, 0.0)), Some(0));
//! let tables = vec![toy::absorber_table()?];
//! let xs = TableLookup.macro_xs(
//!     &toy::slab_material(),
//!     &tables,
//!     toy::TOY_SOURCE_ENERGY,
//! )?;
//! assert!((xs.total - 0.025).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

// - re-exports section                                                               - //

#[cfg(feature = "cuda")]
pub use atome_mc_cuda as cuda;
pub use atome_mc_data as data;
pub use atome_mc_kernel as kernel;
pub use atome_mc_transport as transport;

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
