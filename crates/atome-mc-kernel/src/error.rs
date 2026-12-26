// SPDX-License-Identifier: MIT

//! # Error type for the verified kernel crate
//!
//! Total, allocation-simple domain error enum shared by every kernel module.
//!
//! ## Why manual `Display`/`Error` instead of `thiserror`
//!
//! `thiserror`'s derive proc-macro is incompatible with Creusot (upstream
//! proc-macro support is experimental; derive expansion can crash verification,
//! creusot-rs/creusot#454). This crate is the workspace `creusot` default-member
//! and therefore keeps manual trait implementations and depends solely on
//! `creusot-std`. Non-verified crates without Creusot obligations
//! (`atome-mc-data`) use `thiserror`; `atome-mc-transport` retains manual impls
//! while its host-controller Creusot obligations remain open.
//!
//! ## Verification invariants
//!
//! - Error construction is total and panic-free across all variants.
//! - Every variant carries an explicit context message rather than opaque
//!   error codes so invariant violations always fail closed with actionable
//!   diagnostics.
//! - `#[cfg_attr(creusot, derive(DeepModel))]` keeps error returns specifiable.

use std::fmt;

// - enumerations section                                                             - //

/// Errors raised by the verified Monte Carlo substrate.
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum McError {
    /// Geometry construction or query failed (invalid surface, degenerate cell).
    Geometry(String),
    /// Tracking failed (lost particle, surface-crossing bound exceeded).
    Tracking(String),
    /// Cross-section search failed (energy outside grid, non-monotonic grid).
    Search(String),
    /// Random-stream allocation failed (range exhaustion, stream aliasing).
    Rng(String),
    /// Queue compaction failed (capacity overflow, inconsistent plan).
    Compaction(String),
    /// CUDA launch description or registry validation failed.
    Launch(String),
    /// Estimator accumulation failed (invalid weight, empty bank).
    Estimator(String),
}

// - trait implementations section                                                    - //

impl fmt::Display for McError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (prefix, msg): (&str, &str) = match self {
            Self::Geometry(msg) => ("geometry error: ", msg),
            Self::Tracking(msg) => ("tracking error: ", msg),
            Self::Search(msg) => ("search error: ", msg),
            Self::Rng(msg) => ("rng error: ", msg),
            Self::Compaction(msg) => ("compaction error: ", msg),
            Self::Launch(msg) => ("launch error: ", msg),
            Self::Estimator(msg) => ("estimator error: ", msg),
        };
        f.write_str(prefix)?;
        f.write_str(msg)
    }
}

impl std::error::Error for McError {}
