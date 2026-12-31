// SPDX-License-Identifier: MIT

//! # Search — binary-search brackets and interpolation on CE energy grids
//!
//! Panic-free binary search ([`GridSearch`]) returning a [`Bracket`] with
//! linear-linear and log-log interpolation over strictly increasing grids.
//!
//! ## Verification
//!
//! - Rocq `L1_MC_XsSearch.v`: bracket containment, uniqueness, tie-breaking,
//!   and linear/log-log interpolation properties (`Qed.`, zero `Admitted`).
//! - Kani: `check_bracket_symbolic_grid` proves bisection convergence and
//!   index bounds over symbolic sorted grids.
//! - Unit tests include a 2,000-trial deterministic `SplitMix64` property
//!   suite checking monotonicity preservation and exact grid-point hits.
//!
//! ```
//! use atome_mc_kernel::error::McError;
//! use atome_mc_kernel::search::{BracketSearch, GridSearch};
//! # fn main() -> Result<(), McError> {
//! let grid = [1.0, 10.0, 100.0];
//! let values = [1.0, 100.0, 10_000.0];
//! let b = GridSearch.bracket(&grid, 5.0)?;
//! assert_eq!((b.lo, b.hi), (0, 1));
//! // Exact for power-law cross sections: sigma(5) = 5^2 = 25.
//! let v = GridSearch.interpolate_log_log(&grid, &values, &b, 5.0)?;
//! assert!((v - 25.0).abs() < 1e-9);
//! # Ok(())
//! # }
//! ```
//!
//! Out-of-range, non-finite, or degenerate grid inputs return
//! [`McError::Search`] rather than panicking or silently returning `NaN`.

use crate::error::McError;
#[cfg(creusot)]
use creusot_std::logic::real::Real;
#[cfg(creusot)]
use creusot_std::prelude::{Int, invariant, logic};
use creusot_std::prelude::{ensures, requires};

// - logic specifications section                                                     - //

/// Exact linear interpolation `v0 + t * (v1 - v0)` in ghost `Real` arithmetic.
#[cfg(creusot)]
#[logic(open)]
pub fn lerp_real(v0: Real, v1: Real, t: Real) -> Real {
    pearlite! { v0 + t * (v1 - v0) }
}

/// Proves [`lerp_real`] hits exact endpoints (`t = 0 -> v0`, `t = 1 -> v1`).
#[cfg(creusot)]
#[logic]
#[ensures(lerp_real(v0, v1, Real::zero()) == v0)]
#[ensures(lerp_real(v0, v1, Real::one()) == v1)]
pub fn lerp_endpoints_real(v0: Real, v1: Real) {
    let _ = (v0, v1);
}

/// Proves [`lerp_real`] stays within `[v0, v1]` for `t in [0, 1]` and `v0 <= v1`.
#[cfg(creusot)]
#[logic]
#[requires(v0 <= v1 && Real::zero() <= t && t <= Real::one())]
#[ensures(v0 <= lerp_real(v0, v1, t) && lerp_real(v0, v1, t) <= v1)]
pub fn lerp_bounds_real(v0: Real, v1: Real, t: Real) {
    let _ = (v0, v1, t);
}

/// Proves [`lerp_real`] is monotone in `t` when `v0 <= v1`.
#[cfg(creusot)]
#[logic]
#[requires(v0 <= v1 && t1 <= t2)]
#[ensures(lerp_real(v0, v1, t1) <= lerp_real(v0, v1, t2))]
pub fn lerp_monotone_real(v0: Real, v1: Real, t1: Real, t2: Real) {
    let _ = (v0, v1, t1, t2);
}

// - structures and traits section                                                    - //

/// A bracket `[lo, hi]` on a monotonic grid with interpolation fraction.
///
/// **Invariant:** `lo < hi` and `t` in `[0, 1]`.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Bracket {
    /// Lower grid index (0-based).
    pub lo: usize,
    /// Upper grid index.
    pub hi: usize,
    /// Interpolation fraction within the bracket.
    pub t: f64,
}

/// Binary-search bracket location and interpolation (contract C2).
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::search::{BracketSearch, GridSearch};
///
/// # fn main() -> Result<(), McError> {
/// let grid = [1.0, 2.0, 4.0];
/// let values = [10.0, 20.0, 40.0];
/// let b = GridSearch.bracket(&grid, 1.5)?;
/// assert_eq!((b.lo, b.hi), (0, 1));
/// assert!((GridSearch.interpolate(&grid, &values, &b)? - 15.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub trait BracketSearch {
    /// Finds the bracket containing energy `e` on a strictly increasing
    /// grid.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Search`] when `e` is outside the grid range or
    /// the grid is not strictly increasing.
    #[cfg(not(creusot))]
    fn bracket(&self, grid: &[f64], e: f64) -> Result<Bracket, McError>;

    /// Interpolates `values` at bracket `b` (linear-linear).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Search`] when the bracket indices fall
    /// outside `values`.
    ///
    /// Deviation from the scaffold spec: returns `Result` instead of a
    /// bare `f64`, so a bad bracket is an error, not a silent NaN.
    fn interpolate(
        &self,
        grid: &[f64],
        values: &[f64],
        b: &Bracket,
    ) -> Result<f64, McError>;

    /// Log-log interpolation at energy `e` within bracket `b`: the
    /// interpolation fraction is recomputed in log-energy space and
    /// the values are interpolated linearly in log-xs space
    /// (standard CE practice for power-law-like cross sections).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Search`] when the bracket indices fall
    /// outside `grid`/`values`, any grid energy, value, or `e` is
    /// non-positive or non-finite, or the log-space grid span is not
    /// positive. The unconditional Flocq rounding bound remains a
    /// Rocq obligation (`L1_MC_XsSearch.v`).
    #[cfg(not(creusot))]
    fn interpolate_log_log(
        &self,
        grid: &[f64],
        values: &[f64],
        b: &Bracket,
        e: f64,
    ) -> Result<f64, McError>;
}

/// Stateless grid search engine (impl target for [`BracketSearch`]).
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone, Copy, Default)]
pub struct GridSearch;

// - grid search implementation section                                               - //

mod witness {
    #[cfg(creusot)]
    use creusot_std::logic::Seq;
    use creusot_std::prelude::ensures;
    #[cfg(creusot)]
    use creusot_std::prelude::{Invariant, View, invariant, logic};

    /// Slice witness guaranteeing at least two energy-grid points (`len >= 2`).
    ///
    /// The Creusot type invariant enforces `self.grid@.len() >= 2`, allowing
    /// [`ValidatedGrid::bracket_indices`] to return `(lo, hi)` unconditionally
    /// with no `Option` unwrap on the hot path.
    #[derive(Clone, Copy, Debug)]
    pub struct ValidatedGrid<'a> {
        grid: &'a [f64],
    }

    #[cfg(creusot)]
    impl View for ValidatedGrid<'_> {
        type ViewTy = Seq<f64>;

        #[logic(open(self))]
        fn view(self) -> Self::ViewTy {
            pearlite! { self.grid@ }
        }
    }

    #[cfg(creusot)]
    impl Invariant for ValidatedGrid<'_> {
        #[logic(open(self))]
        fn invariant(self) -> bool {
            pearlite! { self.grid@.len() >= 2 }
        }
    }

    impl<'a> ValidatedGrid<'a> {
        /// Wraps `grid` if it contains at least two points.
        #[inline]
        #[ensures(match result {
            Some(v) => grid@.len() >= 2 && v@ == grid@,
            None => grid@.len() < 2,
        })]
        #[must_use]
        pub fn new(grid: &'a [f64]) -> Option<Self> {
            if grid.len() < 2 {
                None
            } else {
                Some(Self { grid })
            }
        }

        /// Number of points in the validated grid (always at least `2`).
        #[inline]
        #[ensures(result@ == self@.len() && result@ >= 2)]
        #[must_use]
        pub fn len(&self) -> usize {
            self.grid.len()
        }

        /// Always returns `false` because a [`ValidatedGrid`] holds at least
        /// two points.
        #[inline]
        #[ensures(!result)]
        #[must_use]
        pub fn is_empty(&self) -> bool {
            false
        }

        /// Returns the underlying energy-grid slice.
        #[inline]
        #[ensures(result@ == self@ && result@.len() >= 2)]
        #[must_use]
        pub fn as_slice(&self) -> &'a [f64] {
            self.grid
        }

        /// Branchless binary-search index kernel returning adjacent indices
        /// `(lo, hi)` with `hi == lo + 1 < self.len()` unconditionally.
        #[allow(
            clippy::inline_always,
            reason = "hot CE energy-grid search must inline into GridSearch::bracket"
        )]
        #[inline(always)]
        #[allow(
            clippy::indexing_slicing,
            reason = "Creusot proves 0 <= lo < lo + size <= self.grid.len() - 1"
        )]
        #[ensures(result.1@ == result.0@ + 1 && result.1@ < self@.len())]
        #[must_use]
        pub fn bracket_indices(&self, e: f64) -> (usize, usize) {
            let last = self.grid.len() - 1;
            let mut lo = 0_usize;
            let mut size = last;
            #[invariant(size@ >= 1)]
            #[invariant(lo@ + size@ <= last@)]
            #[variant(size@)]
            while size > 1 {
                let half = size / 2;
                let mid = lo + half;
                if self.grid[mid] <= e {
                    lo = mid;
                }
                size -= half;
            }
            (lo, lo + 1)
        }
    }
}

pub use witness::ValidatedGrid;

/// Branchless binary-search index kernel returning adjacent indices `(lo, hi)`
/// with `hi == lo + 1 < grid.len()` for any slice of length `>= 2`.
///
/// Verified by Creusot for termination and in-bounds indexing; called directly
/// by [`GridSearch::bracket`].
#[allow(
    clippy::inline_always,
    reason = "hot CE energy-grid search must inline into GridSearch::bracket"
)]
#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "Creusot proves 0 <= lo < lo + size <= grid.len() - 1"
)]
#[ensures(match result {
    Some((lo, hi)) => grid@.len() >= 2 && hi@ == lo@ + 1 && hi@ < grid@.len(),
    None => grid@.len() < 2,
})]
#[must_use]
pub fn bracket_indices(grid: &[f64], e: f64) -> Option<(usize, usize)> {
    if grid.len() < 2 {
        return None;
    }
    let last = grid.len() - 1;
    let mut lo = 0_usize;
    let mut size = last;
    #[invariant(size@ >= 1)]
    #[invariant(lo@ + size@ <= last@)]
    #[variant(size@)]
    while size > 1 {
        let half = size / 2;
        let mid = lo + half;
        if grid[mid] <= e {
            lo = mid;
        }
        size -= half;
    }
    Some((lo, lo + 1))
}

/// Verified branchless binary-search bracket on a non-decreasing `u64` grid,
/// proving full containment `grid[lo] <= e <= grid[hi]` and unit adjacency
/// `hi == lo + 1`.
///
/// # Errors
///
/// Returns [`McError::Search`] if `grid.len() < 2` or `e` lies outside
/// `[grid[0], grid[last]]`.
#[inline]
#[allow(
    clippy::indexing_slicing,
    reason = "Creusot proves 0 <= lo < lo + size <= grid.len() - 1"
)]
#[requires(forall<i: Int, j: Int> 0 <= i && i <= j && j < grid@.len()
    ==> grid@[i]@ <= grid@[j]@)]
#[ensures(match result {
    Ok((lo, hi)) => grid@.len() >= 2
        && hi@ == lo@ + 1
        && hi@ < grid@.len()
        && grid@[lo@]@ <= e@
        && e@ <= grid@[hi@]@,
    Err(_) => grid@.len() < 2 || e@ < grid@[0]@ || e@ > grid@[grid@.len() - 1]@,
})]
pub fn bracket_ordered_u64(grid: &[u64], e: u64) -> Result<(usize, usize), McError> {
    if grid.len() < 2 {
        return Err(McError::Search("grid needs at least 2 points".into()));
    }
    let last = grid.len() - 1;
    if e < grid[0] || e > grid[last] {
        return Err(McError::Search("energy outside grid range".into()));
    }
    let mut lo = 0_usize;
    let mut size = last;
    #[invariant(size@ >= 1)]
    #[invariant(lo@ + size@ <= last@)]
    #[invariant(grid@[lo@]@ <= e@)]
    #[invariant(e@ <= grid@[lo@ + size@]@)]
    #[variant(size@)]
    while size > 1 {
        let half = size / 2;
        let mid = lo + half;
        if grid[mid] <= e {
            lo = mid;
        }
        size -= half;
    }
    Ok((lo, lo + 1))
}

impl BracketSearch for GridSearch {
    #[cfg(not(creusot))]
    #[allow(
        clippy::inline_always,
        reason = "hot CE energy-grid search must inline across crates into TableLookup"
    )]
    #[inline(always)]
    #[allow(
        clippy::indexing_slicing,
        reason = "ValidatedGrid guarantees len >= 2 and hi = lo + 1 < grid.len()"
    )]
    fn bracket(&self, grid: &[f64], e: f64) -> Result<Bracket, McError> {
        let Some(vgrid) = ValidatedGrid::new(grid) else {
            return Err(McError::Search("grid needs at least 2 points".into()));
        };
        if !e.is_finite() {
            return Err(McError::Search("query energy is not finite".into()));
        }
        let last = vgrid.len().wrapping_sub(1);
        if e < grid[0] || e > grid[last] {
            return Err(McError::Search("energy outside grid range".into()));
        }
        let (lo, hi) = vgrid.bracket_indices(e);
        let g_lo = grid[lo];
        let span = grid[hi] - g_lo;
        if span <= 0.0 {
            return Err(McError::Search("grid is not strictly increasing".into()));
        }
        let t = ((e - g_lo) / span).clamp(0.0, 1.0);
        Ok(Bracket { lo, hi, t })
    }

    #[inline]
    #[ensures(match result {
        Ok(_) => b.lo@ < values@.len() && b.hi@ < values@.len(),
        Err(_) => b.lo@ >= values@.len() || b.hi@ >= values@.len(),
    })]
    fn interpolate(
        &self,
        _grid: &[f64],
        values: &[f64],
        b: &Bracket,
    ) -> Result<f64, McError> {
        let v0 = *values
            .get(b.lo)
            .ok_or_else(|| McError::Search("bracket lo out of range".into()))?;
        let v1 = *values
            .get(b.hi)
            .ok_or_else(|| McError::Search("bracket hi out of range".into()))?;
        Ok(v0 + b.t * (v1 - v0))
    }

    #[cfg(not(creusot))]
    fn interpolate_log_log(
        &self,
        grid: &[f64],
        values: &[f64],
        b: &Bracket,
        e: f64,
    ) -> Result<f64, McError> {
        let g0 = grid
            .get(b.lo)
            .ok_or_else(|| McError::Search("bracket lo out of range".into()))?;
        let g1 = grid
            .get(b.hi)
            .ok_or_else(|| McError::Search("bracket hi out of range".into()))?;
        let v0 = values
            .get(b.lo)
            .ok_or_else(|| McError::Search("bracket lo out of range".into()))?;
        let v1 = values
            .get(b.hi)
            .ok_or_else(|| McError::Search("bracket hi out of range".into()))?;
        if !g0.is_finite()
            || !g1.is_finite()
            || !e.is_finite()
            || *g0 <= 0.0
            || *g1 <= 0.0
            || e <= 0.0
        {
            return Err(McError::Search(
                "log-log interpolation requires positive finite energies".into(),
            ));
        }
        if !v0.is_finite() || !v1.is_finite() || *v0 <= 0.0 || *v1 <= 0.0 {
            return Err(McError::Search(
                "log-log interpolation requires positive finite values".into(),
            ));
        }
        let log_span = g1.ln() - g0.ln();
        if log_span <= 0.0 {
            return Err(McError::Search(
                "grid is not strictly increasing in log space".into(),
            ));
        }
        let t = ((e.ln() - g0.ln()) / log_span).clamp(0.0, 1.0);
        let value = (v0.ln() + t * (v1.ln() - v0.ln())).exp();
        if !value.is_finite() || value <= 0.0 {
            return Err(McError::Search(
                "log-log interpolation produced a non-positive value".into(),
            ));
        }
        Ok(value)
    }
}

// - log hash grid section                                                            - //

/// Opaque floating-point hash-bin projection isolating `ln`/`floor`/float-to-int
/// casts outside the Creusot-verified index logic.
pub trait LogHashOps {
    /// Projects query energy `e` onto a raw hash bin index given `ln_e_min` and
    /// `inv_dln`. Callers clamp the returned index to `< n_bins`.
    fn float_to_bin(e: f64, ln_e_min: f64, inv_dln: f64) -> usize;
}

/// Converts a `u32` offset or bin count to `usize` without fallible extern
/// conversions, keeping Creusot warning-free and proved exact.
#[inline]
#[must_use]
#[ensures(result@ == value@)]
fn u32_to_usize(value: u32) -> usize {
    #[allow(
        clippy::as_conversions,
        reason = "exact widening conversion on 32/64-bit targets"
    )]
    {
        value as usize
    }
}

/// Creusot-verified hashed bracket index lookup: clamps the opaque bin index
/// returned by [`LogHashOps::float_to_bin`] to `< n_bins`, guards bin bounds
/// and exact-knot tie-breaks identically to [`LogHashGrid::bracket`], and runs
/// the narrowed branchless binary search.
#[allow(
    clippy::inline_always,
    reason = "hot CE log-hash search must inline into LogHashGrid::bracket"
)]
#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "Creusot proves bin + 1 < offsets.len() and lo < lo + size <= last"
)]
#[ensures(match result {
    Some((lo, hi)) => hi@ == lo@ + 1 && hi@ < vgrid@.len(),
    None => true,
})]
#[must_use]
pub fn bracket_hashed_indices<H: LogHashOps>(
    vgrid: ValidatedGrid<'_>,
    offsets: &[u32],
    ln_e_min: f64,
    inv_dln: f64,
    n_bins: u32,
    e: f64,
) -> Option<(usize, usize)> {
    let grid = vgrid.as_slice();
    let last = grid.len() - 1;
    if n_bins == 0 {
        return None;
    }
    let n_bins_usize = u32_to_usize(n_bins);
    if offsets.len() <= n_bins_usize {
        return None;
    }
    let max_bin = n_bins_usize - 1;
    let raw_bin = H::float_to_bin(e, ln_e_min, inv_dln);
    let bin = if raw_bin < max_bin { raw_bin } else { max_bin };
    let mut lo = u32_to_usize(offsets[bin]);
    let raw_hi = u32_to_usize(offsets[bin + 1]);
    let mut hi = raw_hi.saturating_add(1).min(last);
    if lo > last || grid[lo] > e {
        lo = 0;
    }
    if hi > last || grid[hi] < e {
        hi = last;
    } else if hi < last && grid[hi] <= e {
        hi += 1;
    }
    if lo >= hi {
        if lo == last && hi == last {
            lo = last - 1;
        } else {
            lo = 0;
            hi = last;
        }
    }
    let mut size = hi - lo;
    #[invariant(size@ >= 1)]
    #[invariant(lo@ + size@ <= last@)]
    #[variant(size@)]
    while size > 1 {
        let half = size / 2;
        let mid = lo + half;
        if grid[mid] <= e {
            lo = mid;
        }
        size -= half;
    }
    Some((lo, lo + 1))
}

/// Native IEEE-754 hash-bin projection used by [`LogHashGrid::bracket`].
#[cfg(not(creusot))]
struct NativeLogHash;

#[cfg(not(creusot))]
impl LogHashOps for NativeLogHash {
    #[allow(
        clippy::inline_always,
        reason = "hot CE log-hash projection must inline into LogHashGrid::bracket"
    )]
    #[inline(always)]
    fn float_to_bin(e: f64, ln_e_min: f64, inv_dln: f64) -> usize {
        let raw = ((e.ln() - ln_e_min) * inv_dln).floor();
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "saturating float-to-int cast; caller clamps to < n_bins"
        )]
        {
            raw as usize
        }
    }
}

/// Brown equal-lethargy logarithmic hash index for `O(1)` continuous-energy
/// bracket lookup, bit-identical (`0` ULP) to [`GridSearch::bracket`].
///
/// Maps query energy `e` into one of `n_bins` equal-lethargy bins spanning
/// `[grid[0], grid[last]]`, guards bin boundaries against 1-ULP `ln` rounding,
/// and finishes with the same branchless binary search inside the narrowed
/// `[lo, hi]` interval.
#[cfg(not(creusot))]
#[derive(Debug, Clone, PartialEq)]
pub struct LogHashGrid {
    ln_e_min: f64,
    inv_dln: f64,
    n_bins: u32,
    offsets: Vec<u32>,
}

#[cfg(not(creusot))]
impl LogHashGrid {
    /// Builds an equal-lethargy hash index over a strictly increasing,
    /// positive, finite energy `grid` in a single `O(|grid| + n_bins)` pass.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Search`] when `grid.len() < 2`, `grid.len()` exceeds
    /// `u32::MAX`, `n_bins == 0`, or any grid point is non-finite, non-positive,
    /// or not strictly increasing.
    #[allow(
        clippy::indexing_slicing,
        reason = "grid len >= 2 validated; cursor + 1 < last bounds indexing"
    )]
    pub fn build(grid: &[f64], n_bins: u32) -> Result<Self, McError> {
        if grid.len() < 2 {
            return Err(McError::Search("grid needs at least 2 points".into()));
        }
        if u32::try_from(grid.len()).is_err() {
            return Err(McError::Search("grid length exceeds u32::MAX".into()));
        }
        if n_bins == 0 {
            return Err(McError::Search("hash grid needs at least 1 bin".into()));
        }
        let first = grid[0];
        if !first.is_finite() || first <= 0.0 {
            return Err(McError::Search(
                "hash grid requires positive finite energies".into(),
            ));
        }
        let mut idx = 1_usize;
        while idx < grid.len() {
            let g = grid[idx];
            if !g.is_finite() || g <= 0.0 {
                return Err(McError::Search(
                    "hash grid requires positive finite energies".into(),
                ));
            }
            if grid[idx - 1] >= g {
                return Err(McError::Search("grid is not strictly increasing".into()));
            }
            idx += 1;
        }
        let last = grid.len() - 1;
        let ln_e_min = first.ln();
        let dln_total = grid[last].ln() - ln_e_min;
        if !dln_total.is_finite() || dln_total <= 0.0 {
            return Err(McError::Search(
                "hash grid log-energy span must be positive and finite".into(),
            ));
        }
        let inv_dln = f64::from(n_bins) / dln_total;
        if !inv_dln.is_finite() || inv_dln <= 0.0 {
            return Err(McError::Search(
                "hash grid inverse lethargy width must be positive and finite".into(),
            ));
        }
        let n_bins_usize = usize::try_from(n_bins)
            .map_err(|_| McError::Search("hash bin count does not fit usize".into()))?;
        let cap = n_bins_usize
            .checked_add(1)
            .ok_or_else(|| McError::Search("hash offset count overflow".into()))?;
        let mut offsets = Vec::with_capacity(cap);
        offsets.push(0_u32);
        let mut cursor = 0_usize;
        for b in 1..n_bins_usize {
            let fb = u32::try_from(b)
                .map_err(|_| McError::Search("hash bin index exceeds u32".into()))?;
            let edge = f64::from(fb);
            while cursor + 1 < last && (grid[cursor + 1].ln() - ln_e_min) * inv_dln < edge
            {
                cursor += 1;
            }
            let off = u32::try_from(cursor)
                .map_err(|_| McError::Search("grid offset exceeds u32".into()))?;
            offsets.push(off);
        }
        let last_u32 = u32::try_from(last)
            .map_err(|_| McError::Search("grid last index exceeds u32".into()))?;
        offsets.push(last_u32);
        Ok(Self {
            ln_e_min,
            inv_dln,
            n_bins,
            offsets,
        })
    }

    /// Finds the bracket containing `e` using equal-lethargy hashing followed
    /// by a narrowed branchless binary search, bit-identical (`0` ULP) to
    /// [`GridSearch::bracket`].
    ///
    /// # Errors
    ///
    /// Returns [`McError::Search`] when `grid.len() < 2`, `e` is non-finite or
    /// outside `[grid[0], grid[last]]`, the hash offset table is inconsistent,
    /// or the bracket span is non-positive.
    #[inline]
    #[allow(
        clippy::indexing_slicing,
        reason = "ValidatedGrid ensures len >= 2; bracket_hashed_indices ensures hi < len"
    )]
    pub fn bracket(&self, grid: &[f64], e: f64) -> Result<Bracket, McError> {
        let Some(vgrid) = ValidatedGrid::new(grid) else {
            return Err(McError::Search("grid needs at least 2 points".into()));
        };
        if !e.is_finite() {
            return Err(McError::Search("query energy is not finite".into()));
        }
        let last = vgrid.len().wrapping_sub(1);
        if e < grid[0] || e > grid[last] {
            return Err(McError::Search("energy outside grid range".into()));
        }
        let Some((lo, hi)) = bracket_hashed_indices::<NativeLogHash>(
            vgrid,
            &self.offsets,
            self.ln_e_min,
            self.inv_dln,
            self.n_bins,
            e,
        ) else {
            return Err(McError::Search("invalid hash grid offsets".into()));
        };
        let g_lo = grid[lo];
        let span = grid[hi] - g_lo;
        if span <= 0.0 {
            return Err(McError::Search("grid is not strictly increasing".into()));
        }
        let t = ((e - g_lo) / span).clamp(0.0, 1.0);
        Ok(Bracket { lo, hi, t })
    }

    /// Lower log-energy bound `ln(grid[0])`.
    #[must_use]
    pub const fn ln_e_min(&self) -> f64 {
        self.ln_e_min
    }

    /// Inverse lethargy bin width `n_bins / (ln(grid[last]) - ln(grid[0]))`.
    #[must_use]
    pub const fn inv_dln(&self) -> f64 {
        self.inv_dln
    }

    /// Number of equal-lethargy hash bins.
    #[must_use]
    pub const fn n_bins(&self) -> u32 {
        self.n_bins
    }

    /// Bin-offset table of length `n_bins + 1`.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Heap and struct memory footprint of this index in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of::<Self>() + self.offsets.len() * core::mem::size_of::<u32>()
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed fixtures and search-validated grids"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn bracket_finds_expected_intervals() -> Result<(), McError> {
        let search = GridSearch;
        let grid = [1.0, 2.0, 4.0, 8.0];
        let b = search.bracket(&grid, 3.0)?;
        assert_eq!((b.lo, b.hi), (1, 2));
        assert_eq!(bracket_indices(&grid, 3.0), Some((1, 2)));
        assert_eq!(bracket_indices(&[1.0], 1.0), None);
        assert_eq!(bracket_ordered_u64(&[10, 20, 40, 80], 30)?, (1, 2));
        assert_eq!(bracket_ordered_u64(&[10, 20, 40, 80], 10)?, (0, 1));
        assert_eq!(bracket_ordered_u64(&[10, 20, 40, 80], 80)?, (2, 3));
        assert!(bracket_ordered_u64(&[10, 20], 5).is_err());
        assert!(bracket_ordered_u64(&[10], 10).is_err());
        assert!(approx(b.t, 0.5));
        let edge_lo = search.bracket(&grid, 1.0)?;
        assert_eq!((edge_lo.lo, edge_lo.hi), (0, 1));
        assert!(approx(edge_lo.t, 0.0));
        let edge_hi = search.bracket(&grid, 8.0)?;
        assert_eq!((edge_hi.lo, edge_hi.hi), (2, 3));
        assert!(approx(edge_hi.t, 1.0));
        Ok(())
    }

    #[test]
    fn bracket_rejects_out_of_range() {
        let search = GridSearch;
        let grid = [1.0, 2.0, 4.0];
        assert!(search.bracket(&grid, 0.5).is_err());
        assert!(search.bracket(&grid, 5.0).is_err());
        assert!(search.bracket(&grid, f64::NAN).is_err());
        assert!(search.bracket(&[1.0], 1.0).is_err());
        // Degenerate (non-increasing) bracket span.
        assert!(search.bracket(&[1.0, 1.0], 1.0).is_err());
    }

    #[test]
    fn interpolate_linear_midpoint() -> Result<(), McError> {
        let search = GridSearch;
        let grid = [1.0, 2.0, 4.0];
        let values = [10.0, 20.0, 40.0];
        let b = search.bracket(&grid, 3.0)?;
        let v = search.interpolate(&grid, &values, &b)?;
        assert!(approx(v, 30.0));
        Ok(())
    }

    #[test]
    fn interpolate_rejects_bad_bracket() {
        let search = GridSearch;
        let bad = Bracket {
            lo: 5,
            hi: 6,
            t: 0.5,
        };
        assert!(search.interpolate(&[1.0, 2.0], &[1.0, 2.0], &bad).is_err());
    }

    #[test]
    fn interpolate_log_log_power_law_is_exact() -> Result<(), McError> {
        let search = GridSearch;
        // sigma = E^2 on [1, 100]: log-log interpolation is exact for
        // power laws, at any query energy inside the bracket.
        let grid = [1.0, 10.0, 100.0];
        let values = [1.0, 100.0, 10_000.0];
        for e in [2.0, 5.0, 31.6, 99.0] {
            let b = search.bracket(&grid, e)?;
            let v = search.interpolate_log_log(&grid, &values, &b, e)?;
            assert!((v - e * e).abs() <= 1e-9 * e * e, "e={e} v={v}");
        }
        // Grid-point hits return the tabulated value.
        let b = search.bracket(&grid, 10.0)?;
        let v = search.interpolate_log_log(&grid, &values, &b, 10.0)?;
        assert!((v - 100.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn interpolate_log_log_rejects_non_positive_inputs() -> Result<(), McError> {
        let search = GridSearch;
        let grid = [1.0, 2.0, 4.0];
        let values = [1.0, 2.0, 4.0];
        let b = search.bracket(&grid, 1.5)?;
        // Zero/negative query energy.
        assert!(search.interpolate_log_log(&grid, &values, &b, 0.0).is_err());
        // Zero/negative tabulated value.
        let bad_values = [1.0, 0.0, 4.0];
        assert!(
            search
                .interpolate_log_log(&grid, &bad_values, &b, 1.5)
                .is_err()
        );
        // Non-positive grid energy.
        let bad_grid = [0.0, 2.0, 4.0];
        let bad_bracket = Bracket {
            lo: 0,
            hi: 1,
            t: 0.5,
        };
        assert!(
            search
                .interpolate_log_log(&bad_grid, &values, &bad_bracket, 1.0)
                .is_err()
        );
        // Bracket outside the slices.
        let bad = Bracket {
            lo: 5,
            hi: 6,
            t: 0.5,
        };
        assert!(
            search
                .interpolate_log_log(&grid, &values, &bad, 1.5)
                .is_err()
        );
        Ok(())
    }

    /// Deterministic zero-dependency property test (MC-1a/MC-2 task
    /// 0.5): 2,000 `SplitMix64`-driven trials asserting bracket
    /// containment, adjacency, determinism, exact edge hits, and
    /// linear/log-log monotonicity preservation on random strictly
    /// increasing positive grids with monotone positive values.
    #[test]
    fn property_tests_2000_trials() -> Result<(), McError> {
        use crate::rng::{CounterRng, SplitMix64};

        let search = GridSearch;
        let mut rng = SplitMix64::from_state(0x5EED_5EED);
        for _trial in 0..2_000 {
            // Random grid: 2..=9 strictly increasing positive points.
            let extra = usize::try_from(rng.next_word()? % 8).unwrap_or(0);
            let len = 2 + extra;
            let mut grid = Vec::with_capacity(len);
            let mut values = Vec::with_capacity(len);
            let mut g = 1.0 + 1_000.0 * rng.next_f64()?;
            let mut v = 0.1 + 10.0 * rng.next_f64()?;
            for _ in 0..len {
                grid.push(g);
                values.push(v);
                g += 0.5 + 50.0 * rng.next_f64()?;
                v += 0.05 + 5.0 * rng.next_f64()?;
            }
            // Random query inside a random bracket.
            let span_index =
                usize::try_from(rng.next_word()? % u64::try_from(len - 1).unwrap_or(1))
                    .unwrap_or(0);
            let fraction = rng.next_f64()?;
            let e =
                grid[span_index] + fraction * (grid[span_index + 1] - grid[span_index]);

            // Containment, adjacency, and determinism.
            let b = search.bracket(&grid, e)?;
            let again = search.bracket(&grid, e)?;
            assert_eq!(b, again);
            assert!(grid[b.lo] <= e && e <= grid[b.hi]);
            assert_eq!(b.hi, b.lo + 1);
            assert!((0.0..=1.0).contains(&b.t));

            // Linear and log-log interpolation stay within the bracket
            // endpoint values (monotonicity preservation).
            let v0 = values[b.lo];
            let v1 = values[b.hi];
            let linear = search.interpolate(&grid, &values, &b)?;
            assert!(linear >= v0 && linear <= v1);
            let log_log = search.interpolate_log_log(&grid, &values, &b, e)?;
            assert!(log_log >= v0 && log_log <= v1);
            assert!(log_log > 0.0);

            // Edge hits: every grid point returns its tabulated value
            // under both interpolation schemes.
            for (index, &point) in grid.iter().enumerate() {
                let edge = search.bracket(&grid, point)?;
                assert!(grid[edge.lo] <= point && point <= grid[edge.hi]);
                let linear_edge = search.interpolate(&grid, &values, &edge)?;
                assert!(
                    (linear_edge - values[index]).abs() <= 1e-9 * values[index].max(1.0)
                );
                let log_log_edge =
                    search.interpolate_log_log(&grid, &values, &edge, point)?;
                assert!(
                    (log_log_edge - values[index]).abs() <= 1e-9 * values[index].max(1.0)
                );
            }
        }
        Ok(())
    }

    fn build_clustered_ce_grid(n_grid: usize, e_min: f64, e_max: f64) -> Vec<f64> {
        let dln =
            (e_max / e_min).ln() / f64::from(u32::try_from(n_grid - 1).unwrap_or(1));
        let mut grid = Vec::with_capacity(n_grid);
        for i in 0..n_grid {
            let frac = f64::from(u32::try_from(i).unwrap_or(0));
            let base = e_min * (dln * frac).exp();
            // Inject deliberate non-uniform clustering so bins vary in width.
            let val = if i == 0 {
                e_min
            } else if i + 1 == n_grid {
                e_max
            } else {
                let jitter = if i % 7 == 0 { 0.999_9 } else { 1.0 };
                let candidate = base * jitter;
                if candidate > grid[i - 1] {
                    candidate
                } else {
                    f64::from_bits(grid[i - 1].to_bits() + 1)
                }
            };
            grid.push(val);
        }
        grid
    }

    fn verify_log_hash_tiny_and_errors() -> Result<(), McError> {
        // Edge-case tiny grid with more hash bins than grid points.
        let tiny = [1.0, 2.0, 100.0];
        let tiny_hash = LogHashGrid::build(&tiny, 64)?;
        for &e in &[1.0, 1.5, 2.0, 50.0, 100.0] {
            let a = GridSearch.bracket(&tiny, e)?;
            let b = tiny_hash.bracket(&tiny, e)?;
            assert_eq!((b.lo, b.hi, b.t.to_bits()), (a.lo, a.hi, a.t.to_bits()));
        }

        // Reject invalid grids/bins/queries.
        assert!(LogHashGrid::build(&[1.0], 4).is_err());
        assert!(LogHashGrid::build(&[1.0, 2.0], 0).is_err());
        assert!(LogHashGrid::build(&[0.0, 2.0], 4).is_err());
        assert!(LogHashGrid::build(&[-1.0, 2.0], 4).is_err());
        assert!(LogHashGrid::build(&[2.0, 1.0], 4).is_err());
        assert!(tiny_hash.bracket(&tiny, 0.5).is_err());
        assert!(tiny_hash.bracket(&tiny, 101.0).is_err());
        assert!(tiny_hash.bracket(&tiny, f64::NAN).is_err());
        Ok(())
    }

    #[test]
    fn log_hash_grid_matches_grid_search_bit_exact_10000_trials() -> Result<(), McError> {
        use crate::rng::{CounterRng, SplitMix64};

        // Synthetic 10,000-point non-uniform log-spaced CE-like grid spanning 12 decades.
        let n_grid = 10_000_usize;
        let e_min = 1.0e-5_f64;
        let e_max = 2.0e7_f64;
        let grid = build_clustered_ce_grid(n_grid, e_min, e_max);

        let hash = LogHashGrid::build(&grid, 4_096)?;
        assert_eq!(hash.n_bins(), 4_096);
        assert_eq!(hash.offsets().len(), 4_097);
        assert_eq!(hash.offsets()[0], 0);
        assert_eq!(
            hash.offsets()[4_096],
            u32::try_from(n_grid - 1).unwrap_or(0)
        );
        assert!(hash.memory_bytes() > 4_097 * 4);
        assert!(hash.ln_e_min().is_finite());
        assert!(hash.inv_dln() > 0.0);

        let check = |e: f64| -> Result<(), McError> {
            let expected = GridSearch.bracket(&grid, e)?;
            let got = hash.bracket(&grid, e)?;
            assert_eq!(got.lo, expected.lo, "lo mismatch at e={e:e}");
            assert_eq!(got.hi, expected.hi, "hi mismatch at e={e:e}");
            assert_eq!(
                got.t.to_bits(),
                expected.t.to_bits(),
                "t bits mismatch at e={e:e}"
            );
            Ok(())
        };

        // Endpoints, exact knots, and +/- 1-ULP neighbors.
        check(grid[0])?;
        check(grid[n_grid - 1])?;
        for &idx in &[1_usize, 17, 255, 1_024, 2_500, 4_999, 5_000, 7_777, 9_998] {
            let p = grid[idx];
            check(p)?;
            check(f64::from_bits(p.to_bits() - 1))?;
            check(f64::from_bits(p.to_bits() + 1))?;
        }
        check(f64::from_bits(grid[0].to_bits() + 1))?;
        check(f64::from_bits(grid[n_grid - 1].to_bits() - 1))?;

        // 10,000 deterministic SplitMix64 trials (random + knots + sub-ULP neighbors).
        let mut rng = SplitMix64::from_state(0xC0FF_EE42_9001_BEEF);
        let span_ln = (e_max / e_min).ln();
        for trial in 0..10_000_u32 {
            let e = match trial % 5 {
                0 => {
                    let k = usize::try_from(rng.next_word()? % 10_000).unwrap_or(0);
                    grid[k]
                }
                1 => {
                    let k = 1 + usize::try_from(rng.next_word()? % 9_998).unwrap_or(0);
                    f64::from_bits(grid[k].to_bits() - 1)
                }
                2 => {
                    let k = usize::try_from(rng.next_word()? % 9_999).unwrap_or(0);
                    f64::from_bits(grid[k].to_bits() + 1)
                }
                _ => {
                    let u = rng.next_f64()?;
                    (e_min * (span_ln * u).exp()).clamp(grid[0], grid[n_grid - 1])
                }
            };
            check(e)?;
        }

        verify_log_hash_tiny_and_errors()
    }

    #[test]
    fn validated_grid_rejects_short_and_matches_free_fn() {
        assert!(ValidatedGrid::new(&[]).is_none());
        assert!(ValidatedGrid::new(&[1.0]).is_none());

        let grid = [1.0, 2.0, 4.0, 8.0, 16.0];
        let vgrid = ValidatedGrid::new(&grid);
        assert!(vgrid.is_some());
        if let Some(vg) = vgrid {
            assert_eq!(vg.len(), grid.len());
            assert!(!vg.is_empty());
            assert_eq!(vg.as_slice(), &grid);
            for e in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 7.9, 8.0, 12.0, 16.0, 20.0] {
                assert_eq!(Some(vg.bracket_indices(e)), bracket_indices(&grid, e));
            }
        }
    }
}
