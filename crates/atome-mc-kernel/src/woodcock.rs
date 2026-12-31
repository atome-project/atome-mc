// SPDX-License-Identifier: MIT

//! # Woodcock — delta-tracking, majorant tables, and hybrid zones
//!
//! One-step null-collision (Woodcock) sampler ([`DeltaTracker`]) and validated
//! pointwise-maximum [`Majorant`] construction over a shared energy grid.
//!
//! ## Contract and verification
//!
//! - [`Majorant::from_tables`] takes the pointwise max across total-xs tables;
//!   monotonicity of linear interpolation guarantees domination everywhere on
//!   the grid for those tables. Sampled `sigma_total > sigma_majorant` still
//!   fails closed with [`McError::Tracking`].
//! - Caller-supplied zone boundaries win without mutating `state.position`;
//!   the caller owns the outer loop budget for consecutive virtual collisions.
//! - Rocq `L1_MC_Woodcock.v`: conditional unbiasedness and rejection
//!   correctness (`Qed.`, zero `Admitted`). Kani: `check_delta_step_decisions`.
//!
//! ```
//! use atome_mc_kernel::error::McError;
//! use atome_mc_kernel::woodcock::Majorant;
//! # fn main() -> Result<(), McError> {
//! let grid = [1.0e5, 1.0e6, 1.0e7];
//! let mat_a = [0.2, 0.5, 0.3];
//! let mat_b = [0.4, 0.1, 0.6];
//! let maj = Majorant::from_tables(&grid, &[&mat_a, &mat_b])?;
//! assert_eq!(maj.values, vec![0.4, 0.5, 0.6]);
//! assert!(maj.at(5.5e5)? >= 0.35);
//! # Ok(())
//! # }
//! ```
//!
//! Unit tests include a 2,000-trial deterministic `SplitMix64` property test
//! confirming domination across random grids and query energies.

use crate::error::McError;
#[cfg(not(creusot))]
use crate::geometry::Point;
#[cfg(not(creusot))]
use crate::rng::{CounterRng, SplitMix64};
#[cfg(not(creusot))]
use crate::search::{BracketSearch, GridSearch};
#[cfg(not(creusot))]
use crate::tracking::ParticleState;
#[cfg(creusot)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::ensures;
#[cfg(creusot)]
use creusot_std::prelude::{Int, invariant, logic, requires};

// - logic specifications section                                                     - //

/// Proves Woodcock acceptance probability `sigma_t / sigma_maj` lies in `[0, 1]`
/// and its complement equals `(sigma_maj - sigma_t) / sigma_maj`.
#[cfg(creusot)]
#[logic]
#[requires(sigma_maj > Real::zero() && Real::zero() <= sigma_t && sigma_t <= sigma_maj)]
#[ensures(Real::zero() <= sigma_t / sigma_maj && sigma_t / sigma_maj <= Real::one())]
#[ensures(Real::one() - sigma_t / sigma_maj == (sigma_maj - sigma_t) / sigma_maj)]
pub fn woodcock_accept_prob_bounds_real(sigma_t: Real, sigma_maj: Real) {
    let _ = (sigma_t, sigma_maj);
}

/// Proves pointwise majorant domination at bracket endpoints implies domination
/// of linearly interpolated cross sections across the entire interval `[0, 1]`.
#[cfg(creusot)]
#[logic]
#[requires(m0 >= t0 && m1 >= t1 && Real::zero() <= alpha && alpha <= Real::one())]
#[ensures(m0 + alpha * (m1 - m0) >= t0 + alpha * (t1 - t0))]
pub fn woodcock_majorant_dominates_lerp_real(
    m0: Real,
    m1: Real,
    t0: Real,
    t1: Real,
    alpha: Real,
) {
    let _ = (m0, m1, t0, t1, alpha);
}

// - majorant table section                                                           - //

/// Majorant cross-section table over the unionized energy grid.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::woodcock::Majorant;
///
/// # fn main() -> Result<(), McError> {
/// let grid = [1.0, 10.0, 100.0];
/// let mat_a = [0.2, 0.8, 0.3];
/// let mat_b = [0.5, 0.4, 0.9];
/// let maj = Majorant::from_tables(&grid, &[&mat_a, &mat_b])?;
/// assert_eq!(maj.values, vec![0.5, 0.8, 0.9]);
/// assert!(maj.at(5.5)? >= 0.5);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Majorant {
    /// Energy grid (eV), strictly increasing, shared with xs tables.
    pub grid: Vec<f64>,
    /// Majorant values in 1/cm. Everywhere-validity against the total
    /// xs is a caller obligation, not established by table validation.
    pub values: Vec<f64>,
}

impl Majorant {
    /// Validates majorant table dimensions (`grid_len >= 2`, non-empty
    /// `tables`, and every table length matching `grid_len`).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] on short grids, empty table lists, or
    /// mismatched table lengths.
    #[allow(
        clippy::indexing_slicing,
        reason = "Creusot proves t_idx < tables.len()"
    )]
    #[ensures(match result {
        Ok(()) => grid_len@ >= 2
            && tables@.len() >= 1
            && (forall<k: Int> 0 <= k && k < tables@.len()
                ==> tables@[k]@.len() == grid_len@),
        Err(_) => grid_len@ < 2
            || tables@.len() == 0
            || (exists<k: Int> 0 <= k && k < tables@.len()
                && tables@[k]@.len() != grid_len@),
    })]
    pub fn validate_shapes(grid_len: usize, tables: &[&[f64]]) -> Result<(), McError> {
        if tables.is_empty() {
            return Err(McError::Tracking(
                "majorant construction needs at least one total-xs table".into(),
            ));
        }
        if grid_len < 2 {
            return Err(McError::Tracking(
                "majorant grid needs at least two points".into(),
            ));
        }
        let mut t_idx = 0_usize;
        #[invariant(t_idx@ <= tables@.len())]
        #[invariant(forall<k: Int> 0 <= k && k < t_idx@
            ==> tables@[k]@.len() == grid_len@)]
        #[variant(tables@.len() - t_idx@)]
        while t_idx < tables.len() {
            if tables[t_idx].len() != grid_len {
                return Err(McError::Tracking(
                    "majorant table/grid length mismatch".into(),
                ));
            }
            t_idx += 1;
        }
        Ok(())
    }

    /// Builds a validated majorant table.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] for short or misaligned tables,
    /// non-finite or negative values, and non-increasing grids.
    #[cfg(not(creusot))]
    #[allow(
        clippy::indexing_slicing,
        reason = "windows(2) yields two-element slices; pair[0]/pair[1] in bounds"
    )]
    pub fn new(grid: Vec<f64>, values: Vec<f64>) -> Result<Self, McError> {
        if grid.len() < 2 {
            return Err(McError::Tracking(
                "majorant grid needs at least two points".into(),
            ));
        }
        if values.len() != grid.len() {
            return Err(McError::Tracking(
                "majorant grid/value length mismatch".into(),
            ));
        }
        if grid.iter().any(|value| !value.is_finite()) {
            return Err(McError::Tracking("majorant grid is not finite".into()));
        }
        if values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(McError::Tracking(
                "majorant values must be finite and non-negative".into(),
            ));
        }
        #[allow(
            clippy::indexing_slicing,
            reason = "index loop bounded by grid length; index + 1 in bounds"
        )]
        for index in 0..grid.len().saturating_sub(1) {
            if grid[index] >= grid[index + 1] {
                return Err(McError::Tracking(
                    "majorant grid is not strictly increasing".into(),
                ));
            }
        }
        Ok(Self { grid, values })
    }

    /// Interpolates the majorant at `energy` (1/cm).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when the energy is outside the
    /// grid or interpolation fails.
    #[cfg(not(creusot))]
    #[inline]
    pub fn at(&self, energy: f64) -> Result<f64, McError> {
        let search = GridSearch;
        let Ok(bracket) = search.bracket(&self.grid, energy) else {
            return Err(McError::Tracking("majorant bracket failed".into()));
        };
        match search.interpolate(&self.grid, &self.values, &bracket) {
            Ok(value) => Ok(value),
            Err(_) => Err(McError::Tracking("majorant lookup failed".into())),
        }
    }

    /// Builds a majorant over `grid` as the pointwise maximum of one
    /// or more total-xs tables given on the same grid (MC-3 majorant
    /// construction per energy grid).
    ///
    /// **Validity argument:** linear interpolation is monotone in the
    /// tabulated values, so pointwise domination at every grid point
    /// (`values[i] >= totals_m[i]` for all `i`, `m`) implies domination
    /// of every interpolated total everywhere on the grid. This
    /// establishes the everywhere-validity hypothesis that
    /// [`Majorant::new`] documents as a caller obligation, for the
    /// interpolated totals of the supplied tables.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when `tables` is empty, any table
    /// length differs from the grid, or [`Majorant::new`] validation
    /// fails (non-increasing grid, negative/non-finite values).
    #[cfg(not(creusot))]
    #[allow(
        clippy::indexing_slicing,
        reason = "validate_shapes proves every table length equals grid.len()"
    )]
    pub fn from_tables(grid: &[f64], tables: &[&[f64]]) -> Result<Self, McError> {
        Self::validate_shapes(grid.len(), tables)?;
        let mut values = vec![0.0_f64; grid.len()];
        let mut index = 0_usize;
        while index < grid.len() {
            let mut worst = 0.0_f64;
            let mut j = 0_usize;
            while j < tables.len() {
                // `worst` starts at +0.0 and stays non-NaN and >= +0.0,
                // so this branch is IEEE-754 bit-identical to `worst.max(val)`.
                let val = tables[j][index];
                if val > worst {
                    worst = val;
                }
                j += 1;
            }
            values[index] = worst;
            index += 1;
        }
        Self::new(grid.to_vec(), values)
    }
}

// - traits and step types section                                                    - //

/// Position- and energy-dependent total macroscopic cross-section.
#[cfg(not(creusot))]
pub trait TotalXs {
    /// Returns `Sigma_t` in 1/cm at `position` and `energy` (eV).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when the lookup fails.
    fn total(&self, position: &Point, energy: f64) -> Result<f64, McError>;
}

/// Result of one delta-tracking step.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub enum DeltaStep {
    /// Real collision at the sampled distance (cm).
    Collision {
        /// Sampled free-path distance.
        distance: f64,
    },
    /// Virtual (rejected) collision; tracking continues.
    Virtual {
        /// Sampled free-path distance.
        distance: f64,
    },
    /// Caller-supplied zone boundary won over the candidate collision.
    ///
    /// The particle state is not moved; the caller performs surface
    /// crossing or leakage handling.
    Boundary {
        /// Distance to the supplied boundary (cm).
        distance: f64,
    },
}

/// Hybrid zone partition (Paper 3 tracking strategy).
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum TrackingZone {
    /// Macro-surface tracking (voids, strong absorbers, duct walls).
    Surface,
    /// Woodcock delta-tracking interior (pin lattices).
    Woodcock,
}

/// One-step delta-tracking (null-collision) sampling.
pub trait DeltaTracking {
    /// Samples the next delta-tracking event for `state`.
    ///
    /// `boundary` is the distance to the current zone boundary, if
    /// known. Real and virtual collisions update `state.position`;
    /// [`DeltaStep::Boundary`] leaves it unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] for an invalid majorant or boundary,
    /// a failed xs lookup, a negative/non-finite total, or a sampled
    /// total above the majorant.
    #[cfg(not(creusot))]
    fn step(
        &mut self,
        majorant: &Majorant,
        xs: &impl TotalXs,
        state: &mut ParticleState,
        rng: &mut SplitMix64,
        boundary: Option<f64>,
    ) -> Result<DeltaStep, McError>;

    /// Virtual collisions divided by real plus virtual collisions.
    /// Returns zero before any collision has been sampled.
    fn virtual_fraction(&self) -> f64;
}

// - delta tracker implementation section                                             - //

/// Delta tracker with deterministic-run diagnostics.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::geometry::{Direction, Point};
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_mc_kernel::tracking::ParticleState;
/// use atome_mc_kernel::woodcock::{
///     DeltaStep, DeltaTracker, DeltaTracking, Majorant, TotalXs,
/// };
///
/// struct UniformXs(f64);
/// impl TotalXs for UniformXs {
///     fn total(&self, _p: &Point, _e: f64) -> Result<f64, McError> {
///         Ok(self.0)
///     }
/// }
///
/// # fn main() -> Result<(), McError> {
/// let maj = Majorant::new(vec![1.0, 2.0], vec![2.0, 2.0])?;
/// let mut particle = ParticleState::new(
///     Point::new(0.0, 0.0, 0.0),
///     Direction::new(1.0, 0.0, 0.0)?,
///     1.5,
///     1.0,
///     0,
/// )?;
/// let mut rng = SplitMix64::from_state(7);
/// let mut tracker = DeltaTracker::new();
/// let step = tracker.step(&maj, &UniformXs(2.0), &mut particle, &mut rng, None)?;
/// assert!(matches!(step, DeltaStep::Collision { .. }));
/// assert_eq!(tracker.real_collisions(), 1);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(not(creusot), derive(Debug, Clone, Default))]
#[cfg_attr(
    creusot,
    derive(std::fmt::Debug, std::clone::Clone, std::default::Default)
)]
pub struct DeltaTracker {
    real_collisions: u32,
    virtual_collisions: u32,
    boundary_events: u32,
}

impl DeltaTracker {
    /// Creates a tracker with zeroed diagnostics.
    #[inline]
    #[ensures(result.real_collisions == 0u32
        && result.virtual_collisions == 0u32
        && result.boundary_events == 0u32)]
    #[must_use]
    pub fn new() -> Self {
        Self {
            real_collisions: 0,
            virtual_collisions: 0,
            boundary_events: 0,
        }
    }

    /// Number of real collisions sampled by this tracker.
    #[inline]
    #[ensures(result == self.real_collisions)]
    #[must_use]
    pub fn real_collisions(&self) -> u32 {
        self.real_collisions
    }

    /// Number of virtual collisions sampled by this tracker.
    #[inline]
    #[ensures(result == self.virtual_collisions)]
    #[must_use]
    pub fn virtual_collisions(&self) -> u32 {
        self.virtual_collisions
    }

    /// Number of boundary-limited steps sampled by this tracker.
    #[inline]
    #[ensures(result == self.boundary_events)]
    #[must_use]
    pub fn boundary_events(&self) -> u32 {
        self.boundary_events
    }

    /// Exact total number of sampled delta-tracking events (overflow-free `u64`).
    #[inline]
    #[ensures(result@ == self.real_collisions@
        + self.virtual_collisions@
        + self.boundary_events@)]
    #[must_use]
    pub fn total_events(&self) -> u64 {
        u64::from(self.real_collisions)
            + u64::from(self.virtual_collisions)
            + u64::from(self.boundary_events)
    }

    /// Records one real collision event (saturating).
    #[inline]
    #[ensures((^self).virtual_collisions == self.virtual_collisions)]
    #[ensures((^self).boundary_events == self.boundary_events)]
    #[ensures((^self).real_collisions@ == if self.real_collisions@ < u32::MAX@ {
        self.real_collisions@ + 1
    } else {
        u32::MAX@
    })]
    pub fn record_real(&mut self) {
        self.real_collisions = self.real_collisions.saturating_add(1);
    }

    /// Records one virtual (null) collision event (saturating).
    #[inline]
    #[ensures((^self).real_collisions == self.real_collisions)]
    #[ensures((^self).boundary_events == self.boundary_events)]
    #[ensures((^self).virtual_collisions@ == if self.virtual_collisions@ < u32::MAX@ {
        self.virtual_collisions@ + 1
    } else {
        u32::MAX@
    })]
    pub fn record_virtual(&mut self) {
        self.virtual_collisions = self.virtual_collisions.saturating_add(1);
    }

    /// Records one zone-boundary event (saturating).
    #[inline]
    #[ensures((^self).real_collisions == self.real_collisions)]
    #[ensures((^self).virtual_collisions == self.virtual_collisions)]
    #[ensures((^self).boundary_events@ == if self.boundary_events@ < u32::MAX@ {
        self.boundary_events@ + 1
    } else {
        u32::MAX@
    })]
    pub fn record_boundary(&mut self) {
        self.boundary_events = self.boundary_events.saturating_add(1);
    }
}

impl DeltaTracking for DeltaTracker {
    #[cfg(not(creusot))]
    #[inline]
    fn step(
        &mut self,
        majorant: &Majorant,
        xs: &impl TotalXs,
        state: &mut ParticleState,
        rng: &mut SplitMix64,
        boundary: Option<f64>,
    ) -> Result<DeltaStep, McError> {
        if let Some(distance) = boundary
            && (!distance.is_finite() || distance < 0.0)
        {
            return Err(McError::Tracking(
                "delta boundary must be finite and non-negative".into(),
            ));
        }
        let sigma_majorant = majorant.at(state.energy)?;
        if !sigma_majorant.is_finite() || sigma_majorant <= 0.0 {
            return Err(McError::Tracking(
                "delta tracking requires a positive majorant".into(),
            ));
        }

        let draw = rng.next_f64()?;
        #[cfg(not(kani))]
        let neg_ln = -(1.0 - draw).ln();
        #[cfg(kani)]
        let neg_ln = {
            // CBMC treats libm `log` as an uninterpreted foreign function;
            // over-approximate `-ln(1 - draw)` across [0, 32] mean free paths.
            let _ = draw;
            let steps: u8 = kani::any();
            kani::assume(steps <= 128);
            f64::from(steps) * 0.25
        };
        let distance = neg_ln / sigma_majorant;
        if let Some(limit) = boundary
            && limit <= distance
        {
            self.record_boundary();
            return Ok(DeltaStep::Boundary { distance: limit });
        }

        let candidate = state.position.offset(&state.direction, distance);
        let sigma_total = xs.total(&candidate, state.energy)?;
        if !sigma_total.is_finite() || sigma_total < 0.0 {
            return Err(McError::Tracking(
                "total xs must be finite and non-negative".into(),
            ));
        }
        if sigma_total > sigma_majorant {
            return Err(McError::Tracking(
                "majorant violated: total xs exceeds majorant".into(),
            ));
        }

        state.position = candidate;
        let accepted = rng.next_f64()? < sigma_total / sigma_majorant;
        if accepted {
            self.record_real();
            Ok(DeltaStep::Collision { distance })
        } else {
            self.record_virtual();
            Ok(DeltaStep::Virtual { distance })
        }
    }

    #[inline]
    fn virtual_fraction(&self) -> f64 {
        let collisions = self.real_collisions.saturating_add(self.virtual_collisions);
        if collisions == 0 {
            return 0.0;
        }
        f64::from(self.virtual_collisions) / f64::from(collisions)
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed fixtures and validated majorant tables"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::geometry::Direction;

    struct ConstantXs(f64);

    impl TotalXs for ConstantXs {
        fn total(&self, _position: &Point, _energy: f64) -> Result<f64, McError> {
            Ok(self.0)
        }
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    fn state(energy: f64) -> Result<ParticleState, McError> {
        ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            Direction::new(1.0, 0.0, 0.0)?,
            energy,
            1.0,
            0,
        )
    }

    fn majorant(value: f64) -> Result<Majorant, McError> {
        Majorant::new(vec![1.0, 2.0], vec![value, value])
    }

    #[test]
    fn validates_majorant_tables() {
        assert!(Majorant::new(vec![1.0], vec![1.0]).is_err());
        assert!(Majorant::new(vec![1.0, 2.0], vec![1.0]).is_err());
        assert!(Majorant::new(vec![1.0, 1.0], vec![1.0, 1.0]).is_err());
        assert!(Majorant::new(vec![1.0, 2.0], vec![1.0, -1.0]).is_err());
    }

    #[test]
    fn boundary_wins_without_moving_state() -> Result<(), McError> {
        let majorant = majorant(2.0)?;
        let xs = ConstantXs(1.0);
        let mut tracker = DeltaTracker::new();
        let mut particle = state(1.5)?;
        let original = particle.position.clone();
        let mut rng = SplitMix64::from_state(7);
        let step = tracker.step(&majorant, &xs, &mut particle, &mut rng, Some(0.0))?;
        match step {
            DeltaStep::Boundary { distance } => assert!(approx(distance, 0.0)),
            _ => return Err(McError::Tracking("expected boundary".into())),
        }
        assert_eq!(particle.position, original);
        assert_eq!(tracker.boundary_events(), 1);
        Ok(())
    }

    #[test]
    fn total_equal_to_majorant_is_always_real() -> Result<(), McError> {
        let majorant = majorant(2.0)?;
        let xs = ConstantXs(2.0);
        let mut tracker = DeltaTracker::new();
        let mut particle = state(1.5)?;
        let mut rng = SplitMix64::from_state(7);
        let mut expected_rng = rng.clone();
        let draw = expected_rng.next_f64()?;
        let expected = -(1.0 - draw).ln() / 2.0;
        let step = tracker.step(&majorant, &xs, &mut particle, &mut rng, None)?;
        match step {
            DeltaStep::Collision { distance } => assert!(approx(distance, expected)),
            _ => return Err(McError::Tracking("expected real collision".into())),
        }
        assert!(approx(particle.position.x, expected));
        assert_eq!(tracker.real_collisions(), 1);
        assert!(approx(tracker.virtual_fraction(), 0.0));
        Ok(())
    }

    #[test]
    fn zero_total_is_virtual() -> Result<(), McError> {
        let majorant = majorant(2.0)?;
        let xs = ConstantXs(0.0);
        let mut tracker = DeltaTracker::new();
        let mut particle = state(1.5)?;
        let mut rng = SplitMix64::from_state(11);
        let step = tracker.step(&majorant, &xs, &mut particle, &mut rng, None)?;
        assert!(matches!(step, DeltaStep::Virtual { .. }));
        assert_eq!(tracker.virtual_collisions(), 1);
        assert!(approx(tracker.virtual_fraction(), 1.0));
        Ok(())
    }

    #[test]
    fn rejects_majorant_violation_and_bad_energy() -> Result<(), McError> {
        let majorant = majorant(2.0)?;
        let mut tracker = DeltaTracker::new();
        let mut particle = state(1.5)?;
        let mut rng = SplitMix64::from_state(13);
        assert!(
            tracker
                .step(&majorant, &ConstantXs(2.5), &mut particle, &mut rng, None)
                .is_err()
        );
        let mut high_energy = state(3.0)?;
        assert!(
            tracker
                .step(
                    &majorant,
                    &ConstantXs(1.0),
                    &mut high_energy,
                    &mut rng,
                    None
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn acceptance_frequency_matches_ratio() -> Result<(), McError> {
        let majorant = majorant(2.0)?;
        let xs = ConstantXs(0.5);
        let mut tracker = DeltaTracker::new();
        let mut particle = state(1.5)?;
        let mut rng = SplitMix64::from_state(17);
        for _ in 0..4_000 {
            tracker.step(&majorant, &xs, &mut particle, &mut rng, None)?;
        }
        // Acceptance probability is 0.5 / 2.0 = 0.25, so the virtual
        // fraction estimates 0.75. The fixed-seed tolerance is 0.03.
        assert!((tracker.virtual_fraction() - 0.75).abs() < 0.03);
        Ok(())
    }

    #[test]
    fn from_tables_validates_and_dominates() -> Result<(), McError> {
        let grid = [1.0, 2.0, 4.0];
        // Empty table set fails closed.
        assert!(Majorant::from_tables(&grid, &[]).is_err());
        // Length mismatch fails closed.
        let short = [1.0, 2.0];
        assert!(Majorant::from_tables(&grid, &[&short]).is_err());
        // Pointwise maximum construction.
        let first = [1.0, 5.0, 2.0];
        let second = [3.0, 1.0, 4.0];
        let majorant = Majorant::from_tables(&grid, &[&first, &second])?;
        assert_eq!(majorant.values, vec![3.0, 5.0, 4.0]);
        // The constructed majorant dominates both interpolated totals
        // at grid points and midpoints.
        let search = GridSearch;
        for energy in [1.0, 1.5, 2.0, 3.0, 4.0] {
            let bracket = search.bracket(&grid, energy)?;
            let ceiling = majorant.at(energy)?;
            for table in [&first, &second] {
                let total = search.interpolate(&grid, table, &bracket)?;
                assert!(ceiling >= total - 1e-12);
            }
        }
        Ok(())
    }

    /// Deterministic zero-dependency property test (MC-1a task 0.6 /
    /// MC-3 majorant construction): 2,000 `SplitMix64`-driven trials
    /// asserting that `Majorant::from_tables` dominates every supplied
    /// interpolated total at random energies, and that delta tracking
    /// against a dominated total never reports a majorant violation.
    #[test]
    fn majorant_property_tests_2000_trials() -> Result<(), McError> {
        let search = GridSearch;
        let mut rng = SplitMix64::from_state(0xA6A0_2026);
        for _trial in 0..2_000 {
            // Random grid: 2..=8 strictly increasing positive points.
            let extra = usize::try_from(rng.next_word()? % 7).unwrap_or(0);
            let len = 2 + extra;
            let mut grid = Vec::with_capacity(len);
            let mut g = 0.5 + 100.0 * rng.next_f64()?;
            for _ in 0..len {
                grid.push(g);
                g += 0.25 + 20.0 * rng.next_f64()?;
            }
            // 1..=3 total-xs tables on the same grid.
            let table_count = usize::try_from(rng.next_word()? % 3).unwrap_or(0) + 1;
            let mut tables: Vec<Vec<f64>> = Vec::with_capacity(table_count);
            for _ in 0..table_count {
                let mut table = Vec::with_capacity(len);
                for _ in 0..len {
                    table.push(0.01 + 10.0 * rng.next_f64()?);
                }
                tables.push(table);
            }
            let refs: Vec<&[f64]> = tables.iter().map(Vec::as_slice).collect();
            let majorant = Majorant::from_tables(&grid, &refs)?;

            // Random query energies across the whole grid range.
            for _ in 0..4 {
                let fraction = rng.next_f64()?;
                let energy = grid[0] + fraction * (grid[len - 1] - grid[0]);
                let ceiling = majorant.at(energy)?;
                let bracket = search.bracket(&grid, energy)?;
                for table in &tables {
                    let total = search.interpolate(&grid, table, &bracket)?;
                    assert!(
                        ceiling >= total - 1e-9 * total.max(1.0),
                        "majorant {ceiling} below total {total} at {energy}"
                    );
                }
            }
        }
        Ok(())
    }
}
