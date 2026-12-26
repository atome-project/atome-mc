// SPDX-License-Identifier: MIT

//! # Tracking — ray advancement, cell search, and particle typestate
//!
//! Stateless CSG ray tracker ([`CsTracker`]) and validated [`ParticleState`]
//! lifecycle machine. Multi-cell hex lattice tracking lives in
//! `atome-mc-adapter::lattice` (outside the Creusot `FloatToInt` boundary).
//!
//! ## Invariants and fail-closed bounds
//!
//! - [`ParticleState::new`] enforces positive finite energy and weight.
//! - Reaching [`MAX_SURFACE_CROSSINGS`] returns [`McError::Tracking`]
//!   instead of looping indefinitely; normal leakage returns `Ok(None)` and
//!   sets `state.life = ParticleLife::Leaked`.
//! - Kani `check_track_loop_terminates` verifies bounded termination.
//!
//! ```
//! use atome_mc_kernel::error::McError;
//! use atome_mc_kernel::geometry::{Direction, Geometry, Point};
//! use atome_mc_kernel::tracking::{
//!     CsTracker, ParticleLife, ParticleState, Tracker,
//! };
//! # fn main() -> Result<(), McError> {
//! let slab = Geometry::slab_x(10.0)?;
//! let mut state = ParticleState::new(
//!     Point::new(2.0, 0.0, 0.0),
//!     Direction::new(1.0, 0.0, 0.0)?,
//!     1.0e6,
//!     1.0,
//!     0,
//! )?;
//! assert!(CsTracker.advance(&slab, &mut state)?.is_none());
//! assert_eq!(state.life, ParticleLife::Leaked);
//! # Ok(())
//! # }
//! ```

use crate::error::McError;
use crate::geometry::{CellId, Direction, Point, Sense, SurfaceId};
#[cfg(not(creusot))]
use crate::geometry::{Geometry, Surface};
use creusot_std::prelude::ensures;
use std::fmt;

// - constants section                                                                - //

/// Hard bound on surface crossings per history segment.
///
/// Every tracking loop carries this bound as its termination variant
/// (Creusot) and as its Kani unwind bound.
pub const MAX_SURFACE_CROSSINGS: u32 = 10_000;

/// Push distance past a crossed surface, scaled by the crossing
/// distance, to avoid re-intersecting the same surface at `t ≈ 0`.
pub const SURFACE_EPS: f64 = 1e-9;

// - structures and enumerations section                                              - //

/// A ray: origin + unit direction.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Ray {
    /// Ray origin.
    pub origin: Point,
    /// Ray direction (unit invariant, see [`Direction`]).
    pub dir: Direction,
}

/// A surface crossing found along a ray.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Hit {
    /// Distance from the ray origin (cm); strictly positive.
    pub distance: f64,
    /// Crossed surface.
    pub surface: SurfaceId,
    /// Side the particle ends up on.
    pub sense: Sense,
}

/// Particle life-cycle states (typestate machine).
///
/// Transitions are exhaustive and verified in Creusot at MC-1:
/// `Flying -> Crossed -> Flying | Collided`,
/// `Collided -> Absorbed | Fissioned | Flying`, any state -> `Leaked`.
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Clone, Copy)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum ParticleLife {
    /// In flight between collisions.
    Flying,
    /// Just crossed a surface.
    Crossed,
    /// Just collided.
    Collided,
    /// Absorbed (capture).
    Absorbed,
    /// Absorbed in fission (secondaries banked).
    Fissioned,
    /// Escaped the geometry.
    Leaked,
}

impl ParticleLife {
    /// Returns `true` for absorbing terminal life-cycle states
    /// (`Absorbed`, `Fissioned`, `Leaked`).
    #[inline]
    #[ensures(result == match self {
        Self::Absorbed | Self::Fissioned | Self::Leaked => true,
        _ => false,
    })]
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Absorbed | Self::Fissioned | Self::Leaked)
    }

    /// Validates one typestate transition `self -> next`.
    ///
    /// Terminal states admit no outgoing transitions; active states follow the
    /// documented transport life-cycle machine.
    #[inline]
    #[ensures(match self {
        Self::Absorbed | Self::Fissioned | Self::Leaked => !result,
        _ => true,
    })]
    #[ensures(match (self, next) {
        (Self::Flying | Self::Crossed | Self::Collided, Self::Leaked) => result,
        _ => true,
    })]
    #[must_use]
    pub fn can_transition_to(self, next: Self) -> bool {
        match self {
            Self::Flying => {
                matches!(next, Self::Crossed | Self::Collided | Self::Leaked)
            }
            Self::Crossed => {
                matches!(next, Self::Flying | Self::Collided | Self::Leaked)
            }
            Self::Collided => matches!(
                next,
                Self::Absorbed | Self::Fissioned | Self::Flying | Self::Leaked
            ),
            Self::Absorbed | Self::Fissioned | Self::Leaked => false,
        }
    }
}

impl fmt::Debug for ParticleLife {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Flying => "Flying",
            Self::Crossed => "Crossed",
            Self::Collided => "Collided",
            Self::Absorbed => "Absorbed",
            Self::Fissioned => "Fissioned",
            Self::Leaked => "Leaked",
        };
        f.write_str(name)
    }
}

/// Mutable particle state threaded through tracking.
///
/// **Invariants** (Creusot at MC-1): `energy > 0`, `weight > 0`,
/// `crossings <= MAX_SURFACE_CROSSINGS`, `direction` unit length.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct ParticleState {
    /// Current position.
    pub position: Point,
    /// Current flight direction.
    pub direction: Direction,
    /// Kinetic energy (eV).
    pub energy: f64,
    /// Statistical weight.
    pub weight: f64,
    /// Current life-cycle state.
    pub life: ParticleLife,
    /// Surfaces crossed so far in this segment.
    pub crossings: u32,
    /// Current cell (updated on crossing).
    pub cell: CellId,
}

// - traits section                                                                   - //

/// Tracking queries over a [`Geometry`].
#[cfg(not(creusot))]
pub trait Tracker {
    /// Distance to the nearest surface crossing along `ray`.
    fn distance_to_boundary(&self, geo: &Geometry, ray: &Ray) -> Option<Hit>;

    /// Cell containing `p`, or `None` outside the geometry.
    fn locate(&self, geo: &Geometry, p: &Point) -> Option<CellId>;

    /// Advances `state` to the next boundary crossing.
    ///
    /// Returns `Ok(Some(hit))` on a crossing into another in-geometry
    /// cell, `Ok(None)` when the particle leaked out of the bounded
    /// region (life set to [`ParticleLife::Leaked`]).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when the crossing budget is
    /// exhausted (lost particle).
    ///
    /// Deviation from the scaffold spec: leakage is `Ok(None)`, not an
    /// error — leaking is normal physics, not a failure.
    fn advance(
        &self,
        geo: &Geometry,
        state: &mut ParticleState,
    ) -> Result<Option<Hit>, McError>;

    /// Advances `state` through an already computed boundary `hit`.
    ///
    /// `hit` must come from [`Tracker::distance_to_boundary`] for the
    /// state's current position and direction. Reusing it guarantees
    /// that the distance scored by the caller is exactly the distance
    /// crossed, without a second ray-cast.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] for an invalid hit or an exhausted
    /// crossing budget. Leakage is `Ok(None)`, as in [`Tracker::advance`].
    fn cross_surface(
        &self,
        geo: &Geometry,
        state: &mut ParticleState,
        hit: &Hit,
    ) -> Result<Option<Hit>, McError>;
}

// - tracker implementation section                                                   - //

/// Stateless CSG tracker (impl target for [`Tracker`], MVP).
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone, Copy, Default)]
pub struct CsTracker;

impl ParticleState {
    /// Creates a flying particle; validates positivity invariants.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] on non-finite or non-positive
    /// energy or weight.
    #[cfg(not(creusot))]
    #[inline]
    pub fn new(
        position: Point,
        direction: Direction,
        energy: f64,
        weight: f64,
        cell: CellId,
    ) -> Result<Self, McError> {
        if !energy.is_finite() || energy <= 0.0 || !weight.is_finite() || weight <= 0.0 {
            return Err(McError::Tracking(
                "non-positive or non-finite energy/weight".into(),
            ));
        }
        Ok(Self {
            position,
            direction,
            energy,
            weight,
            life: ParticleLife::Flying,
            crossings: 0,
            cell,
        })
    }

    /// Checks whether the surface-crossing budget remains strictly below
    /// [`MAX_SURFACE_CROSSINGS`].
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when the budget is exhausted.
    #[inline]
    #[ensures(match result {
        Ok(()) => self.crossings@ < MAX_SURFACE_CROSSINGS@,
        Err(_) => self.crossings@ >= MAX_SURFACE_CROSSINGS@,
    })]
    pub fn check_crossing_budget(&self) -> Result<(), McError> {
        if self.crossings >= MAX_SURFACE_CROSSINGS {
            return Err(McError::Tracking(
                "surface-crossing budget exhausted".into(),
            ));
        }
        Ok(())
    }

    /// Consumes one surface-crossing step if below [`MAX_SURFACE_CROSSINGS`],
    /// returning the updated crossing count.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] without mutating `self.crossings` when
    /// the budget is already exhausted.
    #[inline]
    #[ensures(match result {
        Ok(next) => self.crossings@ < MAX_SURFACE_CROSSINGS@
            && next@ == self.crossings@ + 1
            && (^self).crossings == next
            && (^self).crossings@ <= MAX_SURFACE_CROSSINGS@,
        Err(_) => self.crossings@ >= MAX_SURFACE_CROSSINGS@
            && (^self).crossings == self.crossings,
    })]
    pub fn consume_crossing(&mut self) -> Result<u32, McError> {
        if self.crossings >= MAX_SURFACE_CROSSINGS {
            return Err(McError::Tracking(
                "surface-crossing budget exhausted".into(),
            ));
        }
        self.crossings += 1;
        Ok(self.crossings)
    }
}

#[cfg(not(creusot))]
impl Tracker for CsTracker {
    #[inline]
    fn distance_to_boundary(&self, geo: &Geometry, ray: &Ray) -> Option<Hit> {
        let mut best: Option<(f64, usize)> = None;
        let mut index = 0_usize;
        while index < geo.surfaces.len() {
            let Some(surface) = geo.surfaces.get(index) else {
                break;
            };
            if let Some(t) = surface.intersect(&ray.origin, &ray.dir) {
                let better = match best {
                    None => true,
                    Some((best_t, _)) => t < best_t,
                };
                if better {
                    best = Some((t, index));
                }
            }
            index += 1;
        }
        let (t, index) = best?;
        let surface = geo.surfaces.get(index)?;
        // Sense = side just past the crossing (relative epsilon), computed
        // once for the winning surface rather than for rejected candidates.
        // Branch is IEEE-754 bit-identical to `t.max(1.0)` (even on NaN).
        let scale = if t > 1.0 { t } else { 1.0 };
        let eps = SURFACE_EPS * scale;
        let past = ray.origin.offset(&ray.dir, t + eps);
        let sense = if surface.level(&past) > 0.0 {
            Sense::Positive
        } else {
            Sense::Negative
        };
        Some(Hit {
            distance: t,
            surface: index,
            sense,
        })
    }

    #[inline]
    fn locate(&self, geo: &Geometry, p: &Point) -> Option<CellId> {
        geo.locate(p)
    }

    #[inline]
    fn advance(
        &self,
        geo: &Geometry,
        state: &mut ParticleState,
    ) -> Result<Option<Hit>, McError> {
        state.check_crossing_budget()?;
        let ray = Ray {
            origin: state.position.clone(),
            dir: state.direction.clone(),
        };
        let Some(hit) = self.distance_to_boundary(geo, &ray) else {
            state.life = ParticleLife::Leaked;
            return Ok(None);
        };
        self.cross_surface(geo, state, &hit)
    }

    #[inline]
    fn cross_surface(
        &self,
        geo: &Geometry,
        state: &mut ParticleState,
        hit: &Hit,
    ) -> Result<Option<Hit>, McError> {
        state.check_crossing_budget()?;
        if !hit.distance.is_finite() || hit.distance <= 0.0 {
            return Err(McError::Tracking("invalid boundary hit distance".into()));
        }
        let _ = state.consume_crossing()?;
        let eps = SURFACE_EPS * hit.distance.max(1.0);
        state.position = state.position.offset(&state.direction, hit.distance + eps);
        if let Some(cell) = self.locate(geo, &state.position) {
            state.cell = cell;
            state.life = ParticleLife::Crossed;
            Ok(Some(hit.clone()))
        } else {
            // Crossed out of the bounded region: leakage.
            state.life = ParticleLife::Leaked;
            Ok(None)
        }
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed fixtures and tracker-validated hits"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::geometry::{Cell, CellOp, Plane, SurfaceKind};

    fn dir(u: f64, v: f64, w: f64) -> Result<Direction, McError> {
        Direction::new(u, v, w)
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn no_hit() -> McError {
        McError::Tracking("expected a boundary hit".into())
    }

    #[test]
    fn distance_to_boundary_slab() -> Result<(), McError> {
        let geo = Geometry::slab_x(10.0)?;
        let tracker = CsTracker;
        let ray = Ray {
            origin: Point::new(5.0, 0.0, 0.0),
            dir: dir(1.0, 0.0, 0.0)?,
        };
        let hit = tracker
            .distance_to_boundary(&geo, &ray)
            .ok_or_else(no_hit)?;
        assert!(approx(hit.distance, 5.0));
        assert_eq!(hit.surface, 1);
        assert_eq!(hit.sense, Sense::Positive);
        let back = Ray {
            origin: Point::new(5.0, 0.0, 0.0),
            dir: dir(-1.0, 0.0, 0.0)?,
        };
        let hit_back = tracker
            .distance_to_boundary(&geo, &back)
            .ok_or_else(no_hit)?;
        assert!(approx(hit_back.distance, 5.0));
        assert_eq!(hit_back.surface, 0);
        assert_eq!(hit_back.sense, Sense::Negative);
        Ok(())
    }

    #[test]
    fn advance_crosses_then_leaks() -> Result<(), McError> {
        // Union of two adjacent slabs sharing the x=10 surface, so the
        // first crossing stays inside the geometry.
        let normal = dir(1.0, 0.0, 0.0)?;
        let geo = Geometry {
            surfaces: vec![
                SurfaceKind::Plane(Plane::new(&normal, 0.0)?),
                SurfaceKind::Plane(Plane::new(&normal, -10.0)?),
                SurfaceKind::Plane(Plane::new(&normal, -20.0)?),
            ],
            root: Cell::Op {
                op: CellOp::Union,
                left: Box::new(Cell::Op {
                    op: CellOp::Intersection,
                    left: Box::new(Cell::Region {
                        surface: 0,
                        sense: Sense::Positive,
                    }),
                    right: Box::new(Cell::Region {
                        surface: 1,
                        sense: Sense::Negative,
                    }),
                }),
                right: Box::new(Cell::Op {
                    op: CellOp::Intersection,
                    left: Box::new(Cell::Region {
                        surface: 1,
                        sense: Sense::Positive,
                    }),
                    right: Box::new(Cell::Region {
                        surface: 2,
                        sense: Sense::Negative,
                    }),
                }),
            },
        };
        let tracker = CsTracker;
        let mut state = ParticleState::new(
            Point::new(5.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        let first = tracker
            .advance(&geo, &mut state)?
            .ok_or_else(|| McError::Tracking("expected internal crossing".into()))?;
        assert!(approx(first.distance, 5.0));
        assert_eq!(state.life, ParticleLife::Crossed);
        let second = tracker.advance(&geo, &mut state)?;
        assert!(second.is_none());
        assert_eq!(state.life, ParticleLife::Leaked);
        Ok(())
    }

    #[test]
    fn cross_surface_reuses_hit_and_rejects_invalid_distance() -> Result<(), McError> {
        let geo = Geometry::slab_x(10.0)?;
        let tracker = CsTracker;
        let mut state = ParticleState::new(
            Point::new(5.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        let ray = Ray {
            origin: state.position.clone(),
            dir: state.direction.clone(),
        };
        let hit = tracker
            .distance_to_boundary(&geo, &ray)
            .ok_or_else(no_hit)?;
        let outcome = tracker.cross_surface(&geo, &mut state, &hit)?;
        assert!(outcome.is_none());
        assert_eq!(state.life, ParticleLife::Leaked);
        assert_eq!(state.crossings, 1);
        let expected_x = 10.0 + SURFACE_EPS * hit.distance;
        assert!((state.position.x - expected_x).abs() < 1e-12);

        let mut invalid_state = ParticleState::new(
            Point::new(5.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        let invalid = Hit {
            distance: f64::NAN,
            surface: hit.surface,
            sense: hit.sense,
        };
        assert!(
            tracker
                .cross_surface(&geo, &mut invalid_state, &invalid)
                .is_err()
        );
        assert_eq!(invalid_state.crossings, 0);
        assert_eq!(invalid_state.position.x.to_bits(), 5.0_f64.to_bits());
        Ok(())
    }

    #[test]
    fn advance_budget_exhaustion_errors() -> Result<(), McError> {
        let geo = Geometry::slab_x(10.0)?;
        let tracker = CsTracker;
        let mut state = ParticleState::new(
            Point::new(5.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        state.crossings = MAX_SURFACE_CROSSINGS;
        assert!(state.check_crossing_budget().is_err());
        assert!(state.consume_crossing().is_err());
        assert!(tracker.advance(&geo, &mut state).is_err());
        assert!(ParticleLife::Leaked.is_terminal());
        assert!(!ParticleLife::Flying.is_terminal());
        assert!(ParticleLife::Flying.can_transition_to(ParticleLife::Crossed));
        assert!(ParticleLife::Collided.can_transition_to(ParticleLife::Fissioned));
        assert!(!ParticleLife::Absorbed.can_transition_to(ParticleLife::Flying));
        Ok(())
    }

    #[test]
    fn particle_state_validates_invariants() {
        let position = Point::new(0.0, 0.0, 0.0);
        let direction = Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        };
        assert!(
            ParticleState::new(position.clone(), direction.clone(), 0.0, 1.0, 0).is_err()
        );
        assert!(
            ParticleState::new(position.clone(), direction.clone(), 1.0, -1.0, 0)
                .is_err()
        );
        assert!(ParticleState::new(position, direction, f64::NAN, 1.0, 0).is_err());
    }
}
