// SPDX-License-Identifier: MIT

//! Lattice quantization adapter: the f64 -> int boundary for hex-lattice
//! location and multi-cell tracking.
//!
//! Org pattern (atome-core atome-mesh <-> atome-kernel): this module owns
//! the `FloatToInt` boundary that the Creusot-verified kernel must not
//! contain. Not a Creusot target; verified by unit tests + bounded Kani.

use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::{
    Direction, HexLattice, PARALLEL_EPS, Point, axial_to_ring_sector,
    ring_sector_to_axial,
};
use atome_mc_kernel::tracking::{
    MAX_SURFACE_CROSSINGS, ParticleLife, ParticleState, SURFACE_EPS,
};

// - constants section                                                                - //

/// Exact IEEE-754 binary64 value of `sqrt(3)`.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// Exact IEEE-754 binary64 value of `sqrt(3) / 2`.
const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;

/// Exact IEEE-754 binary64 value of `2 / sqrt(3)`.
const TWO_OVER_SQRT_3: f64 = 1.154_700_538_379_251_7;

// - traits section                                                                   - //

/// Lattice coordinate queries.
///
/// `locate(center(c)) == Some(c)` for every valid coordinate `c`.
/// `center(locate(p))` returns the center of the pin cell containing `p`.
///
/// ```
/// use atome_mc_adapter::lattice::LatticeQuery;
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::geometry::HexLattice;
///
/// # fn main() -> Result<(), McError> {
/// let lattice = HexLattice::new(2.0, 2)?;
/// let pin_center = lattice.center(1, 0).ok_or_else(|| McError::Geometry("pin".into()))?;
/// assert_eq!(lattice.locate(&pin_center), Some((1, 0)));
/// # Ok(())
/// # }
/// ```
pub trait LatticeQuery {
    /// Maps a global position to `(ring, sector)`, or `None` outside.
    /// Rounding ties use fixed axial-axis priority q, then r, then s.
    fn locate(&self, p: &Point) -> Option<(u32, u32)>;

    /// Maps valid lattice coordinates to a pin center position.
    ///
    /// Returns `None` when `ring` exceeds the configured ring count, or
    /// when `ring > 0` and `sector >= 6 * ring`; invalid input is never a
    /// panic.
    fn center(&self, ring: u32, sector: u32) -> Option<Point>;

    /// Distance from `p` to the boundary of its own pin (Voronoi) cell
    /// along `dir` (MC-1 lattice tracking).
    ///
    /// The pin cell is the regular hexagon around the located pin
    /// center with apothem `pitch / 2` (flat-to-flat distance equal to
    /// the pitch), extruded along z. The result is the smallest
    /// positive intersection with the six side faces; `None` when `p`
    /// is outside the finite lattice or no side face lies ahead
    /// (purely axial flight inside the infinite extrusion).
    ///
    /// Contract: `p` must lie inside its located cell (guaranteed away
    /// from edges; callers re-locate after every crossing).
    #[must_use]
    fn distance_to_cell_boundary(&self, p: &Point, dir: &Direction) -> Option<f64>;
}

// - helper functions section                                                         - //

/// Rounds fractional axial coordinates to the nearest integer hex via
/// cube-coordinate rounding, preserving `q + r + s == 0`.
///
/// Ties broken by fixed priority: largest residual on `q` recomputes
/// `q`, then `r`, then `s` (matching the `LatticeQuery::locate`
/// priority order q, r, s). Returns `None` outside the safe lattice
/// conversion envelope.
/// Core branchless cube rounding returning rounded `(rq, rr)` floats.
#[inline]
fn cube_round_f64(qf: f64, rf: f64) -> (f64, f64) {
    let sf = -qf - rf;
    let rq0 = qf.round();
    let rr0 = rf.round();
    let rs = sf.round();
    let dq = (rq0 - qf).abs();
    let dr = (rr0 - rf).abs();
    let ds = (rs - sf).abs();
    let rq_alt = -rr0 - rs;
    let rr_alt = -rq0 - rs;
    let fix_q = dq >= dr && dq >= ds;
    let fix_r = !fix_q && dr >= ds;
    let rq = if fix_q { rq_alt } else { rq0 };
    let rr = if fix_r { rr_alt } else { rr0 };
    (rq, rr)
}

/// Rounds fractional axial coordinates to the nearest integer hex via
/// cube-coordinate rounding, preserving `q + r + s == 0`.
///
/// Ties broken by fixed priority: largest residual on `q` recomputes
/// `q`, then `r`, then `s` (matching the `LatticeQuery::locate`
/// priority order q, r, s). Returns `None` outside the safe lattice
/// conversion envelope.
#[cfg(test)]
#[inline]
fn cube_round(qf: f64, rf: f64) -> Option<(i32, i32)> {
    let (rq, rr) = cube_round_f64(qf, rf);
    // Keep every downstream cube operation far inside i32 range. The
    // locate guard is tighter (self.rings() + 2); this is a second boundary.
    let conversion_limit = f64::from(atome_mc_kernel::geometry::MAX_HEX_RINGS) + 4.0;
    if !rq.is_finite()
        || !rr.is_finite()
        || rq.abs() > conversion_limit
        || rr.abs() > conversion_limit
    {
        return None;
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "finite integral values are explicitly bounded by the lattice envelope"
    )]
    Some((rq as i32, rr as i32))
}

/// Cold fallback for subnormal pitches where `1.0 / pitch` overflows to `inf`.
#[cold]
#[inline(never)]
fn fractional_axial_subnormal(p: &Point, pitch: f64) -> Option<(f64, f64)> {
    let denom = pitch * SQRT_3;
    let rf = (2.0 * p.y) / denom;
    let qx = p.x / pitch;
    if !rf.is_finite() || !qx.is_finite() {
        return None;
    }
    Some((qx - 0.5 * rf, rf))
}

/// Maps a Cartesian point to rounded axial coordinates `(q, r)` within the
/// lattice conversion envelope (caller checks final `ring <= lattice.rings()`).
#[inline]
fn locate_axial_raw(lattice: &HexLattice, p: &Point) -> Option<(i32, i32)> {
    if !p.x.is_finite() || !p.y.is_finite() {
        return None;
    }
    // Fractional axial coordinates for a pointy-top lattice with
    // basis (pitch, 0) and (pitch/2, sqrt(3)*pitch/2):
    //   r = (2 / sqrt(3)) * y / pitch
    //   q = x / pitch - r / 2
    // Subnormal pitches are dispatched to a cold helper so LLVM never
    // speculatively executes three divisions on the normal hot path.
    let pitch = lattice.pitch();
    let (qf, rf) = if pitch >= f64::MIN_POSITIVE {
        let inv_pitch = 1.0 / pitch;
        let rf = (p.y * TWO_OVER_SQRT_3) * inv_pitch;
        let qx = p.x * inv_pitch;
        if !rf.is_finite() || !qx.is_finite() {
            return None;
        }
        (qx - 0.5 * rf, rf)
    } else {
        fractional_axial_subnormal(p, pitch)?
    };
    if !qf.is_finite() || !rf.is_finite() {
        return None;
    }
    // Reject distant coordinates before rounding or integer conversion.
    // The final ring check remains authoritative.
    let limit = f64::from(lattice.rings()) + 2.0;
    if qf.abs() > limit || rf.abs() > limit || (qf + rf).abs() > limit {
        return None;
    }
    let (rq, rr) = cube_round_f64(qf, rf);
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "qf, rf, and qf + rf are finite and bounded by MAX_HEX_RINGS + 2"
    )]
    Some((rq as i32, rr as i32))
}

/// Maps a Cartesian point to finite-lattice axial coordinates `(q, r)`,
/// returning `None` outside the configured ring count or conversion envelope.
#[inline]
fn locate_axial(lattice: &HexLattice, p: &Point) -> Option<(i32, i32)> {
    let (q, r) = locate_axial_raw(lattice, p)?;
    let s = 0_i32.wrapping_sub(q).wrapping_sub(r);
    let ring = q.unsigned_abs().max(r.unsigned_abs()).max(s.unsigned_abs());
    if ring > lattice.rings() {
        return None;
    }
    Some((q, r))
}

/// Smallest positive intersection distance with a pair of parallel hex faces
/// `n·(x - center) = ±apothem`, or `f64::INFINITY` when parallel or behind.
#[inline]
fn hex_pair_hit(proj: f64, denom: f64, apothem: f64) -> f64 {
    if denom.abs() < PARALLEL_EPS {
        return f64::INFINITY;
    }
    let (signed_proj, abs_denom) = if denom > 0.0 {
        (proj, denom)
    } else {
        (-proj, -denom)
    };
    let near = signed_proj - apothem;
    if near > 0.0 {
        return near / abs_denom;
    }
    let far = signed_proj + apothem;
    if far > 0.0 {
        far / abs_denom
    } else {
        f64::INFINITY
    }
}

/// Smallest positive distance from `p` along `dir` to a pointy-top hexagon
/// centered at `(cx, cy)` with apothem `apothem`.
#[inline]
fn hex_boundary_distance(
    cx: f64,
    cy: f64,
    apothem: f64,
    p: &Point,
    dir: &Direction,
) -> Option<f64> {
    let dx = cx - p.x;
    let dy = cy - p.y;
    let hx = 0.5 * dx;
    let hy = HALF_SQRT_3 * dy;
    let hu = 0.5 * dir.u;
    let hv = HALF_SQRT_3 * dir.v;
    let t0 = hex_pair_hit(dx, dir.u, apothem);
    let t1 = hex_pair_hit(hy + hx, hv + hu, apothem);
    let t2 = hex_pair_hit(hy - hx, hv - hu, apothem);
    let best = t0.min(t1).min(t2);
    if best.is_finite() { Some(best) } else { None }
}

// - lattice query implementation section                                             - //

impl LatticeQuery for HexLattice {
    #[inline]
    fn locate(&self, p: &Point) -> Option<(u32, u32)> {
        let (q, r) = locate_axial_raw(self, p)?;
        let (ring, sector) = axial_to_ring_sector(q, r);
        if ring > self.rings() {
            return None;
        }
        Some((ring, sector))
    }

    #[inline]
    fn center(&self, ring: u32, sector: u32) -> Option<Point> {
        if ring > self.rings() {
            return None;
        }
        if ring == 0 && sector > 0 {
            return None;
        }
        if ring > 0 && sector >= 6 * ring {
            return None;
        }
        let (q, r) = ring_sector_to_axial(ring, sector);
        let qf = f64::from(q);
        let rf = f64::from(r);
        let pitch = self.pitch();
        let x = pitch * (qf + 0.5 * rf);
        let y = pitch * HALF_SQRT_3 * rf;
        Some(Point::new(x, y, 0.0))
    }
    /// Distance from `p` to the boundary of its own pin (Voronoi) cell
    /// along `dir` (MC-1 lattice tracking).
    ///
    /// The pin cell is the regular hexagon around the located pin
    /// center with apothem `pitch / 2` (flat-to-flat distance equal to
    /// the pitch), extruded along z. The result is the smallest
    /// positive intersection with the six side faces; `None` when `p`
    /// is outside the finite lattice or no side face lies ahead
    /// (purely axial flight inside the infinite extrusion).
    ///
    /// Contract: `p` must lie inside its located cell (guaranteed away
    /// from edges; callers re-locate after every crossing).
    #[inline]
    fn distance_to_cell_boundary(&self, p: &Point, dir: &Direction) -> Option<f64> {
        let (q, r) = locate_axial(self, p)?;
        let qf = f64::from(q);
        let rf = f64::from(r);
        let pitch = self.pitch();
        let cx = pitch * (qf + 0.5 * rf);
        let cy = pitch * HALF_SQRT_3 * rf;
        hex_boundary_distance(cx, cy, 0.5 * pitch, p, dir)
    }
}

// - enumerations section                                                             - //

/// Outcome of one lattice-tracking advance.
#[derive(Debug, Clone, PartialEq)]
pub enum LatticeStep {
    /// Crossed into a neighboring pin cell.
    Crossed {
        /// Distance flown to the cell boundary (cm).
        distance: f64,
        /// Pin coordinate `(ring, sector)` before the crossing.
        from: (u32, u32),
        /// Pin coordinate `(ring, sector)` after the crossing.
        to: (u32, u32),
    },
    /// Leaked out of the finite lattice.
    Leaked {
        /// Distance flown to the outer boundary (cm).
        distance: f64,
    },
}

// - structures section                                                               - //

/// Hex-lattice multi-cell tracker.
///
/// Advances a particle through the pin cells of a [`HexLattice`]: each
/// step flies to the nearest of the current pin-cell boundary and the
/// finite lattice outer boundary. Cell transitions are resolved by
/// re-locating after the crossing — lattice boundaries are implicit
/// (Voronoi faces), not CSG surfaces. The outer boundary wins ties,
/// so leaving an outer pin through its outer face is leakage. The
/// lattice is extruded along z without axial boundaries (MVP); purely
/// axial flight has no boundary ahead and fails closed.
#[derive(Debug, Clone, Copy, Default)]
pub struct LatticeTracker;

impl LatticeTracker {
    /// Creates a lattice tracker.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Advances `state` to the next pin-cell boundary or lattice leak.
    ///
    /// ```
    /// use atome_mc_kernel::error::McError;
    /// use atome_mc_kernel::geometry::{Direction, HexLattice, Point};
    /// use atome_mc_adapter::lattice::{LatticeStep, LatticeTracker};
    /// use atome_mc_kernel::tracking::ParticleState;
    ///
    /// # fn main() -> Result<(), McError> {
    /// let lattice = HexLattice::new(2.0, 2)?;
    /// let tracker = LatticeTracker::new();
    /// let direction = Direction::new(1.0, 0.0, 0.0)?;
    /// let mut state =
    ///     ParticleState::new(Point::new(0.0, 0.0, 0.0), direction, 1.0e6, 1.0, 0)?;
    /// // One step from the central pin center crosses into the +x neighbor.
    /// let step = tracker.advance(&lattice, &mut state)?;
    /// assert!(matches!(step, LatticeStep::Crossed { .. }));
    /// assert_eq!(state.cell, 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] when the crossing budget is
    /// exhausted, the particle starts outside the finite lattice, no
    /// boundary lies ahead (purely axial flight), or the post-crossing
    /// locate/cell-id resolution fails.
    pub fn advance(
        &self,
        lattice: &HexLattice,
        state: &mut ParticleState,
    ) -> Result<LatticeStep, McError> {
        if state.crossings >= MAX_SURFACE_CROSSINGS {
            return Err(McError::Tracking(
                "surface-crossing budget exhausted".into(),
            ));
        }
        let (q, r) = locate_axial(lattice, &state.position).ok_or_else(|| {
            McError::Tracking("particle outside the finite lattice".into())
        })?;
        let from = axial_to_ring_sector(q, r);
        let pitch = lattice.pitch();
        let qf = f64::from(q);
        let rf = f64::from(r);
        let cx = pitch * (qf + 0.5 * rf);
        let cy = pitch * HALF_SQRT_3 * rf;
        let cell =
            hex_boundary_distance(cx, cy, 0.5 * pitch, &state.position, &state.direction);
        let outer_apothem = (f64::from(lattice.rings()) + 0.5) * pitch;
        let outer = hex_boundary_distance(
            0.0,
            0.0,
            outer_apothem,
            &state.position,
            &state.direction,
        );
        let (distance, leaked) = match (cell, outer) {
            (Some(cell), Some(outer)) => {
                if outer <= cell {
                    (outer, true)
                } else {
                    (cell, false)
                }
            }
            (Some(cell), None) => (cell, false),
            (None, Some(outer)) => (outer, true),
            (None, None) => {
                return Err(McError::Tracking(
                    "no lattice boundary ahead (axial flight)".into(),
                ));
            }
        };
        state.crossings = state.crossings.saturating_add(1);
        let eps = SURFACE_EPS * distance.max(1.0);
        state.position = state.position.offset(&state.direction, distance + eps);
        if leaked {
            state.life = ParticleLife::Leaked;
            return Ok(LatticeStep::Leaked { distance });
        }
        let to = lattice.locate(&state.position).ok_or_else(|| {
            McError::Tracking("lattice locate failed after cell crossing".into())
        })?;
        let cell_id = lattice.cell_id(to.0, to.1).ok_or_else(|| {
            McError::Tracking("lattice cell id failed after crossing".into())
        })?;
        state.cell = cell_id;
        state.life = ParticleLife::Crossed;
        Ok(LatticeStep::Crossed { distance, from, to })
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_kernel::error::McError;
    use atome_mc_kernel::geometry::{Direction, HexLattice, MAX_HEX_RINGS, Point};
    use atome_mc_kernel::tracking::ParticleState;

    fn dir(u: f64, v: f64, w: f64) -> Result<Direction, McError> {
        Direction::new(u, v, w)
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn no_hit_geo() -> McError {
        McError::Geometry("expected a hit".into())
    }

    #[test]
    fn cube_round_rejects_out_of_envelope() {
        assert!(cube_round(1e20, 0.0).is_none());
        assert!(cube_round(f64::NAN, 0.0).is_none());
    }

    #[test]
    fn hex_lattice_center_ring_zero() -> Result<(), McError> {
        let lattice = HexLattice::new(2.0, 3)?;
        let center = lattice.center(0, 0).ok_or_else(no_hit_geo)?;
        assert!(approx(center.x, 0.0));
        assert!(approx(center.y, 0.0));
        assert!(approx(center.z, 0.0));
        // Sector > 0 on ring 0 is invalid.
        assert!(lattice.center(0, 1).is_none());
        Ok(())
    }

    #[test]
    fn hex_lattice_center_ring_one_six_sectors() -> Result<(), McError> {
        let pitch = 2.0;
        let lattice = HexLattice::new(pitch, 3)?;
        let sqrt3 = 3.0_f64.sqrt();
        // Ring 1 has 6 sectors at the 6 corners of the ring-1 hexagon.
        // Sector 0: +x corner -> (pitch, 0)
        let c0 = lattice.center(1, 0).ok_or_else(no_hit_geo)?;
        assert!(approx(c0.x, pitch));
        assert!(approx(c0.y, 0.0));
        // Sector 1: upper-right -> (pitch/2, pitch*sqrt(3)/2)
        let c1 = lattice.center(1, 1).ok_or_else(no_hit_geo)?;
        assert!(approx(c1.x, pitch / 2.0));
        assert!(approx(c1.y, pitch * sqrt3 / 2.0));
        // Sector 2: upper-left -> (-pitch/2, pitch*sqrt(3)/2)
        let c2 = lattice.center(1, 2).ok_or_else(no_hit_geo)?;
        assert!(approx(c2.x, -pitch / 2.0));
        assert!(approx(c2.y, pitch * sqrt3 / 2.0));
        // Sector 3: -x -> (-pitch, 0)
        let c3 = lattice.center(1, 3).ok_or_else(no_hit_geo)?;
        assert!(approx(c3.x, -pitch));
        assert!(approx(c3.y, 0.0));
        // Sector 4: lower-left -> (-pitch/2, -pitch*sqrt(3)/2)
        let c4 = lattice.center(1, 4).ok_or_else(no_hit_geo)?;
        assert!(approx(c4.x, -pitch / 2.0));
        assert!(approx(c4.y, -pitch * sqrt3 / 2.0));
        // Sector 5: lower-right -> (pitch/2, -pitch*sqrt(3)/2)
        let c5 = lattice.center(1, 5).ok_or_else(no_hit_geo)?;
        assert!(approx(c5.x, pitch / 2.0));
        assert!(approx(c5.y, -pitch * sqrt3 / 2.0));
        // Sector 6 is out of range for ring 1.
        assert!(lattice.center(1, 6).is_none());
        Ok(())
    }

    #[test]
    fn hex_lattice_locate_center_roundtrip() -> Result<(), McError> {
        let lattice = HexLattice::new(1.5, MAX_HEX_RINGS)?;
        // Representative rings include both outermost rings; every valid
        // sector must satisfy locate(center(r, s)) == (r, s).
        for ring in [0, 1, 2, 5, MAX_HEX_RINGS - 1, MAX_HEX_RINGS] {
            let max_sector = if ring == 0 { 1 } else { 6 * ring };
            for sector in 0..max_sector {
                let center = lattice.center(ring, sector).ok_or_else(no_hit_geo)?;
                let located = lattice.locate(&center).ok_or_else(no_hit_geo)?;
                assert_eq!(
                    located,
                    (ring, sector),
                    "roundtrip failed for ring={ring} sector={sector} \
                     center=({:.6}, {:.6})",
                    center.x,
                    center.y
                );
            }
        }
        Ok(())
    }

    #[test]
    fn hex_lattice_locate_outside_returns_none() -> Result<(), McError> {
        let lattice = HexLattice::new(1.0, 2)?;
        // Far outside the finite lattice.
        assert!(lattice.locate(&Point::new(100.0, 0.0, 0.0)).is_none());
        assert!(lattice.locate(&Point::new(0.0, 100.0, 0.0)).is_none());
        assert!(lattice.locate(&Point::new(-100.0, -100.0, 0.0)).is_none());
        // Extreme finite inputs must be rejected before integer rounding.
        assert!(lattice.locate(&Point::new(-1e20, 0.0, 0.0)).is_none());
        assert!(lattice.locate(&Point::new(1e20, -1e20, 0.0)).is_none());
        // Non-finite inputs.
        assert!(lattice.locate(&Point::new(f64::NAN, 0.0, 0.0)).is_none());
        assert!(
            lattice
                .locate(&Point::new(0.0, f64::INFINITY, 0.0))
                .is_none()
        );
        // Finite Cartesian input can still overflow axial derivation.
        let tiny_pitch = HexLattice::new(f64::MIN_POSITIVE, 0)?;
        assert!(tiny_pitch.locate(&Point::new(1.0, 1.0, 0.0)).is_none());
        Ok(())
    }

    #[test]
    fn hex_lattice_locate_near_center_maps_to_ring_zero() -> Result<(), McError> {
        let lattice = HexLattice::new(2.0, 3)?;
        // Points very close to origin should map to ring 0, sector 0.
        let p = Point::new(0.01, 0.01, 0.0);
        let located = lattice.locate(&p).ok_or_else(no_hit_geo)?;
        assert_eq!(located, (0, 0));
        Ok(())
    }

    #[test]
    fn hex_lattice_center_out_of_range_returns_none() -> Result<(), McError> {
        let lattice = HexLattice::new(1.0, 2)?;
        // Ring beyond configured rings.
        assert!(lattice.center(3, 0).is_none());
        assert!(lattice.center(u32::MAX, 0).is_none());
        // Sector beyond 6*ring.
        assert!(lattice.center(2, 12).is_none());
        assert!(lattice.center(2, 13).is_none());
        Ok(())
    }

    #[test]
    fn hex_lattice_distance_queries_analytic() -> Result<(), McError> {
        let pitch = 2.0;
        let lattice = HexLattice::new(pitch, 2)?;
        let origin = Point::new(0.0, 0.0, 0.0);
        let plus_x = dir(1.0, 0.0, 0.0)?;
        // Cell boundary from the pin center: apothem along +x.
        let cell = lattice
            .distance_to_cell_boundary(&origin, &plus_x)
            .ok_or_else(no_hit_geo)?;
        assert!(approx(cell, pitch / 2.0));
        // Cell boundary along 30 degrees: circumradius.
        let h = 3.0_f64.sqrt() / 2.0;
        let corner_dir = dir(h, 0.5, 0.0)?;
        let corner = lattice
            .distance_to_cell_boundary(&origin, &corner_dir)
            .ok_or_else(no_hit_geo)?;
        assert!(approx(corner, pitch / 3.0_f64.sqrt()));
        // Off-center cell exit: apothem - d.
        let off = Point::new(0.5, 0.0, 0.0);
        let cell_off = lattice
            .distance_to_cell_boundary(&off, &plus_x)
            .ok_or_else(no_hit_geo)?;
        assert!(approx(cell_off, pitch / 2.0 - 0.5));
        // Lattice outer boundary from the origin: (rings + 0.5) * pitch.
        let outer = lattice
            .distance_to_lattice_boundary(&origin, &plus_x)
            .ok_or_else(no_hit_geo)?;
        assert!(approx(outer, 2.5 * pitch));
        // Ring-0 lattice: outer boundary equals the cell boundary.
        let single = HexLattice::new(pitch, 0)?;
        let single_outer = single
            .distance_to_lattice_boundary(&origin, &plus_x)
            .ok_or_else(no_hit_geo)?;
        assert!(approx(single_outer, pitch / 2.0));
        // Purely axial flight: no side face ahead -> None.
        let axial = dir(0.0, 0.0, 1.0)?;
        assert!(lattice.distance_to_cell_boundary(&origin, &axial).is_none());
        assert!(
            lattice
                .distance_to_lattice_boundary(&origin, &axial)
                .is_none()
        );
        // Outside the finite lattice: cell query returns None.
        let far = Point::new(100.0, 0.0, 0.0);
        assert!(lattice.distance_to_cell_boundary(&far, &plus_x).is_none());
        Ok(())
    }

    #[test]
    fn lattice_tracker_walks_cells_then_leaks() -> Result<(), McError> {
        use atome_mc_kernel::geometry::HexLattice;
        // Tolerance above the SURFACE_EPS push accumulation (~1e-9 per
        // crossing), far below the physical pitch scale.
        fn approx_loose(a: f64, b: f64) -> bool {
            (a - b).abs() < 1e-6
        }
        let pitch = 2.0;
        let lattice = HexLattice::new(pitch, 2)?;
        let tracker = LatticeTracker::new();
        let mut state = ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        // Step 1: central pin -> +x neighbor at the apothem (1.0).
        match tracker.advance(&lattice, &mut state)? {
            LatticeStep::Crossed { distance, from, to } => {
                assert!(approx_loose(distance, 1.0));
                assert_eq!(from, (0, 0));
                assert_eq!(to, (1, 0));
            }
            LatticeStep::Leaked { .. } => {
                return Err(McError::Tracking("expected cell crossing, got leak".into()));
            }
        }
        assert_eq!(state.cell, 1);
        assert_eq!(state.life, ParticleLife::Crossed);
        // Step 2: ring-1 pin -> ring-2 pin, one pitch further (2.0).
        match tracker.advance(&lattice, &mut state)? {
            LatticeStep::Crossed { distance, to, .. } => {
                assert!(approx_loose(distance, 2.0));
                assert_eq!(to, (2, 0));
            }
            LatticeStep::Leaked { .. } => {
                return Err(McError::Tracking("expected cell crossing, got leak".into()));
            }
        }
        assert_eq!(state.cell, 7);
        // Step 3: outer pin -> lattice outer boundary (tie: the cell's
        // outer face IS the lattice boundary) -> leakage at 2.0.
        match tracker.advance(&lattice, &mut state)? {
            LatticeStep::Leaked { distance } => assert!(approx_loose(distance, 2.0)),
            LatticeStep::Crossed { .. } => {
                return Err(McError::Tracking("expected leakage, got crossing".into()));
            }
        }
        assert_eq!(state.life, ParticleLife::Leaked);
        // Total path from the origin: 1 + 2 + 2 = 5 = (rings + 0.5) * pitch.
        assert!(approx_loose(state.position.x, 2.5 * pitch));
        Ok(())
    }

    #[test]
    fn lattice_tracker_fail_closed() -> Result<(), McError> {
        use atome_mc_kernel::geometry::HexLattice;
        let lattice = HexLattice::new(2.0, 2)?;
        let tracker = LatticeTracker::new();
        // Purely axial flight: no boundary ahead in the extruded MVP.
        let mut axial = ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            dir(0.0, 0.0, 1.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        assert!(tracker.advance(&lattice, &mut axial).is_err());
        // Starting outside the finite lattice.
        let mut outside = ParticleState::new(
            Point::new(100.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        assert!(tracker.advance(&lattice, &mut outside).is_err());
        // Crossing-budget exhaustion.
        let mut exhausted = ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        exhausted.crossings = MAX_SURFACE_CROSSINGS;
        assert!(tracker.advance(&lattice, &mut exhausted).is_err());
        Ok(())
    }
}
