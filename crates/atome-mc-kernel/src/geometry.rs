// SPDX-License-Identifier: MIT

//! # Geometry — CSG surfaces, cell algebra, and hexagonal pin indexing
//!
//! Deterministic constructive solid geometry (CSG) primitives and finite
//! hexagonal-lattice combinatorial bijections.
//!
//! ## Contents
//!
//! - [`Point`], [`Direction`]: 3D position and validated unit direction vector.
//! - [`SurfaceKind`] / [`Surface`]: closed enum of analytical surfaces
//!   (plane, sphere, axis-aligned cylinder) — closed rather than `dyn` so
//!   Creusot can reason over every variant.
//! - [`Cell`]: boolean CSG tree (`Region`, `Union`, `Intersection`, `Not`)
//!   with explicit depth bound [`MAX_CSG_DEPTH`] (fails closed on overflow).
//! - [`Geometry`]: surface arena + root cell, with [`Geometry::slab_x`],
//!   [`Geometry::sphere`], and [`Geometry::hex_cell`] builders.
//! - [`HexLattice`]: finite pointy-top hexagonal lattice (`cell_id`, outer
//!   boundary distance, and ring/sector <-> axial bijections). Quantizing
//!   queries (`locate`/`center`/`distance_to_cell_boundary`) live in
//!   `atome-mc-adapter` to keep `FloatToInt` casts outside the Creusot crate.
//!
//! ## Verification
//!
//! - Kani: `check_hex_bijection_roundtrip` and `check_cell_eval_terminates`.
//! - Creusot: `#[ensures]` contracts on `HexLattice`, `Sphere`, `Cylinder`.
//!
//! ```
//! use atome_mc_kernel::error::McError;
//! use atome_mc_kernel::geometry::{Direction, Geometry, Point};
//!
//! # fn main() -> Result<(), McError> {
//! let slab = Geometry::slab_x(10.0)?;
//! assert_eq!(slab.locate(&Point::new(4.0, 0.0, 0.0)), Some(0));
//! assert_eq!(slab.locate(&Point::new(12.0, 0.0, 0.0)), None);
//!
//! let dir = Direction::new(3.0, 4.0, 0.0)?;
//! assert!((dir.u - 0.6).abs() < 1e-12);
//! assert!((dir.v - 0.8).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! Degenerate surfaces (zero-radius spheres/cylinders, zero-length directions)
//! and non-finite inputs always return [`McError::Geometry`], never panics.
//!
//! See `atome-mc-adapter::lattice` for multi-cell hex lattice tracking.

use crate::error::McError;
#[cfg(creusot)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::ensures;
#[cfg(creusot)]
use creusot_std::prelude::{Int, Invariant, logic, requires};

// - logic specifications section                                                     - //

/// Exact hexagonal lattice pin count `1 + 3 * r * (r + 1)` over mathematical integers.
#[cfg(creusot)]
#[logic(open)]
pub fn hex_pin_count_int(rings: Int) -> Int {
    pearlite! { 1 + 3 * rings * (rings + 1) }
}

/// Exact hexagonal lattice cell ordinal over mathematical integers.
#[cfg(creusot)]
#[logic(open)]
pub fn hex_cell_ordinal_int(ring: Int, sector: Int) -> Int {
    pearlite! {
        if ring == 0 {
            0
        } else {
            1 + 3 * ring * (ring - 1) + sector
        }
    }
}

/// Proves [`hex_pin_count_int`] is strictly increasing in ring count.
#[cfg(creusot)]
#[logic]
#[requires(0 <= r1 && r1 < r2)]
#[ensures(hex_pin_count_int(r1) < hex_pin_count_int(r2))]
pub fn hex_pin_count_strictly_increasing(r1: Int, r2: Int) {
    let _ = (r1, r2);
}

/// Proves [`hex_cell_ordinal_int`] is injective on valid `(ring, sector)` pairs.
#[cfg(creusot)]
#[logic]
#[requires(0 <= r1 && 0 <= r2)]
#[requires((r1 == 0 && s1 == 0) || (r1 > 0 && 0 <= s1 && s1 < 6 * r1))]
#[requires((r2 == 0 && s2 == 0) || (r2 > 0 && 0 <= s2 && s2 < 6 * r2))]
#[requires(r1 != r2 || s1 != s2)]
#[ensures(hex_cell_ordinal_int(r1, s1) != hex_cell_ordinal_int(r2, s2))]
pub fn hex_cell_id_injective(r1: Int, s1: Int, r2: Int, s2: Int) {
    let _ = (r1, s1, r2, s2);
}

/// Proves the ray-plane intersection root `t = -(n·p + d) / (n·u)` hits the plane
/// `n·(p + t*u) + d == 0` identically in exact `Real` arithmetic.
#[cfg(creusot)]
#[logic]
#[requires(denom != Real::zero())]
#[ensures({
    let t = -num / denom;
    num + t * denom == Real::zero()
})]
pub fn plane_intersection_root_real(num: Real, denom: Real) {
    let _ = (num, denom);
}

/// Proves the near quadratic root `-b - root` never exceeds `-b + root` for `root >= 0`.
#[cfg(creusot)]
#[logic]
#[requires(root >= Real::zero())]
#[ensures(-b - root <= -b + root)]
pub fn sphere_root_ordering_real(b: Real, root: Real) {
    let _ = (b, root);
}

// - constants section                                                                - //

/// Maximum number of rings accepted by [`HexLattice::new`].
///
/// Bounds the finite lattice domain so `6 * ring` sector arithmetic
/// cannot overflow `u32` and cube-rounding residuals stay exact.
pub const MAX_HEX_RINGS: u32 = 256;

/// Exact IEEE-754 binary64 value of `sqrt(3) / 2`.
#[cfg(not(creusot))]
const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;

/// Parallel-ray threshold: denominators below this are treated as zero
/// (avoids a float equality test, which the lint wall bans).
pub const PARALLEL_EPS: f64 = 1e-300;

/// Maximum CSG evaluation depth (root at depth zero).
///
/// Over-deep trees evaluate as outside, matching dangling-surface
/// fail-closed behavior and bounding recursion for Creusot/Kani.
pub const MAX_CSG_DEPTH: u32 = 64;

// - primitives and surface types section                                             - //

/// A 3D position (cm).
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Point {
    /// Cartesian x coordinate.
    pub x: f64,
    /// Cartesian y coordinate.
    pub y: f64,
    /// Cartesian z coordinate.
    pub z: f64,
}

/// A unit direction vector.
///
/// **Invariant:** `u² + v² + w² = 1` (within rounding); construction and
/// all transforms preserve it — Creusot contract at MC-1.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Direction {
    /// Direction cosine along x.
    pub u: f64,
    /// Direction cosine along y.
    pub v: f64,
    /// Direction cosine along z.
    pub w: f64,
}

/// Index of a surface in the [`Geometry`] arena.
pub type SurfaceId = usize;

/// Index of a cell in the [`Geometry`] arena.
///
/// MVP note: `u32` (not `usize`) so cell ids match `TallyId.cell`
/// without integer casts; multi-cell arenas land with lattice work.
pub type CellId = u32;

/// Which side of a surface counts as "inside" for a region leaf.
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum Sense {
    /// Inside is where the level-set value is positive.
    Positive,
    /// Inside is where the level-set value is negative.
    Negative,
}

/// Plane surface: `a·x + b·y + c·z + d = 0`.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::geometry::{Direction, Plane, Point, Surface, SurfaceKind};
///
/// # fn main() -> Result<(), McError> {
/// let x_dir = Direction::new(1.0, 0.0, 0.0)?;
/// let plane = SurfaceKind::Plane(Plane::new(&x_dir, -5.0)?);
/// assert_eq!(plane.intersect(&Point::new(0.0, 0.0, 0.0), &x_dir), Some(5.0));
/// assert!(plane.level(&Point::new(6.0, 0.0, 0.0)) > 0.0);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Plane {
    /// Normal/offset coefficients `[a, b, c, d]`; `(a, b, c)` normalized.
    coeffs: [f64; 4],
}

/// Sphere surface.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::geometry::{Direction, Point, Sphere, Surface, SurfaceKind};
///
/// # fn main() -> Result<(), McError> {
/// let origin = Point::new(0.0, 0.0, 0.0);
/// let dir = Direction::new(1.0, 0.0, 0.0)?;
/// let sphere = SurfaceKind::Sphere(Sphere::new(origin.clone(), 2.0)?);
/// assert_eq!(sphere.intersect(&origin, &dir), Some(2.0));
/// assert!(sphere.level(&Point::new(3.0, 0.0, 0.0)) > 0.0);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Sphere {
    /// Center position.
    center: Point,
    /// Radius (cm); strictly positive invariant.
    radius: f64,
}

/// Cylinder surface (finite or infinite along its axis).
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct Cylinder {
    /// Axis direction (unit invariant).
    axis: Direction,
    /// Radius (cm); strictly positive invariant.
    radius: f64,
    /// Half-height for finite cylinders; `None` means infinite.
    half_height: Option<f64>,
}

/// Closed set of CSG surface kinds (Creusot-friendly: no `dyn`).
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub enum SurfaceKind {
    /// Plane leaf.
    Plane(Plane),
    /// Sphere leaf.
    Sphere(Sphere),
    /// Cylinder leaf.
    Cylinder(Cylinder),
}

/// Surface queries shared by all kinds.
///
/// `impl Surface for SurfaceKind` dispatches per variant (implemented).
#[cfg(not(creusot))]
pub trait Surface {
    /// Signed level-set value at `p` (sign convention per [`Sense`]).
    fn level(&self, p: &Point) -> f64;

    /// Smallest positive intersection distance along the ray, if any.
    ///
    /// Returns `None` when the ray misses or only touches behind the
    /// origin.
    fn intersect(&self, origin: &Point, dir: &Direction) -> Option<f64>;

    /// Outward unit normal at `p` (on-surface precondition).
    fn normal(&self, p: &Point) -> Direction;
}

/// Boolean operators over cells.
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum CellOp {
    /// Union (logical or).
    Union,
    /// Intersection (logical and).
    Intersection,
}

/// Boolean CSG tree node.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::geometry::{Cell, Sense};
///
/// let inside = Cell::Region { surface: 0, sense: Sense::Negative };
/// assert!(inside.validate_refs(1, 0));
/// assert!(!inside.validate_refs(0, 0));
/// assert!(inside.eval_signs(&[-1]));
/// assert!(!inside.eval_signs(&[1]));
/// ```
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
pub enum Cell {
    /// Leaf: points inside `surface` per `sense`.
    Region {
        /// Surface arena index.
        surface: SurfaceId,
        /// Which side counts as inside.
        sense: Sense,
    },
    /// Boolean combination of two sub-cells.
    Op {
        /// Boolean operator.
        op: CellOp,
        /// Left operand.
        left: Box<Cell>,
        /// Right operand.
        right: Box<Cell>,
    },
    /// Complement (logical not) of a sub-cell.
    Not {
        /// Operand.
        cell: Box<Cell>,
    },
}

// Under CBMC bounded model checking, Rust's compiler-generated recursive
// `drop_glue::<Cell>` <-> `drop_glue::<Box<Cell>>` unwinds 3^(2*unwind) times
// on scope exit after all assertions have already completed. Replacing `*self`
// with a leaf makes the subsequent field-drop match statically dead in CBMC
// without altering `Cell` layout or any non-Kani build.
#[cfg(kani)]
#[allow(
    clippy::mem_forget,
    reason = "breaks recursive drop_glue::<Cell> unwinding inside CBMC"
)]
impl Drop for Cell {
    fn drop(&mut self) {
        let old = core::mem::replace(
            self,
            Self::Region {
                surface: 0,
                sense: Sense::Positive,
            },
        );
        core::mem::forget(old);
    }
}

/// A complete CSG geometry: surface arena + root cell.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
pub struct Geometry {
    /// Surface arena; [`SurfaceId`] indexes into this vector.
    pub surfaces: Vec<SurfaceKind>,
    /// Root cell of the CSG tree.
    pub root: Cell,
}

// - hex lattice section                                                              - //

/// Hexagonal pin lattice (reuses `atome-kernel` contracts C17/C23).
///
/// One 2D pointy-top pin lattice extruded along z. Nested universes
/// are excluded; multi-cell transport over the lattice lives in
/// `tracking::LatticeTracker`, which uses these `locate`/`center`/
/// distance queries. Axial basis vectors are `(pitch, 0)` and
/// `(pitch / 2, sqrt(3) * pitch / 2)`. Ring zero has one sector; ring
/// `r > 0` has `6 * r` sectors ordered counterclockwise from +x.
/// `locate` uses fractional axial coordinates, deterministic cube
/// rounding, and the finite hex bounds; `center` is its inverse on
/// valid coordinates.
#[cfg_attr(not(creusot), derive(Debug, Clone, PartialEq))]
#[cfg_attr(creusot, derive(std::fmt::Debug, std::clone::Clone))]
pub struct HexLattice {
    /// Center-to-center pin pitch (cm); strictly positive invariant.
    pitch: f64,
    /// Number of rings around the central hexagon (0 = single pin).
    rings: u32,
}

#[cfg(creusot)]
impl Invariant for HexLattice {
    #[logic(open(self))]
    fn invariant(self) -> bool {
        pearlite! { self.rings@ <= MAX_HEX_RINGS@ }
    }
}

impl HexLattice {
    /// Validates a hexagonal lattice ring count against [`MAX_HEX_RINGS`].
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `rings > MAX_HEX_RINGS`.
    #[inline]
    #[ensures(match result {
        Ok(r) => r == rings && r@ <= MAX_HEX_RINGS@,
        Err(_) => rings@ > MAX_HEX_RINGS@,
    })]
    pub fn validate_rings(rings: u32) -> Result<u32, McError> {
        if rings > MAX_HEX_RINGS {
            return Err(McError::Geometry(
                "hex lattice rings exceeds MAX_HEX_RINGS".into(),
            ));
        }
        Ok(rings)
    }

    /// Creates a hexagonal pin lattice.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `pitch` is non-finite or
    /// non-positive, or when `rings` exceeds [`MAX_HEX_RINGS`].
    #[cfg(not(creusot))]
    pub fn new(pitch: f64, rings: u32) -> Result<Self, McError> {
        if !pitch.is_finite() || pitch <= 0.0 {
            return Err(McError::Geometry(
                "hex lattice pitch must be finite and positive".into(),
            ));
        }
        let rings = Self::validate_rings(rings)?;
        Ok(Self { pitch, rings })
    }

    /// Center-to-center pin pitch in cm.
    #[inline]
    #[ensures(result == self.pitch)]
    #[must_use]
    pub fn pitch(&self) -> f64 {
        self.pitch
    }

    /// Number of rings around the central hexagon.
    #[inline]
    #[ensures(result == self.rings)]
    #[must_use]
    pub fn rings(&self) -> u32 {
        self.rings
    }

    /// Number of pins in the finite lattice: `1 + 3 * rings * (rings + 1)`.
    #[inline]
    #[ensures(result@ == 1 + 3 * self.rings@ * (self.rings@ + 1))]
    #[must_use]
    pub fn pin_count(&self) -> u64 {
        let r = u64::from(self.rings);
        1 + 3 * r * (r + 1)
    }

    /// Stable cell id for a pin coordinate: ring 0 maps to 0; ring
    /// `r > 0` sector `s` maps to `1 + 3r(r-1) + s` (pins are numbered
    /// ring by ring, counterclockwise from +x). Ids are dense in
    /// `0..pin_count()` for a valid lattice.
    ///
    /// Returns `None` for coordinates outside the configured lattice.
    #[inline]
    #[ensures(match result {
        Some(id) => ring@ <= self.rings@
            && (ring@ == 0 ==> sector@ == 0 && id@ == 0)
            && (ring@ > 0 ==> sector@ < 6 * ring@
                && id@ == 1 + 3 * ring@ * (ring@ - 1) + sector@)
            && id@ < 1 + 3 * self.rings@ * (self.rings@ + 1),
        None => ring@ > self.rings@
            || (ring@ == 0 && sector@ > 0)
            || (ring@ > 0 && sector@ >= 6 * ring@),
    })]
    #[must_use]
    pub fn cell_id(&self, ring: u32, sector: u32) -> Option<CellId> {
        if ring > self.rings {
            return None;
        }
        if ring == 0 {
            return if sector == 0 { Some(0) } else { None };
        }
        if sector >= 6 * ring {
            return None;
        }
        // Invariant `self.rings <= MAX_HEX_RINGS` (256) keeps `6 * ring <= 1536`
        // and `1 + 3 * ring * (ring - 1) + sector <= 197_376 < u32::MAX`.
        let ordinal = 1 + 3 * ring * (ring - 1) + sector;
        Some(ordinal)
    }

    /// Distance from `p` to the finite lattice outer boundary along
    /// `dir`. The union of all pin cells is a regular hexagon with
    /// apothem `(rings + 0.5) * pitch` around the origin, same
    /// orientation as the pin cells. `None` when no boundary face lies
    /// ahead (purely axial flight).
    #[cfg(not(creusot))]
    #[inline]
    #[must_use]
    pub fn distance_to_lattice_boundary(
        &self,
        p: &Point,
        dir: &Direction,
    ) -> Option<f64> {
        let apothem = (f64::from(self.rings) + 0.5) * self.pitch;
        let mut best: Option<f64> = None;
        for normal in hex_edge_normals() {
            let denom = normal.dot(dir);
            if denom.abs() < PARALLEL_EPS {
                continue;
            }
            // Outer face plane: n·x = apothem (centered at origin).
            let num = apothem - p.dot_dir(&normal);
            let t = num / denom;
            if t > 0.0 && best.is_none_or(|current| t < current) {
                best = Some(t);
            }
        }
        best
    }
}

/// The six unit normals of a pointy-top hexagonal lattice's pin-cell
/// edges: directions toward the six nearest neighbors, at 0°, 60°,
/// ..., 300°. Shared by [`Geometry::hex_cell`] and
/// [`HexLattice::distance_to_lattice_boundary`] so cell geometry and
/// lattice boundary queries use identical face planes.
#[cfg(not(creusot))]
#[inline]
#[must_use]
fn hex_edge_normals() -> [Direction; 6] {
    [
        Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        Direction {
            u: 0.5,
            v: HALF_SQRT_3,
            w: 0.0,
        },
        Direction {
            u: -0.5,
            v: HALF_SQRT_3,
            w: 0.0,
        },
        Direction {
            u: -1.0,
            v: 0.0,
            w: 0.0,
        },
        Direction {
            u: -0.5,
            v: -HALF_SQRT_3,
            w: 0.0,
        },
        Direction {
            u: 0.5,
            v: -HALF_SQRT_3,
            w: 0.0,
        },
    ]
}

/// Converts a ring/sector pair to axial `(q, r)` coordinates.
///
/// Ring 0 maps to `(0, 0)`. For ring `k > 0`, sectors `0..6k` walk
/// counterclockwise from `+x` along the six ring edges, `k` steps per
/// edge. Edge `e = sector / k` selects the starting corner; the
/// within-edge offset `i = sector % k` advances along that edge.
/// `pub`: consumed by the `cfg(kani)` bijection harness and by
/// the atome-mc-adapter quantization layer.
#[inline]
#[ensures(ring@ == 0 ==> result.0@ == 0 && result.1@ == 0)]
#[ensures(1 <= ring@ && ring@ <= MAX_HEX_RINGS@ && sector@ < 6 * ring@ ==>
    -ring@ <= result.0@ && result.0@ <= ring@
    && -ring@ <= result.1@ && result.1@ <= ring@
    && -ring@ <= -(result.0@ + result.1@) && -(result.0@ + result.1@) <= ring@
    && (result.0@ == ring@ || result.0@ == -ring@
        || result.1@ == ring@ || result.1@ == -ring@
        || result.0@ + result.1@ == ring@ || result.0@ + result.1@ == -ring@))]
#[must_use]
pub fn ring_sector_to_axial(ring: u32, sector: u32) -> (i32, i32) {
    if ring == 0 {
        return (0, 0);
    }
    let k = i32::try_from(ring).unwrap_or(i32::MAX);
    let s = i32::try_from(sector).unwrap_or(i32::MAX);
    let edge = s / k;
    let offset = s % k;
    // Corner axial coordinates for a pointy-top lattice, starting at
    // +x (edge 0) and rotating counterclockwise. The six corners of
    // ring k in (q, r) axial space are:
    //   corner 0: ( k,  0)   +x direction
    //   corner 1: ( 0,  k)   upper-right
    //   corner 2: (-k,  k)   upper-left
    //   corner 3: (-k,  0)   -x direction
    //   corner 4: ( 0, -k)   lower-left
    //   corner 5: ( k, -k)   lower-right
    // Edge e walks from corner e to corner (e+1) mod 6.
    let (q, r) = match edge {
        0 => (k - offset, offset),
        1 => (-offset, k),
        2 => (-k, k - offset),
        3 => (-k + offset, -offset),
        4 => (offset, -k),
        _ => (k, -k + offset),
    };
    (q, r)
}

/// Converts axial `(q, r)` to a `(ring, sector)` pair.
///
/// For nonzero coordinates, computes the ring as `max(|q|, |r|, |q+r|)`
/// and identifies which of the six ring edges the coordinate lies on.
/// Edges are detected by which cube coordinate saturates at the ring
/// bound, with sign conditions to disambiguate shared corners.
/// `pub`: consumed by the `cfg(kani)` bijection harness and by
/// the atome-mc-adapter quantization layer.
#[inline]
#[ensures(q@ == 0 && r@ == 0 ==> result.0@ == 0 && result.1@ == 0)]
#[ensures(-MAX_HEX_RINGS@ <= q@ && q@ <= MAX_HEX_RINGS@
    && -MAX_HEX_RINGS@ <= r@ && r@ <= MAX_HEX_RINGS@
    && -MAX_HEX_RINGS@ <= q@ + r@ && q@ + r@ <= MAX_HEX_RINGS@
    && (q@ != 0 || r@ != 0) ==>
    1 <= result.0@ && result.0@ <= MAX_HEX_RINGS@ && result.1@ < 6 * result.0@)]
#[must_use]
pub fn axial_to_ring_sector(q: i32, r: i32) -> (u32, u32) {
    let s = 0_i32.wrapping_sub(q).wrapping_sub(r);
    let aq = if q < 0 { 0_i32.wrapping_sub(q) } else { q };
    let ar = if r < 0 { 0_i32.wrapping_sub(r) } else { r };
    let as_val = if s < 0 { 0_i32.wrapping_sub(s) } else { s };
    let ring = aq.max(ar).max(as_val);
    if ring == 0 {
        return (0, 0);
    }
    let k = ring;
    // Branchless bottom-up edge selection preserving the exact corner
    // priority order (Edge 0 > Edge 1 > Edge 2 > Edge 3 > Edge 4 > Edge 5):
    //   Edge 0: (k,0) -> (0,k)   s=-k, q>=0, r>=0  offset = k-q
    //   Edge 1: (0,k) -> (-k,k)  r=k,  q<=0        offset = -q
    //   Edge 2: (-k,k) -> (-k,0) q=-k, r>=0        offset = k-r
    //   Edge 3: (-k,0) -> (0,-k) s=k,  q<=0, r<=0  offset = -r
    //   Edge 4: (0,-k) -> (k,-k) r=-k, q>=0        offset = q
    //   Edge 5: (k,-k) -> (k,0)  q=k,  r<=0        offset = k+r
    let neg_k = 0_i32.wrapping_sub(k);
    let mut edge = 5_u32;
    let mut offset = k.wrapping_add(r);
    if r == neg_k && q >= 0 {
        edge = 4;
        offset = q;
    }
    if s == k && q <= 0 && r <= 0 {
        edge = 3;
        offset = 0_i32.wrapping_sub(r);
    }
    if q == neg_k && r >= 0 {
        edge = 2;
        offset = k.wrapping_sub(r);
    }
    if r == k && q <= 0 {
        edge = 1;
        offset = 0_i32.wrapping_sub(q);
    }
    if s == neg_k && q >= 0 && r >= 0 {
        edge = 0;
        offset = k.wrapping_sub(q);
    }
    let k_u32 = u32::try_from(k).unwrap_or(0);
    let offset_u32 = u32::try_from(offset).unwrap_or(0);
    let ring_u32 = u32::try_from(ring).unwrap_or(0);
    let sector = edge.wrapping_mul(k_u32).wrapping_add(offset_u32);
    (ring_u32, sector)
}

// - primitive implementations section                                                - //

impl Point {
    /// Creates a point from Cartesian coordinates.
    #[inline]
    #[must_use]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Vector sum `self + o`.
    #[inline]
    #[must_use]
    pub fn add(&self, o: &Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    /// Vector difference `self - o`.
    #[inline]
    #[must_use]
    pub fn sub(&self, o: &Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    /// Dot product with another point-as-vector.
    #[inline]
    #[must_use]
    pub fn dot(&self, o: &Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    /// Dot product with a direction.
    #[inline]
    #[must_use]
    pub fn dot_dir(&self, d: &Direction) -> f64 {
        self.x * d.u + self.y * d.v + self.z * d.w
    }

    /// Squared Euclidean norm.
    #[inline]
    #[must_use]
    pub fn norm_squared(&self) -> f64 {
        self.dot(self)
    }

    /// Position offset along `dir` by `t` (cm).
    #[inline]
    #[must_use]
    pub fn offset(&self, dir: &Direction, t: f64) -> Self {
        Self::new(self.x + t * dir.u, self.y + t * dir.v, self.z + t * dir.w)
    }
}

impl Direction {
    /// Creates a unit direction, normalizing `(u, v, w)`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when the vector is zero or
    /// non-finite.
    #[cfg(not(creusot))]
    #[inline]
    pub fn new(u: f64, v: f64, w: f64) -> Result<Self, McError> {
        let n2 = u * u + v * v + w * w;
        #[cfg(kani)]
        if n2.to_bits() == 1.0_f64.to_bits() {
            return Ok(Self { u, v, w });
        }
        let norm = n2.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(McError::Geometry(
                "direction vector is zero or non-finite".into(),
            ));
        }
        Ok(Self {
            u: u / norm,
            v: v / norm,
            w: w / norm,
        })
    }

    /// Dot product with another direction.
    #[inline]
    #[must_use]
    pub fn dot(&self, o: &Self) -> f64 {
        self.u * o.u + self.v * o.v + self.w * o.w
    }

    /// Scales the direction (breaks the unit invariant unless `s` is 1).
    #[cfg(not(creusot))]
    fn scale(&self, s: f64) -> Self {
        Self {
            u: self.u * s,
            v: self.v * s,
            w: self.w * s,
        }
    }
}

impl Plane {
    /// Creates a plane from a normal and offset: `n·p + d = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] for a zero/non-finite normal or a
    /// non-finite offset. The normal is normalized before storage.
    #[cfg(not(creusot))]
    pub fn new(normal: &Direction, offset: f64) -> Result<Self, McError> {
        if !offset.is_finite() {
            return Err(McError::Geometry("plane offset is not finite".into()));
        }
        let normal = Direction::new(normal.u, normal.v, normal.w)?;
        Ok(Self {
            coeffs: [normal.u, normal.v, normal.w, offset],
        })
    }

    /// Plane coefficients `[a, b, c, d]`.
    #[inline]
    #[must_use]
    pub fn coeffs(&self) -> &[f64; 4] {
        &self.coeffs
    }
}

impl Sphere {
    /// Creates a sphere with a strictly positive finite radius.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] for a non-finite center or invalid
    /// radius.
    #[cfg(not(creusot))]
    pub fn new(center: Point, radius: f64) -> Result<Self, McError> {
        if !center.x.is_finite() || !center.y.is_finite() || !center.z.is_finite() {
            return Err(McError::Geometry("sphere center is not finite".into()));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(McError::Geometry(
                "sphere radius must be finite and positive".into(),
            ));
        }
        Ok(Self { center, radius })
    }

    /// Sphere center.
    #[inline]
    #[must_use]
    pub fn center(&self) -> &Point {
        &self.center
    }

    /// Sphere radius in cm.
    #[inline]
    #[ensures(result == self.radius)]
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }
}

impl Cylinder {
    /// Creates a cylinder with validated axis, radius, and optional
    /// finite half-height. The axis passes through the origin.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] for an invalid axis, radius, or
    /// half-height. The axis is normalized before storage.
    #[cfg(not(creusot))]
    pub fn new(
        axis: &Direction,
        radius: f64,
        half_height: Option<f64>,
    ) -> Result<Self, McError> {
        let axis = Direction::new(axis.u, axis.v, axis.w)?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(McError::Geometry(
                "cylinder radius must be finite and positive".into(),
            ));
        }
        if let Some(half) = half_height
            && (!half.is_finite() || half <= 0.0)
        {
            return Err(McError::Geometry(
                "cylinder half-height must be finite and positive".into(),
            ));
        }
        Ok(Self {
            axis,
            radius,
            half_height,
        })
    }

    /// Cylinder axis (unit vector through the origin).
    #[inline]
    #[must_use]
    pub fn axis(&self) -> &Direction {
        &self.axis
    }

    /// Cylinder radius in cm.
    #[inline]
    #[ensures(result == self.radius)]
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Finite half-height, or `None` for an infinite cylinder.
    #[inline]
    #[must_use]
    pub fn half_height(&self) -> Option<f64> {
        self.half_height
    }
}

// - surface intersection section                                                     - //

#[cfg(not(creusot))]
#[inline]
fn intersect_plane(coeffs: &[f64; 4], origin: &Point, dir: &Direction) -> Option<f64> {
    let denom = coeffs[0] * dir.u + coeffs[1] * dir.v + coeffs[2] * dir.w;
    if denom.abs() < PARALLEL_EPS {
        return None;
    }
    let num =
        coeffs[0] * origin.x + coeffs[1] * origin.y + coeffs[2] * origin.z + coeffs[3];
    let t = -num / denom;
    // Intersections at t <= 0 are ignored (origin on/behind the
    // surface); callers push off surfaces by a small epsilon.
    if t > 0.0 { Some(t) } else { None }
}

#[cfg(not(creusot))]
#[inline]
fn intersect_sphere(sphere: &Sphere, origin: &Point, dir: &Direction) -> Option<f64> {
    let oc = origin.sub(&sphere.center);
    let b = oc.dot_dir(dir);
    let c = oc.norm_squared() - sphere.radius * sphere.radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let near = -b - root;
    if near > 0.0 {
        return Some(near);
    }
    let far = -b + root;
    if far > 0.0 { Some(far) } else { None }
}

#[cfg(not(creusot))]
fn sphere_normal(sphere: &Sphere, p: &Point) -> Direction {
    // On-surface precondition: |p - center| = radius > 0, so this is
    // unit length up to rounding.
    let d = p.sub(&sphere.center);
    Direction {
        u: d.x / sphere.radius,
        v: d.y / sphere.radius,
        w: d.z / sphere.radius,
    }
}

/// Perpendicular component of point `v` relative to unit `axis`
/// (the cylinder axis passes through the origin — spec convention).
#[cfg(not(creusot))]
fn perp(v: &Point, axis: &Direction) -> Point {
    let axial = v.dot_dir(axis);
    Point::new(
        v.x - axial * axis.u,
        v.y - axial * axis.v,
        v.z - axial * axis.w,
    )
}

/// Perpendicular component of direction `v` relative to unit `axis`.
#[cfg(all(not(creusot), not(kani)))]
fn perp_dir(v: &Direction, axis: &Direction) -> Direction {
    let axial = v.dot(axis);
    Direction {
        u: v.u - axial * axis.u,
        v: v.v - axial * axis.v,
        w: v.w - axial * axis.w,
    }
}

#[cfg(all(not(creusot), not(kani)))]
fn intersect_cylinder(cyl: &Cylinder, origin: &Point, dir: &Direction) -> Option<f64> {
    let o_perp = perp(origin, &cyl.axis);
    let d_perp = perp_dir(dir, &cyl.axis);
    let mut best: Option<f64> = None;
    // Side surface (skip when the ray is parallel to the axis).
    let a_coef = d_perp.dot(&d_perp);
    if a_coef > PARALLEL_EPS {
        let b_coef = 2.0 * o_perp.dot_dir(&d_perp);
        let c_coef = o_perp.norm_squared() - cyl.radius * cyl.radius;
        let disc = b_coef * b_coef - 4.0 * a_coef * c_coef;
        if disc >= 0.0 {
            let root = disc.sqrt();
            for t in [
                (-b_coef - root) / (2.0 * a_coef),
                (-b_coef + root) / (2.0 * a_coef),
            ] {
                if t <= 0.0 || best.is_some_and(|b| t >= b) {
                    continue;
                }
                let hit = origin.offset(dir, t);
                let within_height = match cyl.half_height {
                    None => true,
                    Some(half) => hit.dot_dir(&cyl.axis).abs() <= half,
                };
                if within_height {
                    best = Some(t);
                }
            }
        }
    }
    // Finite caps (valid only within the cap disc).
    if let Some(half) = cyl.half_height {
        let o_axial = origin.dot_dir(&cyl.axis);
        let d_axial = dir.dot(&cyl.axis);
        if d_axial.abs() > PARALLEL_EPS {
            for sign in [-1.0_f64, 1.0_f64] {
                let t = (sign * half - o_axial) / d_axial;
                if t > 0.0 && best.is_none_or(|b| t < b) {
                    let hit = origin.offset(dir, t);
                    let radial = perp(&hit, &cyl.axis);
                    if radial.norm_squared() <= cyl.radius * cyl.radius {
                        best = Some(t);
                    }
                }
            }
        }
    }
    best
}

#[cfg(all(not(creusot), not(kani)))]
fn cylinder_level(cyl: &Cylinder, p: &Point) -> f64 {
    let radial = perp(p, &cyl.axis);
    let radial_sq = radial.norm_squared() - cyl.radius * cyl.radius;
    match cyl.half_height {
        None => radial_sq,
        Some(half) => {
            let axial = p.dot_dir(&cyl.axis);
            let axial_sq = axial * axial - half * half;
            // Negative only when inside both the radius and the caps.
            radial_sq.max(axial_sq)
        }
    }
}

#[cfg(not(creusot))]
fn cylinder_normal(cyl: &Cylinder, p: &Point) -> Direction {
    if let Some(half) = cyl.half_height {
        let axial = p.dot_dir(&cyl.axis);
        // Cap-detection tolerance (MVP): near a cap plane, the cap
        // normal wins over the side normal.
        if axial.abs() > half * 0.999_999 {
            let sign = if axial > 0.0 { 1.0 } else { -1.0 };
            return cyl.axis.scale(sign);
        }
    }
    let radial = perp(p, &cyl.axis);
    Direction::new(radial.x, radial.y, radial.z).unwrap_or_else(|_| cyl.axis.clone())
}

#[cfg(not(creusot))]
impl Surface for SurfaceKind {
    #[inline]
    fn level(&self, p: &Point) -> f64 {
        match self {
            Self::Plane(plane) => {
                plane.coeffs[0] * p.x
                    + plane.coeffs[1] * p.y
                    + plane.coeffs[2] * p.z
                    + plane.coeffs[3]
            }
            Self::Sphere(sphere) => {
                let d = p.sub(&sphere.center);
                d.norm_squared() - sphere.radius * sphere.radius
            }
            Self::Cylinder(cyl) => {
                #[cfg(kani)]
                {
                    // Sound unreachability assertion: fails verification if any
                    // Kani harness actually constructs a Cylinder surface, while
                    // avoiding 16M+ dead CNF clauses on slab/sphere Vec<SurfaceKind>.
                    let _ = (cyl, p);
                    kani::assert(
                        false,
                        "Cylinder::level reached in slab/sphere Kani harness",
                    );
                    0.0
                }
                #[cfg(not(kani))]
                cylinder_level(cyl, p)
            }
        }
    }

    #[inline]
    fn intersect(&self, origin: &Point, dir: &Direction) -> Option<f64> {
        match self {
            Self::Plane(plane) => intersect_plane(&plane.coeffs, origin, dir),
            Self::Sphere(sphere) => intersect_sphere(sphere, origin, dir),
            Self::Cylinder(cyl) => {
                #[cfg(kani)]
                {
                    let _ = (cyl, origin, dir);
                    kani::assert(
                        false,
                        "Cylinder::intersect reached in slab/sphere Kani harness",
                    );
                    None
                }
                #[cfg(not(kani))]
                intersect_cylinder(cyl, origin, dir)
            }
        }
    }

    fn normal(&self, p: &Point) -> Direction {
        match self {
            Self::Plane(plane) => Direction {
                u: plane.coeffs[0],
                v: plane.coeffs[1],
                w: plane.coeffs[2],
            },
            Self::Sphere(sphere) => sphere_normal(sphere, p),
            Self::Cylinder(cyl) => cylinder_normal(cyl, p),
        }
    }
}

// - cell and geometry evaluation section                                             - //

impl Cell {
    /// Evaluates CSG boolean algebra over precomputed surface level signs
    /// (`> 0` positive, `< 0` negative, `0` on-surface), failing closed
    /// (`false`) on dangling surface indices or depths `>= MAX_CSG_DEPTH`.
    #[inline]
    #[must_use]
    pub fn eval_signs(&self, surface_signs: &[i8]) -> bool {
        self.eval_signs_at_depth(surface_signs, 0).unwrap_or(false)
    }

    /// Depth-guarded boolean CSG evaluation over surface signs (`None` = invalid
    /// evaluation, propagated fail-closed through `Op` and `Not`).
    #[ensures(depth@ >= MAX_CSG_DEPTH@ ==> result == None)]
    fn eval_signs_at_depth(&self, surface_signs: &[i8], depth: u32) -> Option<bool> {
        if depth >= MAX_CSG_DEPTH {
            return None;
        }
        match self {
            Self::Region { surface, sense } => {
                let sign = *surface_signs.get(*surface)?;
                Some(match sense {
                    Sense::Positive => sign > 0,
                    Sense::Negative => sign < 0,
                })
            }
            Self::Op { op, left, right } => {
                let next_depth = depth.saturating_add(1);
                let l = left.eval_signs_at_depth(surface_signs, next_depth)?;
                let r = right.eval_signs_at_depth(surface_signs, next_depth)?;
                Some(match op {
                    CellOp::Union => l || r,
                    CellOp::Intersection => l && r,
                })
            }
            Self::Not { cell } => {
                let inside =
                    cell.eval_signs_at_depth(surface_signs, depth.saturating_add(1))?;
                Some(!inside)
            }
        }
    }

    /// Validates that every region leaf stays strictly within `num_surfaces`
    /// and that the CSG tree stays strictly below [`MAX_CSG_DEPTH`].
    #[ensures(depth@ >= MAX_CSG_DEPTH@ ==> !result)]
    #[must_use]
    pub fn validate_refs(&self, num_surfaces: usize, depth: u32) -> bool {
        if depth >= MAX_CSG_DEPTH {
            return false;
        }
        match self {
            Self::Region { surface, .. } => *surface < num_surfaces,
            Self::Op { left, right, .. } => {
                let next = depth.saturating_add(1);
                left.validate_refs(num_surfaces, next)
                    && right.validate_refs(num_surfaces, next)
            }
            Self::Not { cell } => {
                cell.validate_refs(num_surfaces, depth.saturating_add(1))
            }
        }
    }

    /// Evaluates whether `p` is inside this cell within `geo`.
    ///
    /// Any dangling surface index or branch deeper than
    /// [`MAX_CSG_DEPTH`] makes the entire evaluation "outside" (never
    /// panics); invalid results propagate through `Not` and union nodes.
    #[cfg(not(creusot))]
    #[inline]
    #[must_use]
    pub fn contains(&self, geo: &Geometry, p: &Point) -> bool {
        self.contains_at_depth(geo, p, 0).unwrap_or(false)
    }

    /// `None` is an invalid evaluation and propagates to the root.
    #[cfg(all(not(creusot), kani))]
    pub(crate) fn contains_at_depth(
        &self,
        geo: &Geometry,
        p: &Point,
        depth: u32,
    ) -> Option<bool> {
        if depth >= MAX_CSG_DEPTH {
            return None;
        }
        match self {
            Self::Region { surface, sense } => {
                let surface = geo.surfaces.get(*surface)?;
                let level = surface.level(p);
                Some(match sense {
                    Sense::Positive => level > 0.0,
                    Sense::Negative => level < 0.0,
                })
            }
            Self::Op { op, left, right } => {
                let next_depth = depth.saturating_add(1);
                let l = left.contains_at_depth(geo, p, next_depth)?;
                let r = right.contains_at_depth(geo, p, next_depth)?;
                Some(match op {
                    CellOp::Union => l || r,
                    CellOp::Intersection => l && r,
                })
            }
            Self::Not { cell } => {
                let inside = cell.contains_at_depth(geo, p, depth.saturating_add(1))?;
                Some(!inside)
            }
        }
    }

    /// `None` is an invalid evaluation and propagates to the root.
    ///
    /// Uses an explicit fixed-capacity post-order stack (`O(depth)` space,
    /// zero heap allocation, zero recursion) with identical fail-closed
    /// semantics to the recursive CSG specification: any dangling surface
    /// index or branch reaching [`MAX_CSG_DEPTH`] returns `None`.
    #[cfg(all(not(creusot), not(kani)))]
    #[allow(
        clippy::indexing_slicing,
        reason = "work_len <= 2 * MAX_CSG_DEPTH + 1 and val_len <= MAX_CSG_DEPTH + 1"
    )]
    pub(crate) fn contains_at_depth(
        &self,
        geo: &Geometry,
        p: &Point,
        start_depth: u32,
    ) -> Option<bool> {
        #[derive(Clone, Copy)]
        enum Frame<'a> {
            Visit(&'a Cell, u32),
            ApplyNot,
            ApplyOp(CellOp),
        }

        const MAX_WORK: usize = 132;
        const MAX_VALS: usize = 68;
        let mut work: [Option<Frame<'_>>; MAX_WORK] = [None; MAX_WORK];
        let mut vals = [false; MAX_VALS];
        let mut work_len = 1_usize;
        let mut val_len = 0_usize;
        work[0] = Some(Frame::Visit(self, start_depth));

        while work_len > 0 {
            work_len -= 1;
            let frame = work[work_len]?;
            match frame {
                Frame::Visit(node, depth) => {
                    if depth >= MAX_CSG_DEPTH {
                        return None;
                    }
                    match node {
                        Self::Region { surface, sense } => {
                            let surface = geo.surfaces.get(*surface)?;
                            let level = surface.level(p);
                            let inside = match sense {
                                Sense::Positive => level > 0.0,
                                Sense::Negative => level < 0.0,
                            };
                            if val_len >= MAX_VALS {
                                return None;
                            }
                            vals[val_len] = inside;
                            val_len += 1;
                        }
                        Self::Op { op, left, right } => {
                            if work_len + 3 > MAX_WORK {
                                return None;
                            }
                            let next_depth = depth.saturating_add(1);
                            work[work_len] = Some(Frame::ApplyOp(*op));
                            work[work_len + 1] = Some(Frame::Visit(right, next_depth));
                            work[work_len + 2] = Some(Frame::Visit(left, next_depth));
                            work_len += 3;
                        }
                        Self::Not { cell } => {
                            if work_len + 2 > MAX_WORK {
                                return None;
                            }
                            work[work_len] = Some(Frame::ApplyNot);
                            work[work_len + 1] =
                                Some(Frame::Visit(cell, depth.saturating_add(1)));
                            work_len += 2;
                        }
                    }
                }
                Frame::ApplyNot => {
                    if val_len == 0 {
                        return None;
                    }
                    vals[val_len - 1] = !vals[val_len - 1];
                }
                Frame::ApplyOp(op) => {
                    if val_len < 2 {
                        return None;
                    }
                    let r = vals[val_len - 1];
                    let l = vals[val_len - 2];
                    vals[val_len - 2] = match op {
                        CellOp::Union => l || r,
                        CellOp::Intersection => l && r,
                    };
                    val_len -= 1;
                }
            }
        }
        if val_len == 1 { Some(vals[0]) } else { None }
    }
}

impl Geometry {
    /// Validates that the root CSG tree stays within [`MAX_CSG_DEPTH`] and
    /// references only valid surfaces in `self.surfaces`.
    #[inline]
    #[must_use]
    pub fn validate_structure(&self) -> bool {
        self.root.validate_refs(self.surfaces.len(), 0)
    }

    /// Location query. MVP: the geometry is a single bounded region
    /// (the root cell), so the only cell id is 0; multi-cell arenas
    /// land with lattice work (MC-1 continuation).
    #[cfg(not(creusot))]
    #[inline]
    #[must_use]
    pub fn locate(&self, p: &Point) -> Option<CellId> {
        if let Cell::Region { surface, sense } = &self.root {
            let s = self.surfaces.get(*surface)?;
            let level = s.level(p);
            let inside = match sense {
                Sense::Positive => level > 0.0,
                Sense::Negative => level < 0.0,
            };
            return if inside { Some(0) } else { None };
        }
        if self.root.contains(self, p) {
            Some(0)
        } else {
            None
        }
    }

    /// Builds the MVP demo slab `[0, thickness]` along x (two planes,
    /// one intersection cell). Production geometries come from deck
    /// loaders at MC-4; this helper exists for analytic tests and the
    /// CLI demo.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `thickness` is not positive
    /// and finite.
    #[cfg(not(creusot))]
    pub fn slab_x(thickness: f64) -> Result<Self, McError> {
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(McError::Geometry("slab thickness must be positive".into()));
        }
        let normal = Direction::new(1.0, 0.0, 0.0)?;
        Ok(Self {
            surfaces: vec![
                SurfaceKind::Plane(Plane::new(&normal, 0.0)?),
                SurfaceKind::Plane(Plane::new(&normal, -thickness)?),
            ],
            root: Cell::Op {
                op: CellOp::Intersection,
                left: Box::new(Cell::Region {
                    surface: 0,
                    sense: Sense::Positive,
                }),
                right: Box::new(Cell::Region {
                    surface: 1,
                    sense: Sense::Negative,
                }),
            },
        })
    }

    /// Builds a sphere of `radius` centered at the origin (one surface,
    /// one region cell; inside is the negative side of the level set).
    /// Exists for analytic path-length tests and the infinite-medium
    /// eigenvalue benchmark.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `radius` is not positive and
    /// finite.
    #[cfg(not(creusot))]
    #[allow(
        clippy::vec_init_then_push,
        reason = "vec! macro expands via MaybeUninit which Creusot cannot verify"
    )]
    pub fn sphere(radius: f64) -> Result<Self, McError> {
        let sphere = Sphere::new(Point::new(0.0, 0.0, 0.0), radius)?;
        let mut surfaces = Vec::with_capacity(1);
        surfaces.push(SurfaceKind::Sphere(sphere));
        Ok(Self {
            surfaces,
            root: Cell::Region {
                surface: 0,
                sense: Sense::Negative,
            },
        })
    }

    /// Builds the central pin cell of a pointy-top hexagonal lattice
    /// with center-to-center `pitch`: the regular hexagon around the
    /// origin with apothem `pitch / 2`, as an intersection of the six
    /// edge half-planes. The face planes match those used by
    /// `atome_mc_adapter::lattice::LatticeQuery::distance_to_cell_boundary`
    /// for the ring-0 pin.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `pitch` is not positive and
    /// finite.
    #[cfg(not(creusot))]
    pub fn hex_cell(pitch: f64) -> Result<Self, McError> {
        if !pitch.is_finite() || pitch <= 0.0 {
            return Err(McError::Geometry("hex cell pitch must be positive".into()));
        }
        let mut surfaces = Vec::with_capacity(6);
        for normal in hex_edge_normals() {
            // Edge plane: n·x = pitch/2, i.e. n·x + d = 0 with
            // d = -pitch/2; inside is the negative side.
            surfaces.push(SurfaceKind::Plane(Plane::new(&normal, -0.5 * pitch)?));
        }
        // Intersection tree over the six region leaves (depth 6, well
        // inside MAX_CSG_DEPTH).
        let mut root = Cell::Region {
            surface: 0,
            sense: Sense::Negative,
        };
        for surface in 1..6 {
            root = Cell::Op {
                op: CellOp::Intersection,
                left: Box::new(root),
                right: Box::new(Cell::Region {
                    surface,
                    sense: Sense::Negative,
                }),
            };
        }
        Ok(Self { surfaces, root })
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed fixtures and lattice-validated coordinates"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn dir(u: f64, v: f64, w: f64) -> Result<Direction, McError> {
        Direction::new(u, v, w)
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn no_hit() -> McError {
        McError::Geometry("expected a hit".into())
    }

    #[test]
    fn direction_normalization_and_errors() -> Result<(), McError> {
        let d = dir(3.0, 0.0, 4.0)?;
        assert!(approx(d.u, 0.6));
        assert!(approx(d.w, 0.8));
        assert!(Direction::new(0.0, 0.0, 0.0).is_err());
        Ok(())
    }

    #[test]
    fn plane_intersection_analytic() -> Result<(), McError> {
        let plane = SurfaceKind::Plane(Plane::new(&dir(1.0, 0.0, 0.0)?, -2.0)?);
        let origin = Point::new(0.0, 0.0, 0.0);
        let t = plane
            .intersect(&origin, &dir(1.0, 0.0, 0.0)?)
            .ok_or_else(no_hit)?;
        assert!(approx(t, 2.0));
        // Ray pointing away: intersection behind the origin.
        assert!(plane.intersect(&origin, &dir(-1.0, 0.0, 0.0)?).is_none());
        // Parallel ray: no intersection.
        assert!(plane.intersect(&origin, &dir(0.0, 1.0, 0.0)?).is_none());
        Ok(())
    }

    #[test]
    fn sphere_intersection_analytic() -> Result<(), McError> {
        let sphere = SurfaceKind::Sphere(Sphere::new(Point::new(0.0, 0.0, 0.0), 1.0)?);
        let outside = sphere
            .intersect(&Point::new(-3.0, 0.0, 0.0), &dir(1.0, 0.0, 0.0)?)
            .ok_or_else(no_hit)?;
        assert!(approx(outside, 2.0));
        let inside = sphere
            .intersect(&Point::new(0.0, 0.0, 0.0), &dir(1.0, 0.0, 0.0)?)
            .ok_or_else(no_hit)?;
        assert!(approx(inside, 1.0));
        assert!(
            sphere
                .intersect(&Point::new(-3.0, 5.0, 0.0), &dir(1.0, 0.0, 0.0)?)
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn cylinder_intersection_analytic() -> Result<(), McError> {
        let axis = dir(0.0, 0.0, 1.0)?;
        let infinite = SurfaceKind::Cylinder(Cylinder::new(&axis, 2.0, None)?);
        let side = infinite
            .intersect(&Point::new(-5.0, 0.0, 0.0), &dir(1.0, 0.0, 0.0)?)
            .ok_or_else(no_hit)?;
        assert!(approx(side, 3.0));
        let finite = SurfaceKind::Cylinder(Cylinder::new(&axis, 2.0, Some(1.0))?);
        let cap = finite
            .intersect(&Point::new(0.0, 0.0, -5.0), &dir(0.0, 0.0, 1.0)?)
            .ok_or_else(no_hit)?;
        assert!(approx(cap, 4.0));
        // Ray along the axis from above: moving away, no positive root.
        assert!(
            finite
                .intersect(&Point::new(0.0, 0.0, 5.0), &dir(0.0, 0.0, 1.0)?)
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn finite_cylinder_rejects_ghost_side_hits() -> Result<(), McError> {
        let axis = dir(0.0, 0.0, 1.0)?;
        let finite = SurfaceKind::Cylinder(Cylinder::new(&axis, 2.0, Some(1.0))?);
        for z in [2.0, -2.0] {
            assert!(
                finite
                    .intersect(&Point::new(-5.0, 0.0, z), &dir(1.0, 0.0, 0.0)?)
                    .is_none()
            );
        }

        // The infinite cylinder has a near side hit at 2*sqrt(2), but
        // that point is at z=2, above the cap. The real nearest hit is
        // the top cap at 3*sqrt(2).
        let capped = SurfaceKind::Cylinder(Cylinder::new(&axis, 1.0, Some(1.0))?);
        let hit = capped
            .intersect(&Point::new(-3.0, 0.0, 4.0), &dir(1.0, 0.0, -1.0)?)
            .ok_or_else(no_hit)?;
        assert!(approx(hit, 3.0 * 2.0_f64.sqrt()));
        Ok(())
    }

    #[test]
    fn surface_constructors_reject_invalid_parameters() -> Result<(), McError> {
        let axis = dir(0.0, 0.0, 1.0)?;
        let zero = Direction {
            u: 0.0,
            v: 0.0,
            w: 0.0,
        };
        let origin = Point::new(0.0, 0.0, 0.0);
        assert!(Plane::new(&zero, 0.0).is_err());
        assert!(Plane::new(&axis, f64::NAN).is_err());
        assert!(Sphere::new(origin.clone(), 0.0).is_err());
        assert!(Sphere::new(origin, f64::NAN).is_err());
        assert!(Sphere::new(Point::new(f64::NAN, 0.0, 0.0), 1.0).is_err());
        assert!(Cylinder::new(&zero, 1.0, None).is_err());
        assert!(Cylinder::new(&axis, -1.0, None).is_err());
        assert!(Cylinder::new(&axis, 1.0, Some(0.0)).is_err());
        assert!(Cylinder::new(&axis, 1.0, Some(f64::NAN)).is_err());
        Ok(())
    }

    #[test]
    fn slab_contains_and_locate() -> Result<(), McError> {
        let geo = Geometry::slab_x(10.0)?;
        assert!(geo.root.contains(&geo, &Point::new(5.0, 0.0, 0.0)));
        assert!(!geo.root.contains(&geo, &Point::new(-1.0, 0.0, 0.0)));
        assert!(!geo.root.contains(&geo, &Point::new(11.0, 0.0, 0.0)));
        assert_eq!(geo.locate(&Point::new(5.0, 0.0, 0.0)), Some(0));
        assert_eq!(geo.locate(&Point::new(11.0, 0.0, 0.0)), None);
        assert!(geo.validate_structure());
        assert!(geo.root.eval_signs(&[1, -1]));
        assert!(!geo.root.eval_signs(&[-1, -1]));
        assert!(!geo.root.eval_signs(&[1]));
        assert_eq!(HexLattice::validate_rings(MAX_HEX_RINGS)?, MAX_HEX_RINGS);
        assert!(HexLattice::validate_rings(MAX_HEX_RINGS + 1).is_err());
        assert!(Geometry::slab_x(0.0).is_err());
        Ok(())
    }

    #[test]
    fn cell_not_and_union() -> Result<(), McError> {
        let geo = Geometry::slab_x(10.0)?;
        let outside_slab = Cell::Not {
            cell: Box::new(geo.root.clone()),
        };
        assert!(outside_slab.contains(&geo, &Point::new(-1.0, 0.0, 0.0)));
        assert!(!outside_slab.contains(&geo, &Point::new(5.0, 0.0, 0.0)));
        let everything = Cell::Op {
            op: CellOp::Union,
            left: Box::new(geo.root.clone()),
            right: Box::new(outside_slab),
        };
        assert!(everything.contains(&geo, &Point::new(5.0, 0.0, 0.0)));
        assert!(everything.contains(&geo, &Point::new(-1.0, 0.0, 0.0)));
        Ok(())
    }

    #[test]
    fn csg_depth_and_dangling_surface_propagate_outside() -> Result<(), McError> {
        let geo = Geometry::slab_x(10.0)?;
        let point = Point::new(5.0, 0.0, 0.0);
        let leaf = || Cell::Region {
            surface: 0,
            sense: Sense::Positive,
        };
        let shallow = Cell::Op {
            op: CellOp::Intersection,
            left: Box::new(leaf()),
            right: Box::new(leaf()),
        };
        assert!(shallow.contains(&geo, &point));

        let mut deep = leaf();
        let mut deep_not = leaf();
        for _ in 0..MAX_CSG_DEPTH {
            deep = Cell::Op {
                op: CellOp::Intersection,
                left: Box::new(deep),
                right: Box::new(leaf()),
            };
            deep_not = Cell::Not {
                cell: Box::new(deep_not),
            };
        }
        assert!(!deep.contains(&geo, &point));
        assert!(!deep_not.contains(&geo, &point));

        let dangling = Cell::Not {
            cell: Box::new(Cell::Region {
                surface: 99,
                sense: Sense::Positive,
            }),
        };
        assert!(!dangling.contains(&geo, &point));
        Ok(())
    }

    #[test]
    fn hex_lattice_constructor_validates() -> Result<(), McError> {
        assert!(HexLattice::new(0.0, 0).is_err());
        assert!(HexLattice::new(-1.0, 0).is_err());
        assert!(HexLattice::new(f64::NAN, 0).is_err());
        assert!(HexLattice::new(f64::INFINITY, 0).is_err());
        assert!(HexLattice::new(1.0, MAX_HEX_RINGS + 1).is_err());
        let lattice = HexLattice::new(1.0, 0)?;
        assert_eq!(lattice.pin_count(), 1);
        let lattice = HexLattice::new(1.0, 2)?;
        assert!(approx(lattice.pitch(), 1.0));
        assert_eq!(lattice.rings(), 2);
        assert_eq!(lattice.pin_count(), 19);
        Ok(())
    }

    #[test]
    fn hex_lattice_ring_sector_axial_bijection() {
        // Verify ring_sector_to_axial and axial_to_ring_sector are inverses
        // over the valid domain.
        for ring in 1..=10_u32 {
            let k = i32::try_from(ring).unwrap_or(0);
            for sector in 0..6 * ring {
                let (q, r) = ring_sector_to_axial(ring, sector);
                // Verify the axial coordinate is on the correct ring.
                let s = -q - r;
                let computed_ring = q.abs().max(r.abs()).max(s.abs());
                assert_eq!(computed_ring, k, "ring mismatch for sector {sector}");
                let (back_ring, back_sector) = axial_to_ring_sector(q, r);
                assert_eq!(back_ring, ring);
                assert_eq!(back_sector, sector, "sector mismatch for ring {ring}");
            }
        }
        // Ring 0 special case.
        assert_eq!(ring_sector_to_axial(0, 0), (0, 0));
        assert_eq!(axial_to_ring_sector(0, 0), (0, 0));
    }

    #[test]
    fn sphere_geometry_path_lengths_analytic() -> Result<(), McError> {
        use crate::tracking::{Ray, Tracker};
        let geo = Geometry::sphere(2.0)?;
        let tracker = crate::tracking::CsTracker;
        // From the center: distance to the boundary is the radius.
        let ray = Ray {
            origin: Point::new(0.0, 0.0, 0.0),
            dir: dir(1.0, 0.0, 0.0)?,
        };
        let hit = tracker
            .distance_to_boundary(&geo, &ray)
            .ok_or_else(no_hit)?;
        assert!(approx(hit.distance, 2.0));
        // Off-center along +x: R - d; along -x: R + d.
        let off_center = Ray {
            origin: Point::new(1.0, 0.0, 0.0),
            dir: dir(1.0, 0.0, 0.0)?,
        };
        let forward = tracker
            .distance_to_boundary(&geo, &off_center)
            .ok_or_else(no_hit)?;
        assert!(approx(forward.distance, 1.0));
        let backward = Ray {
            origin: Point::new(1.0, 0.0, 0.0),
            dir: dir(-1.0, 0.0, 0.0)?,
        };
        let back = tracker
            .distance_to_boundary(&geo, &backward)
            .ok_or_else(no_hit)?;
        assert!(approx(back.distance, 3.0));
        // Half-chord at impact parameter d=1: sqrt(R^2 - d^2) = sqrt(3).
        let transverse = Ray {
            origin: Point::new(1.0, 0.0, 0.0),
            dir: dir(0.0, 1.0, 0.0)?,
        };
        let half_chord = tracker
            .distance_to_boundary(&geo, &transverse)
            .ok_or_else(no_hit)?;
        assert!(approx(half_chord.distance, 3.0_f64.sqrt()));
        // locate: inside -> Some(0), outside -> None; advance leaks.
        assert_eq!(geo.locate(&Point::new(0.0, 0.0, 0.0)), Some(0));
        assert_eq!(geo.locate(&Point::new(3.0, 0.0, 0.0)), None);
        let mut state = crate::tracking::ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        let outcome = tracker.advance(&geo, &mut state)?;
        assert!(outcome.is_none());
        assert_eq!(state.life, crate::tracking::ParticleLife::Leaked);
        // Constructor validation.
        assert!(Geometry::sphere(0.0).is_err());
        assert!(Geometry::sphere(f64::NAN).is_err());
        Ok(())
    }

    #[test]
    fn hex_cell_geometry_path_lengths_analytic() -> Result<(), McError> {
        use crate::tracking::{Ray, Tracker};
        let pitch = 2.0;
        let geo = Geometry::hex_cell(pitch)?;
        let tracker = crate::tracking::CsTracker;
        let apothem = pitch / 2.0;
        let circumradius = pitch / 3.0_f64.sqrt();
        // Center -> edge along +x: the apothem.
        let ray = Ray {
            origin: Point::new(0.0, 0.0, 0.0),
            dir: dir(1.0, 0.0, 0.0)?,
        };
        let hit = tracker
            .distance_to_boundary(&geo, &ray)
            .ok_or_else(no_hit)?;
        assert!(approx(hit.distance, apothem));
        // Center -> corner along 30 degrees: the circumradius.
        let h = 3.0_f64.sqrt() / 2.0;
        let corner_ray = Ray {
            origin: Point::new(0.0, 0.0, 0.0),
            dir: dir(h, 0.5, 0.0)?,
        };
        let corner = tracker
            .distance_to_boundary(&geo, &corner_ray)
            .ok_or_else(no_hit)?;
        assert!(approx(corner.distance, circumradius));
        // Off-center: apothem - d forward, apothem + d backward.
        let forward = Ray {
            origin: Point::new(0.5, 0.0, 0.0),
            dir: dir(1.0, 0.0, 0.0)?,
        };
        let hit_forward = tracker
            .distance_to_boundary(&geo, &forward)
            .ok_or_else(no_hit)?;
        assert!(approx(hit_forward.distance, apothem - 0.5));
        let backward = Ray {
            origin: Point::new(0.5, 0.0, 0.0),
            dir: dir(-1.0, 0.0, 0.0)?,
        };
        let hit_backward = tracker
            .distance_to_boundary(&geo, &backward)
            .ok_or_else(no_hit)?;
        assert!(approx(hit_backward.distance, apothem + 0.5));
        // locate inside/outside; advance from center leaks at apothem.
        assert_eq!(geo.locate(&Point::new(0.0, 0.0, 0.0)), Some(0));
        assert_eq!(geo.locate(&Point::new(2.0, 0.0, 0.0)), None);
        let mut state = crate::tracking::ParticleState::new(
            Point::new(0.0, 0.0, 0.0),
            dir(1.0, 0.0, 0.0)?,
            1.0e6,
            1.0,
            0,
        )?;
        let outcome = tracker.advance(&geo, &mut state)?;
        assert!(outcome.is_none());
        assert!(approx(state.position.x, apothem + 1e-9 * apothem));
        // Constructor validation.
        assert!(Geometry::hex_cell(0.0).is_err());
        assert!(Geometry::hex_cell(-1.0).is_err());
        assert!(Geometry::hex_cell(f64::NAN).is_err());
        Ok(())
    }

    #[test]
    fn hex_lattice_cell_id_encoding() -> Result<(), McError> {
        let lattice = HexLattice::new(2.0, 2)?;
        assert_eq!(lattice.cell_id(0, 0), Some(0));
        assert_eq!(lattice.cell_id(0, 1), None);
        assert_eq!(lattice.cell_id(1, 0), Some(1));
        assert_eq!(lattice.cell_id(1, 5), Some(6));
        assert_eq!(lattice.cell_id(1, 6), None);
        assert_eq!(lattice.cell_id(2, 0), Some(7));
        assert_eq!(lattice.cell_id(2, 11), Some(18));
        assert_eq!(lattice.cell_id(2, 12), None);
        assert_eq!(lattice.cell_id(3, 0), None);
        // Ids are dense and unique over every pin of the lattice.
        let mut seen = std::collections::BTreeSet::new();
        for ring in 0..=lattice.rings() {
            let max_sector = if ring == 0 { 1 } else { 6 * ring };
            for sector in 0..max_sector {
                let id = lattice.cell_id(ring, sector).ok_or_else(no_hit)?;
                assert!(seen.insert(id), "duplicate cell id {id}");
            }
        }
        assert_eq!(
            seen.len(),
            usize::try_from(lattice.pin_count()).unwrap_or(0)
        );
        Ok(())
    }
}
