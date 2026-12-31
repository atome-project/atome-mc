// SPDX-License-Identifier: MIT

//! # Bank — Structure-of-arrays particle bank
//!
//! Fixed-capacity Structure-of-Arrays (`SoA`) particle storage for the
//! event-based CUDA backend, engineered for coalesced 128-byte L2 cache
//! transactions and hot-loop zero-reallocation reuse.
//!
//! ## Memory budget (`<= 128 B/particle`)
//!
//! Each particle occupies 13 aligned scalar lanes:
//!
//! - `8 × f64` (`x, y, z, u, v, w, energy, weight`) = `64 B`
//! - `2 × u32` (`material, cell`) = `8 B`
//! - `3 × u64` (`rng_base, rng_stride, rng_ctr`) = `24 B`
//!
//! Total persistent bank footprint is [`BYTES_PER_NEUTRON`] = `96 B/particle`
//! (leaving `32 B/particle` for per-round event scratch within the
//! [`MAX_BYTES_PER_NEUTRON`] = `128 B/particle` device budget).
//!
//! ## Invariants
//!
//! - Every private lane vector has length equal to `len` and allocated
//!   capacity at least `capacity`.
//! - [`BankOps::push`] validates finite coordinates, finite unit direction,
//!   finite positive energy and weight, positive `rng_stride`,
//!   `rng_ctr < rng_stride`, and non-wrapping `rng_base + rng_stride`
//!   before mutating any lane. Failures leave every lane untouched.
//! - [`BankOps::compact`] and [`ParticleBank::compact_into`] perform
//!   deterministic, fail-closed, zero-allocation prefix-sum gathering
//!   matching [`atome_mc_kernel::compact::Compactor`].

use std::cell::RefCell;

use atome_mc_kernel::compact::CompactionPlan;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::{Direction, Point};

// - constants section                                                                - //

/// Exact per-particle persistent `SoA` lane footprint (bytes).
///
/// Sum of `8 × f64` (`64 B`) + `2 × u32` (`8 B`) + `3 × u64` (`24 B`)
/// = `96 B/particle`.
pub const BYTES_PER_NEUTRON: usize = 8 * core::mem::size_of::<f64>()
    + 2 * core::mem::size_of::<u32>()
    + 3 * core::mem::size_of::<u64>();

/// Upper bound on persistent device `SoA` bytes per particle.
pub const MAX_BYTES_PER_NEUTRON: usize = 128;

/// Device lane base alignment for coalesced CUDA global loads (bytes).
pub const CUDA_LANE_ALIGNMENT: usize = 256;

/// Maximum fixed bank capacity supported by the host/device layout
/// (`10^8` histories, matching the `<= 128 B/particle` capacity envelope).
pub const MAX_BANK_CAPACITY: u32 = 100_000_000;

/// Tolerance on `u^2 + v^2 + w^2 - 1` when validating unit directions.
const DIRECTION_UNIT_TOL: f64 = 1e-9;

/// Golden-ratio increment matching `atome_mc_kernel::rng::SplitMix64`.
const SPLITMIX_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// First finalizer multiplier matching `atome_mc_kernel::rng::SplitMix64`.
const SPLITMIX_MIX1: u64 = 0xBF58_476D_1CE4_E5B9;

/// Second finalizer multiplier matching `atome_mc_kernel::rng::SplitMix64`.
const SPLITMIX_MIX2: u64 = 0x94D0_49BB_1331_11EB;

/// IEEE-754 exponent bits for `[1.0, 2.0)` matching `SplitMix64::next_f64`.
const F64_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

const _: () = {
    assert!(BYTES_PER_NEUTRON <= MAX_BYTES_PER_NEUTRON);
};

// - structures section                                                               - //

/// One particle as a value at the [`ParticleBank`] API boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct Particle {
    /// Position in Cartesian coordinates (cm).
    pub position: Point,
    /// Unit flight direction (`u^2 + v^2 + w^2 = 1`).
    pub direction: Direction,
    /// Kinetic energy (eV), strictly positive and finite.
    pub energy: f64,
    /// Statistical weight, strictly positive and finite.
    pub weight: f64,
    /// Material index.
    pub material: u32,
    /// Cell index.
    pub cell: u32,
    /// First campaign counter index owned by this history.
    pub rng_base: u64,
    /// Bounded number of random words reserved for this history.
    pub rng_stride: u64,
    /// Next word index within the owned range (`rng_ctr < rng_stride`).
    pub rng_ctr: u64,
}

/// Structure-of-arrays particle bank with strict fixed capacity.
///
/// Every private lane vector maintains `lane.len() == self.len` and
/// `lane.capacity() >= self.capacity`.
///
/// ```
/// use atome_mc_cuda::bank::{BankOps, Particle, ParticleBank};
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::geometry::{Direction, Point};
///
/// # fn main() -> Result<(), McError> {
/// let mut bank = ParticleBank::with_capacity(4)?;
/// let p = Particle {
///     position: Point::new(1.0, 2.0, 3.0),
///     direction: Direction::new(1.0, 0.0, 0.0)?,
///     energy: 1.0e6,
///     weight: 1.0,
///     material: 0,
///     cell: 0,
///     rng_base: 0,
///     rng_stride: 64,
///     rng_ctr: 0,
/// };
/// let lane = bank.push(&p)?;
/// assert_eq!(lane, 0);
/// assert_eq!(bank.get(0), Some(p));
/// assert_eq!(bank.compact(&[false])?, 0);
/// assert!(bank.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleBank {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
    energy: Vec<f64>,
    weight: Vec<f64>,
    material: Vec<u32>,
    cell: Vec<u32>,
    rng_base: Vec<u64>,
    rng_stride: Vec<u64>,
    rng_ctr: Vec<u64>,
    len: u32,
    capacity: u32,
}

// - traits section                                                                   - //

/// Particle bank operations on a fixed-capacity `SoA` bank.
pub trait BankOps {
    /// Allocates an empty bank with checked fixed capacity.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] when `capacity` exceeds
    /// [`MAX_BANK_CAPACITY`], overflows byte calculations, or cannot be
    /// reserved on the host.
    fn with_capacity(capacity: u32) -> Result<Self, McError>
    where
        Self: Sized;

    /// Number of active particles.
    fn len(&self) -> u32;

    /// Returns `true` when no particles are active.
    fn is_empty(&self) -> bool;

    /// Fixed particle capacity.
    fn capacity(&self) -> u32;

    /// Reconstructs the particle at `index`, if active.
    fn get(&self, index: u32) -> Option<Particle>;

    /// Appends a particle and returns its lane index.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] on capacity overflow or invalid
    /// particle values, without partially modifying any lane.
    fn push(&mut self, p: &Particle) -> Result<u32, McError>;

    /// Deterministically removes dead lanes using kernel compaction.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] when `keep` length mismatches
    /// the bank length or the plan is inconsistent.
    fn compact(&mut self, keep: &[bool]) -> Result<u32, McError>;
}

// - helper functions section                                                         - //

/// Computes the byte size of one `SoA` lane rounded up to
/// [`CUDA_LANE_ALIGNMENT`].
#[must_use]
fn aligned_lane_bytes(capacity: u32, elem_size: usize) -> Option<usize> {
    let cap = usize::try_from(capacity).ok()?;
    let raw = cap.checked_mul(elem_size)?;
    let padded = raw.checked_add(CUDA_LANE_ALIGNMENT - 1)?;
    Some(padded & !(CUDA_LANE_ALIGNMENT - 1))
}

/// Computes the total 256-byte-aligned device footprint (bytes) of all
/// 13 `SoA` lanes for `capacity` particles.
#[must_use]
pub fn device_aligned_bytes(capacity: u32) -> Option<usize> {
    let f64_lane = aligned_lane_bytes(capacity, core::mem::size_of::<f64>())?;
    let u32_lane = aligned_lane_bytes(capacity, core::mem::size_of::<u32>())?;
    let u64_lane = aligned_lane_bytes(capacity, core::mem::size_of::<u64>())?;
    let f64_total = f64_lane.checked_mul(8)?;
    let u32_total = u32_lane.checked_mul(2)?;
    let u64_total = u64_lane.checked_mul(3)?;
    f64_total.checked_add(u32_total)?.checked_add(u64_total)
}

/// Validates every invariant of a boundary [`Particle`].
#[inline]
fn validate_particle(p: &Particle) -> Result<(), McError> {
    if !p.position.x.is_finite() || !p.position.y.is_finite() || !p.position.z.is_finite()
    {
        return Err(McError::Compaction(
            "particle position must be finite".into(),
        ));
    }
    validate_direction(&p.direction)?;
    if !p.energy.is_finite() || p.energy <= 0.0 {
        return Err(McError::Compaction(
            "particle energy must be finite and positive".into(),
        ));
    }
    if !p.weight.is_finite() || p.weight <= 0.0 {
        return Err(McError::Compaction(
            "particle weight must be finite and positive".into(),
        ));
    }
    if p.rng_stride == 0 {
        return Err(McError::Compaction(
            "particle rng_stride must be positive".into(),
        ));
    }
    if p.rng_ctr >= p.rng_stride {
        return Err(McError::Compaction(
            "particle rng_ctr must be strictly less than rng_stride".into(),
        ));
    }
    if p.rng_base.checked_add(p.rng_stride).is_none() {
        return Err(McError::Compaction(
            "particle rng_base + rng_stride overflows u64".into(),
        ));
    }
    Ok(())
}

/// Validates that a direction has finite components and unit norm.
#[inline]
fn validate_direction(d: &Direction) -> Result<(), McError> {
    if !d.u.is_finite() || !d.v.is_finite() || !d.w.is_finite() {
        return Err(McError::Compaction(
            "particle direction must be finite".into(),
        ));
    }
    let norm_sq = d.u * d.u + d.v * d.v + d.w * d.w;
    if !norm_sq.is_finite() || (norm_sq - 1.0).abs() > DIRECTION_UNIT_TOL {
        return Err(McError::Compaction(
            "particle direction must be unit length".into(),
        ));
    }
    Ok(())
}

/// Reserves exact capacity on a `Vec` without aborting on allocation failure.
fn try_alloc_vec<T>(cap: usize) -> Result<Vec<T>, McError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(cap).map_err(|err| {
        #[cfg(kani)]
        {
            let _ = err;
            McError::Compaction("bank allocation failed".into())
        }
        #[cfg(not(kani))]
        {
            McError::Compaction(format!("bank allocation failed: {err}"))
        }
    })?;
    Ok(vec)
}

/// Chunk size for stack-buffered zero-allocation `SoA` compaction.
const GATHER_CHUNK: usize = 512;

thread_local! {
    /// Thread-local reusable index/count scratch for zero-allocation compaction.
    static COMPACT_SCRATCH: RefCell<(Vec<u16>, Vec<u16>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Fills `kept_rel` branchlessly with kept indices in `0..keep_chunk.len()`,
/// returning the kept count `k`.
#[inline]
fn fill_kept_rel_from_keep(keep_chunk: &[bool], kept_rel: &mut [u16; GATHER_CHUNK]) -> usize {
    let mut k = 0_usize;
    for (rel, &flag) in keep_chunk.iter().enumerate() {
        if let Some(slot) = kept_rel.get_mut(k) {
            *slot = u16::try_from(rel).unwrap_or(0);
        }
        k += usize::from(flag);
    }
    k
}

/// Fills `kept_rel` branchlessly from prefix-sum `offsets` (`base..=end`).
#[inline]
fn fill_kept_rel_from_offsets(
    off_chunk: &[u32],
    kept_rel: &mut [u16; GATHER_CHUNK],
) -> usize {
    let mut k = 0_usize;
    for (rel, pair) in off_chunk.windows(2).enumerate() {
        let kept = matches!((pair.first(), pair.get(1)), (Some(&a), Some(&b)) if b > a);
        if let Some(slot) = kept_rel.get_mut(k) {
            *slot = u16::try_from(rel).unwrap_or(0);
        }
        k += usize::from(kept);
    }
    k
}

/// Gathers kept elements from one `SoA` lane block using precomputed relative
/// indices (`0..GATHER_CHUNK`) with `TrustedLen` `Vec::extend` (single capacity
/// check per chunk and zero per-element flag branches).
#[inline]
fn gather_lane_chunk<T: Copy>(src_chunk: &[T], kept_rel: &[u16], dst: &mut Vec<T>) {
    let Some(&fallback) = src_chunk.first() else {
        return;
    };
    if kept_rel.is_empty() {
        return;
    }
    if kept_rel.len() == src_chunk.len() {
        dst.extend_from_slice(src_chunk);
        return;
    }
    dst.extend(
        kept_rel
            .iter()
            .map(|&rel| src_chunk.get(usize::from(rel)).copied().unwrap_or(fallback)),
    );
}

/// Pre-allocated destination slice write using `kept_rel` over a chunk, avoiding
/// `FilterMap` capacity checks while keeping lane access sequential.
#[inline]
fn compact_lane_with_table<T: Copy>(
    src: &[T],
    chunks: &[u16],
    counts: &[u16],
    dst: &mut Vec<T>,
) {
    let mut base = 0_usize;
    let mut tbl_off = 0_usize;
    for &cnt_u16 in counts {
        let cnt = usize::from(cnt_u16);
        let end = (base + GATHER_CHUNK).min(src.len());
        if let (Some(src_chunk), Some(kept_rel)) =
            (src.get(base..end), chunks.get(tbl_off..tbl_off + cnt))
        {
            gather_lane_chunk(src_chunk, kept_rel, dst);
        }
        tbl_off += cnt;
        base = end;
    }
}

/// Compacts one `SoA` lane in place using `keep` without heap allocation,
/// preserving the vector's pre-allocated capacity.
#[inline]
fn compact_lane_in_place_by_keep<T>(lane: &mut Vec<T>, keep: &[bool]) {
    let mut flags = keep.iter().copied();
    lane.retain(|_| flags.next().unwrap_or(false));
}

/// Compacts one `SoA` lane in place using validated exclusive prefix-sum
/// `offsets` without heap allocation, preserving pre-allocated capacity.
#[inline]
fn compact_lane_in_place_by_offsets<T>(lane: &mut Vec<T>, offsets: &[u32]) {
    let mut pairs = offsets.windows(2);
    lane.retain(|_| {
        pairs.next().is_some_and(
            |w| matches!((w.first(), w.get(1)), (Some(&a), Some(&b)) if b > a),
        )
    });
}

/// Counts `true` flags in `keep` with checked `u32` conversion.
#[inline]
fn count_kept(keep: &[bool]) -> Result<u32, McError> {
    let mut kept = 0_usize;
    for &flag in keep {
        kept += usize::from(flag);
    }
    u32::try_from(kept)
        .map_err(|_| McError::Compaction("kept-element count overflows u32".into()))
}

/// Applies the `SplitMix64` finalizer matching `atome_mc_kernel::rng`.
const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MIX1);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MIX2);
    z ^ (z >> 31)
}

/// Validates a [`CompactionPlan`] against source length `len` before
/// zero-reallocation gathering into a destination bank.
fn validate_plan_for_len(plan: &CompactionPlan, len: usize) -> Result<(), McError> {
    let expected = len
        .checked_add(1)
        .ok_or_else(|| McError::Compaction("bank length overflow".into()))?;
    if plan.offsets.len() != expected {
        return Err(McError::Compaction(format!(
            "plan/bank length mismatch: {} != {expected}",
            plan.offsets.len()
        )));
    }
    if plan.offsets.first().copied() != Some(0) {
        return Err(McError::Compaction(
            "compaction offsets must start at zero".into(),
        ));
    }
    let mut prev = 0_u32;
    for &cur in plan.offsets.iter().skip(1) {
        let delta = cur
            .checked_sub(prev)
            .ok_or_else(|| McError::Compaction("compaction offsets decrease".into()))?;
        if delta > 1 {
            return Err(McError::Compaction(
                "compaction offsets step exceeds one".into(),
            ));
        }
        prev = cur;
    }
    if prev != plan.kept {
        return Err(McError::Compaction(format!(
            "plan kept count {} != final offset {prev}",
            plan.kept
        )));
    }
    Ok(())
}

// - bank implementation section                                                      - //

impl BankOps for ParticleBank {
    fn with_capacity(capacity: u32) -> Result<Self, McError> {
        if capacity > MAX_BANK_CAPACITY {
            #[cfg(kani)]
            return Err(McError::Compaction(
                "requested capacity exceeds MAX_BANK_CAPACITY".into(),
            ));
            #[cfg(not(kani))]
            return Err(McError::Compaction(format!(
                "requested capacity {capacity} exceeds MAX_BANK_CAPACITY \
                 ({MAX_BANK_CAPACITY})"
            )));
        }
        let cap_usize = usize::try_from(capacity)
            .map_err(|_| McError::Compaction("bank capacity overflows usize".into()))?;
        if device_aligned_bytes(capacity).is_none() {
            return Err(McError::Compaction(
                "bank device byte footprint overflows usize".into(),
            ));
        }
        Ok(Self {
            x: try_alloc_vec(cap_usize)?,
            y: try_alloc_vec(cap_usize)?,
            z: try_alloc_vec(cap_usize)?,
            u: try_alloc_vec(cap_usize)?,
            v: try_alloc_vec(cap_usize)?,
            w: try_alloc_vec(cap_usize)?,
            energy: try_alloc_vec(cap_usize)?,
            weight: try_alloc_vec(cap_usize)?,
            material: try_alloc_vec(cap_usize)?,
            cell: try_alloc_vec(cap_usize)?,
            rng_base: try_alloc_vec(cap_usize)?,
            rng_stride: try_alloc_vec(cap_usize)?,
            rng_ctr: try_alloc_vec(cap_usize)?,
            len: 0,
            capacity,
        })
    }

    fn len(&self) -> u32 {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn capacity(&self) -> u32 {
        self.capacity
    }

    fn get(&self, index: u32) -> Option<Particle> {
        if index >= self.len {
            return None;
        }
        let i = usize::try_from(index).ok()?;
        Some(Particle {
            position: Point::new(*self.x.get(i)?, *self.y.get(i)?, *self.z.get(i)?),
            direction: Direction {
                u: *self.u.get(i)?,
                v: *self.v.get(i)?,
                w: *self.w.get(i)?,
            },
            energy: *self.energy.get(i)?,
            weight: *self.weight.get(i)?,
            material: *self.material.get(i)?,
            cell: *self.cell.get(i)?,
            rng_base: *self.rng_base.get(i)?,
            rng_stride: *self.rng_stride.get(i)?,
            rng_ctr: *self.rng_ctr.get(i)?,
        })
    }

    #[inline]
    fn push(&mut self, p: &Particle) -> Result<u32, McError> {
        if self.len >= self.capacity {
            #[cfg(kani)]
            return Err(McError::Compaction(
                "particle bank capacity exhausted".into(),
            ));
            #[cfg(not(kani))]
            return Err(McError::Compaction(format!(
                "particle bank capacity {} exhausted",
                self.capacity
            )));
        }
        validate_particle(p)?;
        let lane = self.len;
        let next_len = lane
            .checked_add(1)
            .ok_or_else(|| McError::Compaction("bank length overflow".into()))?;

        // All validation passed; append atomically across all 13 pre-allocated lanes.
        self.x.push(p.position.x);
        self.y.push(p.position.y);
        self.z.push(p.position.z);
        self.u.push(p.direction.u);
        self.v.push(p.direction.v);
        self.w.push(p.direction.w);
        self.energy.push(p.energy);
        self.weight.push(p.weight);
        self.material.push(p.material);
        self.cell.push(p.cell);
        self.rng_base.push(p.rng_base);
        self.rng_stride.push(p.rng_stride);
        self.rng_ctr.push(p.rng_ctr);
        self.len = next_len;
        Ok(lane)
    }

    fn compact(&mut self, keep: &[bool]) -> Result<u32, McError> {
        let active = usize::try_from(self.len)
            .map_err(|_| McError::Compaction("bank len overflows usize".into()))?;
        if keep.len() != active {
            return Err(McError::Compaction(format!(
                "keep length {} != bank length {active}",
                keep.len()
            )));
        }
        let kept = count_kept(keep)?;
        // Zero-allocation in-place compaction preserving every lane's capacity.
        compact_lane_in_place_by_keep(&mut self.x, keep);
        compact_lane_in_place_by_keep(&mut self.y, keep);
        compact_lane_in_place_by_keep(&mut self.z, keep);
        compact_lane_in_place_by_keep(&mut self.u, keep);
        compact_lane_in_place_by_keep(&mut self.v, keep);
        compact_lane_in_place_by_keep(&mut self.w, keep);
        compact_lane_in_place_by_keep(&mut self.energy, keep);
        compact_lane_in_place_by_keep(&mut self.weight, keep);
        compact_lane_in_place_by_keep(&mut self.material, keep);
        compact_lane_in_place_by_keep(&mut self.cell, keep);
        compact_lane_in_place_by_keep(&mut self.rng_base, keep);
        compact_lane_in_place_by_keep(&mut self.rng_stride, keep);
        compact_lane_in_place_by_keep(&mut self.rng_ctr, keep);
        self.len = kept;
        Ok(kept)
    }
}

impl ParticleBank {
    /// Clears all active particles while retaining every lane's allocated
    /// capacity (zero reallocation for hot-loop batch reuse).
    pub fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.z.clear();
        self.u.clear();
        self.v.clear();
        self.w.clear();
        self.energy.clear();
        self.weight.clear();
        self.material.clear();
        self.cell.clear();
        self.rng_base.clear();
        self.rng_stride.clear();
        self.rng_ctr.clear();
        self.len = 0;
    }

    /// Deterministically compacts all 13 lanes in place using a caller-supplied
    /// [`CompactionPlan`] validated fail-closed before any lane is mutated.
    ///
    /// Performs zero temporary heap allocations and preserves every lane
    /// vector's pre-allocated capacity.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] if the plan is malformed or mismatched.
    pub fn compact_with_plan(&mut self, plan: &CompactionPlan) -> Result<u32, McError> {
        let active = usize::try_from(self.len)
            .map_err(|_| McError::Compaction("bank len overflows usize".into()))?;
        validate_plan_for_len(plan, active)?;

        let offsets = &plan.offsets;
        compact_lane_in_place_by_offsets(&mut self.x, offsets);
        compact_lane_in_place_by_offsets(&mut self.y, offsets);
        compact_lane_in_place_by_offsets(&mut self.z, offsets);
        compact_lane_in_place_by_offsets(&mut self.u, offsets);
        compact_lane_in_place_by_offsets(&mut self.v, offsets);
        compact_lane_in_place_by_offsets(&mut self.w, offsets);
        compact_lane_in_place_by_offsets(&mut self.energy, offsets);
        compact_lane_in_place_by_offsets(&mut self.weight, offsets);
        compact_lane_in_place_by_offsets(&mut self.material, offsets);
        compact_lane_in_place_by_offsets(&mut self.cell, offsets);
        compact_lane_in_place_by_offsets(&mut self.rng_base, offsets);
        compact_lane_in_place_by_offsets(&mut self.rng_stride, offsets);
        compact_lane_in_place_by_offsets(&mut self.rng_ctr, offsets);
        self.len = plan.kept;
        Ok(plan.kept)
    }

    /// Zero-allocation double-buffered compaction into `dst`.
    ///
    /// Validates `keep` length and `dst` capacity fail-closed before mutating
    /// `dst`, then gathers each `SoA` lane sequentially into `dst`'s
    /// pre-allocated buffers (zero temporary `CompactionPlan` allocation).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] if `keep` length mismatches `self.len`
    /// or `dst.capacity()` is smaller than the kept count.
    pub fn compact_into(&self, keep: &[bool], dst: &mut Self) -> Result<u32, McError> {
        let active = usize::try_from(self.len)
            .map_err(|_| McError::Compaction("bank len overflows usize".into()))?;
        if keep.len() != active {
            return Err(McError::Compaction(format!(
                "keep length {} != bank length {active}",
                keep.len()
            )));
        }
        let kept = count_kept(keep)?;
        self.compact_into_checked_keep(keep, kept, dst)
    }

    /// Zero-allocation double-buffered compaction using pre-counted `keep`
    /// flags (validates `keep.len() == self.len` and `kept <= dst.capacity`).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] if `keep.len()` disagrees with `self.len`
    /// or `kept` exceeds `dst` capacity.
    pub fn compact_into_checked_keep(
        &self,
        keep: &[bool],
        kept: u32,
        dst: &mut Self,
    ) -> Result<u32, McError> {
        let active = usize::try_from(self.len)
            .map_err(|_| McError::Compaction("bank len overflows usize".into()))?;
        if keep.len() != active {
            return Err(McError::Compaction(format!(
                "keep length {} != bank length {active}",
                keep.len()
            )));
        }
        if kept > dst.capacity {
            return Err(McError::Compaction(format!(
                "destination bank capacity {} < kept count {kept}",
                dst.capacity
            )));
        }

        dst.clear();
        let active_keep = keep.get(..active).unwrap_or(keep);
        let n_chunks = active.div_ceil(GATHER_CHUNK);
        let kept_usize = usize::try_from(kept).unwrap_or(0);
        let mut run = |tbl: &mut Vec<u16>, counts: &mut Vec<u16>| {
            tbl.clear();
            counts.clear();
            if tbl.capacity() < kept_usize {
                tbl.reserve(kept_usize - tbl.capacity());
            }
            if counts.capacity() < n_chunks {
                counts.reserve(n_chunks - counts.capacity());
            }
            let mut chunk_buf = [0_u16; GATHER_CHUNK];
            let mut base = 0_usize;
            while base < active {
                let end = (base + GATHER_CHUNK).min(active);
                let k = active_keep
                    .get(base..end)
                    .map_or(0, |kc| fill_kept_rel_from_keep(kc, &mut chunk_buf));
                counts.push(u16::try_from(k).unwrap_or(0));
                if let Some(indices) = chunk_buf.get(..k) {
                    tbl.extend_from_slice(indices);
                }
                base = end;
            }
            self.compact_all_lanes_with_table(active, tbl, counts, dst);
        };
        COMPACT_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let (tbl, counts) = &mut *guard;
                run(tbl, counts);
            } else {
                let mut tbl = Vec::with_capacity(kept_usize);
                let mut counts = Vec::with_capacity(n_chunks);
                run(&mut tbl, &mut counts);
            }
        });
        dst.len = kept;
        Ok(kept)
    }

    /// Zero-reallocation double-buffered compaction using an existing
    /// [`CompactionPlan`].
    ///
    /// Fails closed before mutating `dst` if the plan is malformed or
    /// exceeds `dst.capacity()`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] on plan error or insufficient `dst`
    /// capacity.
    pub fn compact_into_with_plan(
        &self,
        plan: &CompactionPlan,
        dst: &mut Self,
    ) -> Result<u32, McError> {
        let active = usize::try_from(self.len)
            .map_err(|_| McError::Compaction("bank len overflows usize".into()))?;
        validate_plan_for_len(plan, active)?;
        if plan.kept > dst.capacity {
            return Err(McError::Compaction(format!(
                "destination bank capacity {} < kept count {}",
                dst.capacity, plan.kept
            )));
        }

        dst.clear();
        let n_chunks = active.div_ceil(GATHER_CHUNK);
        let kept_usize = usize::try_from(plan.kept).unwrap_or(0);
        let mut run = |tbl: &mut Vec<u16>, counts: &mut Vec<u16>| {
            tbl.clear();
            counts.clear();
            if tbl.capacity() < kept_usize {
                tbl.reserve(kept_usize - tbl.capacity());
            }
            if counts.capacity() < n_chunks {
                counts.reserve(n_chunks - counts.capacity());
            }
            let mut chunk_buf = [0_u16; GATHER_CHUNK];
            let mut base = 0_usize;
            while base < active {
                let end = (base + GATHER_CHUNK).min(active);
                let k = plan
                    .offsets
                    .get(base..=end)
                    .map_or(0, |oc| fill_kept_rel_from_offsets(oc, &mut chunk_buf));
                counts.push(u16::try_from(k).unwrap_or(0));
                if let Some(indices) = chunk_buf.get(..k) {
                    tbl.extend_from_slice(indices);
                }
                base = end;
            }
            self.compact_all_lanes_with_table(active, tbl, counts, dst);
        };
        COMPACT_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let (tbl, counts) = &mut *guard;
                run(tbl, counts);
            } else {
                let mut tbl = Vec::with_capacity(kept_usize);
                let mut counts = Vec::with_capacity(n_chunks);
                run(&mut tbl, &mut counts);
            }
        });
        dst.len = plan.kept;
        Ok(plan.kept)
    }

    /// Compacts all 13 `SoA` lanes one full lane at a time using a precomputed
    /// branchless index table (`src` + `tbl` + `dst` = 3 streams instead of 26).
    #[inline]
    fn compact_all_lanes_with_table(
        &self,
        active: usize,
        tbl: &[u16],
        counts: &[u16],
        dst: &mut Self,
    ) {
        compact_lane_with_table(
            self.x.get(..active).unwrap_or(&self.x),
            tbl,
            counts,
            &mut dst.x,
        );
        compact_lane_with_table(
            self.y.get(..active).unwrap_or(&self.y),
            tbl,
            counts,
            &mut dst.y,
        );
        compact_lane_with_table(
            self.z.get(..active).unwrap_or(&self.z),
            tbl,
            counts,
            &mut dst.z,
        );
        compact_lane_with_table(
            self.u.get(..active).unwrap_or(&self.u),
            tbl,
            counts,
            &mut dst.u,
        );
        compact_lane_with_table(
            self.v.get(..active).unwrap_or(&self.v),
            tbl,
            counts,
            &mut dst.v,
        );
        compact_lane_with_table(
            self.w.get(..active).unwrap_or(&self.w),
            tbl,
            counts,
            &mut dst.w,
        );
        compact_lane_with_table(
            self.energy.get(..active).unwrap_or(&self.energy),
            tbl,
            counts,
            &mut dst.energy,
        );
        compact_lane_with_table(
            self.weight.get(..active).unwrap_or(&self.weight),
            tbl,
            counts,
            &mut dst.weight,
        );
        compact_lane_with_table(
            self.material.get(..active).unwrap_or(&self.material),
            tbl,
            counts,
            &mut dst.material,
        );
        compact_lane_with_table(
            self.cell.get(..active).unwrap_or(&self.cell),
            tbl,
            counts,
            &mut dst.cell,
        );
        compact_lane_with_table(
            self.rng_base.get(..active).unwrap_or(&self.rng_base),
            tbl,
            counts,
            &mut dst.rng_base,
        );
        compact_lane_with_table(
            self.rng_stride.get(..active).unwrap_or(&self.rng_stride),
            tbl,
            counts,
            &mut dst.rng_stride,
        );
        compact_lane_with_table(
            self.rng_ctr.get(..active).unwrap_or(&self.rng_ctr),
            tbl,
            counts,
            &mut dst.rng_ctr,
        );
    }

    /// Appends a slice of particles atomically, writing lane-by-lane to keep
    /// only two memory streams hot in L1D/dTLB instead of 13 concurrent pages.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] on capacity overflow or if any particle
    /// fails validation, leaving every lane untouched.
    pub fn push_batch(&mut self, particles: &[Particle]) -> Result<u32, McError> {
        let count = u32::try_from(particles.len())
            .map_err(|_| McError::Compaction("batch length overflows u32".into()))?;
        let next_len = self
            .len
            .checked_add(count)
            .ok_or_else(|| McError::Compaction("bank length overflow".into()))?;
        if next_len > self.capacity {
            return Err(McError::Compaction(format!(
                "particle bank capacity {} exhausted for batch of {count}",
                self.capacity
            )));
        }
        for p in particles {
            validate_particle(p)?;
        }
        let first_lane = self.len;
        let mut base = 0_usize;
        while base < particles.len() {
            let end = (base + GATHER_CHUNK).min(particles.len());
            if let Some(chunk) = particles.get(base..end) {
                self.x.extend(chunk.iter().map(|p| p.position.x));
                self.y.extend(chunk.iter().map(|p| p.position.y));
                self.z.extend(chunk.iter().map(|p| p.position.z));
                self.u.extend(chunk.iter().map(|p| p.direction.u));
                self.v.extend(chunk.iter().map(|p| p.direction.v));
                self.w.extend(chunk.iter().map(|p| p.direction.w));
                self.energy.extend(chunk.iter().map(|p| p.energy));
                self.weight.extend(chunk.iter().map(|p| p.weight));
                self.material.extend(chunk.iter().map(|p| p.material));
                self.cell.extend(chunk.iter().map(|p| p.cell));
                self.rng_base.extend(chunk.iter().map(|p| p.rng_base));
                self.rng_stride.extend(chunk.iter().map(|p| p.rng_stride));
                self.rng_ctr.extend(chunk.iter().map(|p| p.rng_ctr));
            }
            base = end;
        }
        self.len = next_len;
        Ok(first_lane)
    }

    /// Updates a lane's position after validating finiteness.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] if `lane` is out of range or any
    /// coordinate is non-finite.
    #[inline]
    pub fn set_position(&mut self, lane: u32, pos: &Point) -> Result<(), McError> {
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            return Err(McError::Compaction("position must be finite".into()));
        }
        let i = self.checked_index(lane)?;
        if let (Some(x), Some(y), Some(z)) =
            (self.x.get_mut(i), self.y.get_mut(i), self.z.get_mut(i))
        {
            *x = pos.x;
            *y = pos.y;
            *z = pos.z;
            Ok(())
        } else {
            Err(McError::Compaction("lane index out of bounds".into()))
        }
    }

    /// Updates a lane's unit direction after validating finiteness and norm.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] if `lane` is out of range or `dir` is
    /// not a finite unit vector.
    #[inline]
    pub fn set_direction(&mut self, lane: u32, dir: &Direction) -> Result<(), McError> {
        validate_direction(dir)?;
        let i = self.checked_index(lane)?;
        if let (Some(u), Some(v), Some(w)) =
            (self.u.get_mut(i), self.v.get_mut(i), self.w.get_mut(i))
        {
            *u = dir.u;
            *v = dir.v;
            *w = dir.w;
            Ok(())
        } else {
            Err(McError::Compaction("lane index out of bounds".into()))
        }
    }

    /// Updates a lane's cell and material indices.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] if `lane` is out of range.
    #[inline]
    pub fn set_cell_material(
        &mut self,
        lane: u32,
        cell: u32,
        material: u32,
    ) -> Result<(), McError> {
        let i = self.checked_index(lane)?;
        if let (Some(c), Some(m)) = (self.cell.get_mut(i), self.material.get_mut(i)) {
            *c = cell;
            *m = material;
            Ok(())
        } else {
            Err(McError::Compaction("lane index out of bounds".into()))
        }
    }

    /// Draws the next `u64` word from lane `lane`'s bounded `SplitMix64` stream
    /// and advances its counter, matching `atome_mc_kernel::rng::SplitMix64`
    /// bit-for-bit.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] if `lane` is out of bounds or its bounded
    /// counter stream is exhausted.
    #[inline]
    pub fn draw_rng_word(&mut self, lane: u32, seed: u64) -> Result<u64, McError> {
        let i = self
            .checked_index(lane)
            .map_err(|_| McError::Rng(format!("rng lane {lane} out of range")))?;
        let base = *self
            .rng_base
            .get(i)
            .ok_or_else(|| McError::Rng("rng base missing".into()))?;
        let stride = *self
            .rng_stride
            .get(i)
            .ok_or_else(|| McError::Rng("rng stride missing".into()))?;
        let ctr_slot = self
            .rng_ctr
            .get_mut(i)
            .ok_or_else(|| McError::Rng("rng counter missing".into()))?;
        if *ctr_slot >= stride {
            return Err(McError::Rng("bounded random stream exhausted".into()));
        }
        let next_ctr = ctr_slot.wrapping_add(1);
        let origin = seed.wrapping_add(base.wrapping_mul(SPLITMIX_GOLDEN));
        let state = origin.wrapping_add(next_ctr.wrapping_mul(SPLITMIX_GOLDEN));
        let word = splitmix64_mix(state);
        *ctr_slot = next_ctr;
        Ok(word)
    }

    /// Draws the next uniform `f64` in `[0, 1)` from lane `lane`'s bounded
    /// `SplitMix64` stream, bit-identical to `SplitMix64::next_f64`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] if `lane` is out of range or exhausted.
    #[inline]
    pub fn draw_rng_f64(&mut self, lane: u32, seed: u64) -> Result<f64, McError> {
        let word = self.draw_rng_word(lane, seed)?;
        Ok(f64::from_bits((word >> 12) | F64_ONE_BITS) - 1.0)
    }

    /// Reads the flight kinematics `(position, direction, energy, weight, cell)`
    /// for active lane index `i` without touching RNG metadata lanes.
    #[inline]
    #[must_use]
    pub fn lane_kinematics(&self, i: usize) -> Option<(Point, Direction, f64, f64, u32)> {
        Some((
            Point::new(*self.x.get(i)?, *self.y.get(i)?, *self.z.get(i)?),
            Direction {
                u: *self.u.get(i)?,
                v: *self.v.get(i)?,
                w: *self.w.get(i)?,
            },
            *self.energy.get(i)?,
            *self.weight.get(i)?,
            *self.cell.get(i)?,
        ))
    }

    /// Contiguous read-only slice of X coordinates.
    #[must_use]
    pub fn x_slice(&self) -> &[f64] {
        &self.x
    }

    /// Contiguous read-only slice of Y coordinates.
    #[must_use]
    pub fn y_slice(&self) -> &[f64] {
        &self.y
    }

    /// Contiguous read-only slice of Z coordinates.
    #[must_use]
    pub fn z_slice(&self) -> &[f64] {
        &self.z
    }

    /// Contiguous read-only slice of direction cosines `u`.
    #[must_use]
    pub fn u_slice(&self) -> &[f64] {
        &self.u
    }

    /// Contiguous read-only slice of direction cosines `v`.
    #[must_use]
    pub fn v_slice(&self) -> &[f64] {
        &self.v
    }

    /// Contiguous read-only slice of direction cosines `w`.
    #[must_use]
    pub fn w_slice(&self) -> &[f64] {
        &self.w
    }

    /// Contiguous read-only slice of energies (eV).
    #[must_use]
    pub fn energy_slice(&self) -> &[f64] {
        &self.energy
    }

    /// Contiguous read-only slice of statistical weights.
    #[must_use]
    pub fn weight_slice(&self) -> &[f64] {
        &self.weight
    }

    /// Contiguous read-only slice of material indices.
    #[must_use]
    pub fn material_slice(&self) -> &[u32] {
        &self.material
    }

    /// Contiguous read-only slice of cell indices.
    #[must_use]
    pub fn cell_slice(&self) -> &[u32] {
        &self.cell
    }

    /// Contiguous read-only slice of RNG range bases.
    #[must_use]
    pub fn rng_base_slice(&self) -> &[u64] {
        &self.rng_base
    }

    /// Contiguous read-only slice of RNG range strides.
    #[must_use]
    pub fn rng_stride_slice(&self) -> &[u64] {
        &self.rng_stride
    }

    /// Contiguous read-only slice of RNG event counters.
    #[must_use]
    pub fn rng_ctr_slice(&self) -> &[u64] {
        &self.rng_ctr
    }

    /// Returns the host allocated capacity of the underlying `x` lane vector
    /// (for verifying zero-reallocation reuse in hot loops).
    #[must_use]
    pub fn allocated_lane_capacity(&self) -> usize {
        self.x.capacity()
    }

    fn checked_index(&self, lane: u32) -> Result<usize, McError> {
        if lane >= self.len {
            return Err(McError::Compaction(format!(
                "lane {lane} outside active length {}",
                self.len
            )));
        }
        usize::try_from(lane)
            .map_err(|_| McError::Compaction("lane index overflows usize".into()))
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};

    fn sample_particle(id: u32) -> Result<Particle, McError> {
        let id_f = f64::from(id);
        Ok(Particle {
            position: Point::new(id_f, id_f * 2.0, id_f * 3.0),
            direction: Direction::new(1.0, 0.0, 0.0)?,
            energy: 1.0e6 + id_f * 100.0,
            weight: 1.0,
            material: id % 3,
            cell: id % 5,
            rng_base: u64::from(id) * 64,
            rng_stride: 64,
            rng_ctr: 0,
        })
    }

    #[test]
    fn device_soa_budget_within_128_bytes_per_neutron() {
        const {
            assert!(BYTES_PER_NEUTRON == 96);
            assert!(BYTES_PER_NEUTRON <= MAX_BYTES_PER_NEUTRON);
        }
        // 10^7 neutrons fit in <= 1.28 GB even with 256-byte per-lane padding.
        let ten_million = device_aligned_bytes(10_000_000).unwrap_or(usize::MAX);
        assert!(ten_million <= 10_000_000 * MAX_BYTES_PER_NEUTRON);
        assert_eq!(ten_million % CUDA_LANE_ALIGNMENT, 0);
    }

    #[test]
    fn push_get_roundtrip_is_bit_exact() -> Result<(), McError> {
        let mut bank = ParticleBank::with_capacity(8)?;
        assert!(bank.is_empty());
        assert_eq!(bank.capacity(), 8);
        assert_eq!(bank.get(0), None);

        let p0 = sample_particle(0)?;
        let p1 = sample_particle(1)?;
        assert_eq!(bank.push(&p0)?, 0);
        assert_eq!(bank.push(&p1)?, 1);
        assert_eq!(bank.len(), 2);
        assert!(!bank.is_empty());

        let got0 = bank
            .get(0)
            .ok_or_else(|| McError::Compaction("missing lane 0".into()))?;
        assert_eq!(got0.position.x.to_bits(), p0.position.x.to_bits());
        assert_eq!(got0.energy.to_bits(), p0.energy.to_bits());
        assert_eq!(got0, p0);
        assert_eq!(bank.get(1), Some(p1));
        assert_eq!(bank.get(2), None);
        Ok(())
    }

    #[test]
    fn overflow_and_invalid_particles_leave_bank_unchanged() -> Result<(), McError> {
        let mut bank = ParticleBank::with_capacity(1)?;
        let valid = sample_particle(0)?;
        assert_eq!(bank.push(&valid)?, 0);
        let snapshot = bank.clone();

        // Capacity overflow fails closed and preserves every lane.
        assert!(bank.push(&sample_particle(1)?).is_err());
        assert_eq!(bank, snapshot);

        // Invalid fields fail closed without partial mutation.
        let mut empty = ParticleBank::with_capacity(4)?;
        let mut bad_energy = valid.clone();
        bad_energy.energy = 0.0;
        assert!(empty.push(&bad_energy).is_err());

        let mut bad_weight = valid.clone();
        bad_weight.weight = -1.0;
        assert!(empty.push(&bad_weight).is_err());

        let mut bad_dir = valid.clone();
        bad_dir.direction = Direction {
            u: 2.0,
            v: 0.0,
            w: 0.0,
        };
        assert!(empty.push(&bad_dir).is_err());

        let mut bad_pos = valid.clone();
        bad_pos.position.x = f64::NAN;
        assert!(empty.push(&bad_pos).is_err());

        let mut bad_stride = valid.clone();
        bad_stride.rng_stride = 0;
        assert!(empty.push(&bad_stride).is_err());

        let mut bad_ctr = valid.clone();
        bad_ctr.rng_ctr = bad_ctr.rng_stride;
        assert!(empty.push(&bad_ctr).is_err());

        let mut bad_wrap = valid;
        bad_wrap.rng_base = u64::MAX;
        assert!(empty.push(&bad_wrap).is_err());

        assert!(empty.is_empty());
        assert!(ParticleBank::with_capacity(u32::MAX).is_err());
        Ok(())
    }

    #[test]
    fn compact_matches_filtered_lanes_and_rejects_corrupt_plans() -> Result<(), McError> {
        let mut bank = ParticleBank::with_capacity(8)?;
        let mut original = Vec::new();
        for i in 0..6 {
            let p = sample_particle(i)?;
            bank.push(&p)?;
            original.push(p);
        }
        let keep = [true, false, true, true, false, true];
        let expected: Vec<Particle> = original
            .iter()
            .zip(keep)
            .filter_map(|(p, flag)| if flag { Some(p.clone()) } else { None })
            .collect();

        // Mismatched keep length fails closed without mutating bank.
        let before = bank.clone();
        assert!(bank.compact(&[true, false]).is_err());
        assert_eq!(bank, before);

        // Corrupt plan fails closed without mutating bank.
        let corrupt = CompactionPlan {
            offsets: vec![0, 2, 2, 2, 2, 2, 2],
            kept: 2,
        };
        assert!(bank.compact_with_plan(&corrupt).is_err());
        assert_eq!(bank, before);

        // Repeated compaction on identical inputs produces identical banks.
        let mut clone_bank = bank.clone();
        assert_eq!(bank.compact(&keep)?, 4);
        assert_eq!(clone_bank.compact(&keep)?, 4);
        assert_eq!(bank, clone_bank);
        for (idx, exp) in expected.iter().enumerate() {
            let lane = u32::try_from(idx)
                .map_err(|_| McError::Compaction("idx overflow".into()))?;
            assert_eq!(bank.get(lane).as_ref(), Some(exp));
        }
        Ok(())
    }

    #[test]
    fn clear_and_compact_into_reuse_allocations_without_realloc() -> Result<(), McError> {
        let mut src = ParticleBank::with_capacity(16)?;
        let mut dst = ParticleBank::with_capacity(16)?;
        let src_cap = src.allocated_lane_capacity();
        let dst_cap = dst.allocated_lane_capacity();

        for i in 0..10 {
            src.push(&sample_particle(i)?)?;
        }
        let keep = [
            true, false, true, false, true, false, true, false, true, false,
        ];
        let kept = src.compact_into(&keep, &mut dst)?;
        assert_eq!(kept, 5);
        assert_eq!(dst.len(), 5);
        assert_eq!(dst.allocated_lane_capacity(), dst_cap);

        src.clear();
        assert!(src.is_empty());
        assert_eq!(src.allocated_lane_capacity(), src_cap);

        // Destination capacity overflow fails closed without modifying dst.
        let mut tiny = ParticleBank::with_capacity(2)?;
        tiny.push(&sample_particle(99)?)?;
        let tiny_before = tiny.clone();
        assert!(dst.compact_into(&[true; 5], &mut tiny).is_err());
        assert_eq!(tiny, tiny_before);
        Ok(())
    }

    #[test]
    fn bank_rng_draws_match_splitmix64_bitwise() -> Result<(), McError> {
        let seed = 0x5EED_CAFE_1234_5678_u64;
        let allocator = StreamAllocator::new(32, 4)?;
        let range = allocator.allocate(2, 3)?;
        let mut ref_rng = SplitMix64::from_range(seed, &range)?;

        let mut bank = ParticleBank::with_capacity(2)?;
        let mut p = sample_particle(0)?;
        p.rng_base = range.base();
        p.rng_stride = range.stride();
        p.rng_ctr = 0;
        let lane = bank.push(&p)?;

        for _ in 0..16 {
            assert_eq!(bank.draw_rng_word(lane, seed)?, ref_rng.next_word()?);
            assert_eq!(
                bank.draw_rng_f64(lane, seed)?.to_bits(),
                ref_rng.next_f64()?.to_bits()
            );
        }
        // Exhaustion after 32 words fails closed on both sides.
        assert!(bank.draw_rng_word(lane, seed).is_err());
        assert!(ref_rng.next_word().is_err());
        Ok(())
    }

    #[test]
    fn multichunk_compact_into_and_inplace_preserve_capacity_and_bits()
    -> Result<(), McError> {
        let n = 600_u32;
        let mut src = ParticleBank::with_capacity(n)?;
        let mut dst = ParticleBank::with_capacity(n)?;
        let dst_cap = dst.allocated_lane_capacity();
        let src_cap = src.allocated_lane_capacity();
        let mut expected = Vec::new();
        let mut keep = Vec::with_capacity(600);
        for i in 0..n {
            let p = sample_particle(i)?;
            src.push(&p)?;
            let flag = if i < 256 {
                true // exercises full-chunk extend_from_slice fast path
            } else if i < 512 {
                false // exercises empty-chunk skip fast path
            } else {
                (i % 3) == 0 // exercises partial-chunk indexed gather
            };
            keep.push(flag);
            if flag {
                expected.push(p);
            }
        }
        let kept_into = src.compact_into(&keep, &mut dst)?;
        let exp_len = u32::try_from(expected.len())
            .map_err(|_| McError::Compaction("len overflow".into()))?;
        assert_eq!(kept_into, exp_len);
        assert_eq!(dst.allocated_lane_capacity(), dst_cap);

        let kept_inplace = src.compact(&keep)?;
        assert_eq!(kept_inplace, exp_len);
        assert_eq!(src.allocated_lane_capacity(), src_cap);
        assert_eq!(src, dst);
        for (idx, exp) in expected.iter().enumerate() {
            let lane = u32::try_from(idx)
                .map_err(|_| McError::Compaction("idx overflow".into()))?;
            assert_eq!(dst.get(lane).as_ref(), Some(exp));
        }
        Ok(())
    }

    #[test]
    fn push_batch_matches_push_and_fails_closed() -> Result<(), McError> {
        let mut batch_bank = ParticleBank::with_capacity(8)?;
        let mut single_bank = ParticleBank::with_capacity(8)?;
        let mut batch = Vec::new();
        for i in 0..6 {
            let p = sample_particle(i)?;
            single_bank.push(&p)?;
            batch.push(p);
        }
        assert_eq!(batch_bank.push_batch(&batch)?, 0);
        assert_eq!(batch_bank, single_bank);

        // Overflow fails closed without mutating any lane.
        let before = batch_bank.clone();
        assert!(batch_bank.push_batch(&batch).is_err());
        assert_eq!(batch_bank, before);

        // Invalid particle anywhere in the batch fails closed atomically.
        let mut empty = ParticleBank::with_capacity(8)?;
        let mut bad = batch;
        if let Some(slot) = bad.get_mut(3) {
            slot.energy = -1.0;
        }
        assert!(empty.push_batch(&bad).is_err());
        assert!(empty.is_empty());

        // Plan compaction matches keep compaction bitwise.
        let keep = [true, false, true, true, false, true];
        let mut offsets = Vec::with_capacity(keep.len() + 1);
        offsets.push(0_u32);
        let mut acc = 0_u32;
        for &flag in &keep {
            acc += u32::from(flag);
            offsets.push(acc);
        }
        let plan = CompactionPlan { offsets, kept: acc };
        let mut dst_keep = ParticleBank::with_capacity(8)?;
        let mut dst_plan = ParticleBank::with_capacity(8)?;
        assert_eq!(batch_bank.compact_into(&keep, &mut dst_keep)?, acc);
        assert_eq!(
            batch_bank.compact_into_with_plan(&plan, &mut dst_plan)?,
            acc
        );
        assert_eq!(dst_keep, dst_plan);
        Ok(())
    }
}
