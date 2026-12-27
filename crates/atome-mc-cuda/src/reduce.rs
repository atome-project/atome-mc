// SPDX-License-Identifier: MIT

//! # Reduce — canonical two-pass deterministic 256-lane `f64` reduction
//!
//! Pure-Rust reference implementation matching Rocq `L1_MC_Reduction.v`
//! (`MC-RED-1`) and `kernels/reduce_tallies.cu`:
//!
//! - **Pass 1:** partitions lanes into consecutive 256-lane blocks summed in
//!   strictly ascending lane order (`0..count`), writing each block partial
//!   into its disjoint block slot `partials[blk]`.
//! - **Pass 2:** sums block partials in strictly ascending block index order.
//!
//! Zero atomics; bit-identical under arbitrary CTA arrival permutations.

use atome_mc_kernel::error::McError;

// - constants section                                                                - //

/// Fixed number of consecutive lanes per Pass 1 reduction block
/// (matches `reduce_tallies.cu` and `L1_MC_Reduction.v`).
pub const REDUCTION_BLOCK_SIZE: usize = 256;

// - reduction helpers section                                                        - //

/// Classifies a non-finite 256-lane block on the cold error path.
#[cold]
fn classify_nonfinite_block(slice: &[f64]) -> McError {
    if slice.iter().any(|v| !v.is_finite()) {
        McError::Estimator("non-finite input in tally reduction".into())
    } else {
        McError::Estimator("non-finite partial sum in tally reduction".into())
    }
}

/// Sums one Pass 1 block (`<= 256` lanes) in strict ascending lane order.
///
/// Rejects non-finite lanes before adding so IEEE-754 invalid-operation
/// (`NaN` on `+Inf + -Inf`) can never occur even on malformed inputs, while
/// preserving bit-exact ascending parenthesization for all finite inputs.
#[inline]
fn reduce_block_256(slice: &[f64]) -> Result<f64, McError> {
    let mut acc = 0.0_f64;
    let (chunks, remainder) = slice.as_chunks::<4>();
    for &[v0, v1, v2, v3] in chunks {
        if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() || !v3.is_finite() {
            return Err(McError::Estimator(
                "non-finite input in tally reduction".into(),
            ));
        }
        acc += v0;
        acc += v1;
        acc += v2;
        acc += v3;
    }
    for &v in remainder {
        if !v.is_finite() {
            return Err(McError::Estimator(
                "non-finite input in tally reduction".into(),
            ));
        }
        acc += v;
    }
    if !acc.is_finite() {
        return Err(classify_nonfinite_block(slice));
    }
    Ok(acc)
}

/// Validates that `schedule` is a bijection on `0..n_blocks`.
fn validate_cta_schedule(schedule: &[usize], n_blocks: usize) -> Result<(), McError> {
    if schedule.len() != n_blocks {
        #[cfg(kani)]
        return Err(McError::Estimator("CTA schedule length mismatch".into()));
        #[cfg(not(kani))]
        return Err(McError::Estimator(format!(
            "CTA schedule length {} != block count {n_blocks}",
            schedule.len()
        )));
    }
    let mut seen = vec![false; n_blocks];
    for &blk in schedule {
        let Some(slot) = seen.get_mut(blk) else {
            #[cfg(kani)]
            return Err(McError::Estimator("CTA schedule block out of range".into()));
            #[cfg(not(kani))]
            return Err(McError::Estimator(format!(
                "CTA schedule block {blk} outside 0..{n_blocks}"
            )));
        };
        if *slot {
            #[cfg(kani)]
            return Err(McError::Estimator("CTA schedule repeats block".into()));
            #[cfg(not(kani))]
            return Err(McError::Estimator(format!(
                "CTA schedule repeats block {blk}"
            )));
        }
        *slot = true;
    }
    Ok(())
}

/// Runs Pass 1 in pre-validated CTA arrival order into reusable `partials`,
/// followed by strictly ascending Pass 2 summation.
fn scheduled_reduce_validated(
    values: &[f64],
    cta_schedule: &[usize],
    partials: &mut [f64],
) -> Result<f64, McError> {
    for &blk in cta_schedule {
        let start = blk * REDUCTION_BLOCK_SIZE;
        let end = (start + REDUCTION_BLOCK_SIZE).min(values.len());
        let slice = values
            .get(start..end)
            .ok_or_else(|| McError::Estimator("reduction block slice error".into()))?;
        let acc = reduce_block_256(slice)?;
        if let Some(slot) = partials.get_mut(blk) {
            *slot = acc;
        }
    }

    let mut total = 0.0_f64;
    for &p in partials.iter() {
        total += p;
    }
    if !total.is_finite() {
        return Err(McError::Estimator(
            "non-finite final sum in tally reduction".into(),
        ));
    }
    Ok(total)
}

// - public reduction api section                                                     - //

/// Canonical two-pass deterministic `f64` sum matching `L1_MC_Reduction.v`
/// (`MC-RED-1`) and `kernels/reduce_tallies.cu`.
///
/// # Errors
///
/// Returns [`McError::Estimator`] on empty input or any non-finite input,
/// partial, or output sum.
///
/// ```
/// use atome_mc_cuda::reduce::canonical_reduce_f64;
/// use atome_mc_kernel::error::McError;
///
/// # fn main() -> Result<(), McError> {
/// let sum = canonical_reduce_f64(&[1.0, 2.0, 3.0, 4.0, 5.0])?;
/// assert_eq!(sum.to_bits(), 15.0_f64.to_bits());
/// # Ok(())
/// # }
/// ```
pub fn canonical_reduce_f64(values: &[f64]) -> Result<f64, McError> {
    if values.is_empty() {
        return Err(McError::Estimator(
            "canonical reduction requires non-empty input".into(),
        ));
    }
    let mut total = 0.0_f64;
    for chunk in values.chunks(REDUCTION_BLOCK_SIZE) {
        let partial = reduce_block_256(chunk)?;
        total += partial;
    }
    if !total.is_finite() {
        return Err(McError::Estimator(
            "non-finite final sum in tally reduction".into(),
        ));
    }
    Ok(total)
}

/// Executes Pass 1 in arbitrary CTA arrival order `cta_schedule` (writing
/// each block's partial to its fixed slot `partials[blk]`) followed by
/// Pass 2 in strictly ascending block-index order.
///
/// # Errors
///
/// Returns [`McError::Estimator`] on empty input, invalid permutation, or
/// any non-finite value.
pub fn scheduled_reduce_f64(
    values: &[f64],
    cta_schedule: &[usize],
) -> Result<f64, McError> {
    if values.is_empty() {
        return Err(McError::Estimator(
            "scheduled reduction requires non-empty input".into(),
        ));
    }
    let n_blocks = values.len().div_ceil(REDUCTION_BLOCK_SIZE);
    validate_cta_schedule(cta_schedule, n_blocks)?;
    let mut partials = vec![0.0_f64; n_blocks];
    scheduled_reduce_validated(values, cta_schedule, &mut partials)
}

/// Reduces a 2D tally scratch buffer `[tally * n_lanes + lane]` across
/// `n_tallies` tallies using canonical 256-lane two-pass reduction.
///
/// # Errors
///
/// Returns [`McError::Estimator`] on empty inputs, buffer length mismatch,
/// invalid `cta_schedule`, or non-finite values.
pub fn reduce_tallies(
    scratch: &[f64],
    n_lanes: usize,
    n_tallies: usize,
    cta_schedule: Option<&[usize]>,
) -> Result<Vec<f64>, McError> {
    let mut out = Vec::with_capacity(n_tallies);
    reduce_tallies_into(scratch, n_lanes, n_tallies, cta_schedule, &mut out)?;
    Ok(out)
}

/// Reduces a 2D tally scratch buffer directly into a reusable `out` vector.
///
/// # Errors
///
/// Returns [`McError::Estimator`] on empty inputs, buffer length mismatch,
/// invalid `cta_schedule`, or non-finite values.
pub fn reduce_tallies_into(
    scratch: &[f64],
    n_lanes: usize,
    n_tallies: usize,
    cta_schedule: Option<&[usize]>,
    out: &mut Vec<f64>,
) -> Result<(), McError> {
    if n_lanes == 0 || n_tallies == 0 {
        return Err(McError::Estimator(
            "reduce_tallies requires positive n_lanes and n_tallies".into(),
        ));
    }
    let expected = n_lanes
        .checked_mul(n_tallies)
        .ok_or_else(|| McError::Estimator("tally scratch size overflow".into()))?;
    if scratch.len() != expected {
        return Err(McError::Estimator(format!(
            "tally scratch length {} != {expected}",
            scratch.len()
        )));
    }
    out.clear();
    if out.capacity() < n_tallies {
        out.reserve_exact(n_tallies - out.len());
    }
    if let Some(sched) = cta_schedule {
        let n_blocks = n_lanes.div_ceil(REDUCTION_BLOCK_SIZE);
        validate_cta_schedule(sched, n_blocks)?;
        let mut partials = vec![0.0_f64; n_blocks];
        for t in 0..n_tallies {
            let start = t * n_lanes;
            let end = start + n_lanes;
            let row = scratch.get(start..end).ok_or_else(|| {
                McError::Estimator("tally row slice out of range".into())
            })?;
            out.push(scheduled_reduce_validated(row, sched, &mut partials)?);
        }
    } else {
        for t in 0..n_tallies {
            let start = t * n_lanes;
            let end = start + n_lanes;
            let row = scratch.get(start..end).ok_or_else(|| {
                McError::Estimator("tally row slice out of range".into())
            })?;
            out.push(canonical_reduce_f64(row)?);
        }
    }
    Ok(())
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn s4_schedules() -> Vec<[usize; 4]> {
        let mut out = Vec::with_capacity(24);
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    let d = 6 - a - b - c;
                    out.push([a, b, c, d]);
                }
            }
        }
        out
    }

    #[test]
    fn canonical_reduction_matches_cpp_cuda_golden_and_40_cta_schedules()
    -> Result<(), McError> {
        let mut lanes = Vec::with_capacity(1000);
        for i in 0_u32..1000 {
            let v = if i == 0 {
                1.0e16
            } else if i == 256 {
                -1.0e16
            } else {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                sign * (0.125 + f64::from((i * 17) % 97) * 1.0e-4)
            };
            lanes.push(v);
        }

        let canonical = canonical_reduce_f64(&lanes)?;
        assert_eq!(canonical.to_bits(), 0x4035_07a7_86c2_2683_u64);

        for sched in s4_schedules() {
            let val = scheduled_reduce_f64(&lanes, &sched)?;
            assert_eq!(val.to_bits(), canonical.to_bits());
        }

        let lanes6: Vec<f64> = (0_u32..1500)
            .map(|i| {
                if i == 0 {
                    1.0e16
                } else if i == 256 {
                    -1.0e16
                } else {
                    f64::from((i * 13) % 89) * 1.0e-3
                }
            })
            .collect();
        let canonical6 = canonical_reduce_f64(&lanes6)?;
        let grid6_scheds: [[usize; 6]; 16] = [
            [0, 1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1, 0],
            [1, 3, 5, 0, 2, 4],
            [4, 2, 0, 5, 3, 1],
            [2, 5, 0, 3, 1, 4],
            [3, 0, 4, 1, 5, 2],
            [5, 0, 4, 1, 3, 2],
            [2, 3, 1, 4, 0, 5],
            [0, 2, 4, 5, 3, 1],
            [1, 0, 3, 2, 5, 4],
            [4, 5, 2, 3, 0, 1],
            [3, 5, 1, 4, 2, 0],
            [0, 5, 1, 4, 2, 3],
            [2, 0, 5, 1, 4, 3],
            [4, 1, 5, 2, 0, 3],
            [3, 2, 4, 0, 5, 1],
        ];
        for sched in grid6_scheds {
            let val = scheduled_reduce_f64(&lanes6, &sched)?;
            assert_eq!(val.to_bits(), canonical6.to_bits());
        }
        Ok(())
    }

    #[test]
    fn rejects_empty_nonfinite_and_corrupt_schedules() {
        assert!(canonical_reduce_f64(&[]).is_err());
        assert!(canonical_reduce_f64(&[1.0, f64::NAN]).is_err());
        assert!(canonical_reduce_f64(&[f64::MAX, f64::MAX]).is_err());
        assert!(scheduled_reduce_f64(&[1.0; 300], &[0]).is_err());
        assert!(scheduled_reduce_f64(&[1.0; 300], &[0, 0]).is_err());
        assert!(scheduled_reduce_f64(&[1.0; 300], &[0, 2]).is_err());
        assert!(reduce_tallies(&[], 0, 1, None).is_err());
        assert!(reduce_tallies(&[1.0, 2.0], 3, 1, None).is_err());
    }
}
