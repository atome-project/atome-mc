// SPDX-License-Identifier: MIT

//! # Compaction — deterministic prefix-sum queue compaction
//!
//! Checked exclusive prefix-sum planning and stable subsequence gathering for
//! particle queue compaction (see [`Compactor`] for a runnable example).
//!
//! ## Contract
//!
//! - `plan.offsets` has `keep.len() + 1` entries with `offsets[0] == 0` and
//!   `offsets[i + 1] == offsets[i] + u32::from(keep[i])`; `offsets[last] == kept`.
//! - [`Compact::apply`] validates length agreement, zero-start, non-decreasing
//!   unit steps (`delta <= 1`), and final `kept` consistency before returning
//!   output, so corrupt plans always fail closed with [`McError::Compaction`].
//! - All length and counter operations use checked conversions; output preserves
//!   relative order of kept elements identically across calls.
//!
//! ## Verification
//!
//! - Rocq `L1_MC_Compaction.v`: exclusive prefix-sum correctness, stable gather
//!   equivalence, and determinism (`Qed.`, zero `Admitted`).
//! - Kani: `check_compact_symbolic_flags` (symbolic `plan`) and
//!   `check_compact_apply_concrete` (concrete `plan` + `apply` + corrupt plans).
//! - Unit tests include a 2,000-trial deterministic `SplitMix64` property suite.
//!   GPU multi-block CTA-permutation invariance remains future CUDA work.

use crate::error::McError;
use creusot_std::prelude::ensures;
#[cfg(creusot)]
use creusot_std::prelude::{Int, Seq, invariant, logic, variant};

// - logic specifications section                                                     - //

/// Exact number of `true` flags in `keep[0..len]` (`0` for `len <= 0`).
#[cfg(creusot)]
#[logic(open)]
#[variant(len)]
pub fn count_kept_prefix(keep: Seq<bool>, len: Int) -> Int {
    pearlite! {
        if len <= 0 {
            0
        } else {
            count_kept_prefix(keep, len - 1) + if keep[len - 1] { 1 } else { 0 }
        }
    }
}

// - structures section                                                               - //

/// Compaction plan: exclusive prefix sums with a final sentinel.
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub struct CompactionPlan {
    /// `offsets[i]` = number of kept elements before index `i`.
    ///
    /// Length is `source.len() + 1`; the final entry equals `kept`.
    pub offsets: Vec<u32>,
    /// Total number of kept elements.
    pub kept: u32,
}

/// Stateless compaction engine (contract C16).
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::compact::{Compact, Compactor};
/// use atome_mc_kernel::error::McError;
///
/// # fn main() -> Result<(), McError> {
/// let compactor = Compactor;
/// let plan = compactor.plan(&[true, false, true])?;
/// let kept = compactor.apply(&plan, &[10, 20, 30])?;
/// assert_eq!(kept, vec![10, 30]);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone, Copy, Default)]
pub struct Compactor;

// - traits section                                                                   - //

/// Deterministic prefix-sum compaction.
pub trait Compact {
    /// Builds the compaction plan from keep flags (deterministic).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] when the input is too large for
    /// the `u32` lane indices or the kept count overflows.
    fn plan(&self, keep: &[bool]) -> Result<CompactionPlan, McError>;

    /// Applies a validated plan, gathering kept elements stably.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] when the source length differs
    /// from the plan, offsets are not a zero-based unit-step scan, or
    /// the final count disagrees with `kept`.
    fn apply<T: Clone>(
        &self,
        plan: &CompactionPlan,
        src: &[T],
    ) -> Result<Vec<T>, McError>;
}

// - compactor implementation section                                                 - //

impl Compact for Compactor {
    #[inline]
    #[allow(
        clippy::indexing_slicing,
        reason = "Creusot proves index < keep.len() inside the prefix-sum loop"
    )]
    #[ensures(match result {
        Ok(plan) => plan.offsets@.len() == keep@.len() + 1
            && plan.offsets@[0]@ == 0
            && plan.offsets@[keep@.len()]@ == plan.kept@
            && plan.kept@ == count_kept_prefix(keep@, keep@.len())
            && plan.kept@ <= keep@.len()
            && (forall<i: Int> 0 <= i && i < keep@.len() ==>
                plan.offsets@[i + 1]@
                    == plan.offsets@[i]@ + if keep@[i] { 1 } else { 0 }),
        Err(_) => keep@.len() >= 0xFFFF_FFFF,
    })]
    fn plan(&self, keep: &[bool]) -> Result<CompactionPlan, McError> {
        // Every kept count is bounded by keep.len(); checking once up
        // front keeps the hot prefix-sum loop branchless and error-free.
        const MAX_U32_LANES: usize = 0xFFFF_FFFF;
        if keep.len() > MAX_U32_LANES {
            return Err(McError::Compaction("kept-element count overflow".into()));
        }
        let capacity = keep.len().checked_add(1).ok_or_else(|| {
            McError::Compaction("compaction input length overflow".into())
        })?;
        let mut offsets = Vec::with_capacity(capacity);
        offsets.push(0);
        let mut kept = 0_u32;
        let mut index = 0_usize;
        #[invariant(index@ <= keep@.len())]
        #[invariant(offsets@.len() == index@ + 1)]
        #[invariant(offsets@[0]@ == 0)]
        #[invariant(offsets@[index@]@ == kept@)]
        #[invariant(kept@ == count_kept_prefix(keep@, index@))]
        #[invariant(kept@ <= index@)]
        #[invariant(forall<i: Int> 0 <= i && i < index@ ==>
            offsets@[i + 1]@ == offsets@[i]@ + if keep@[i] { 1 } else { 0 })]
        #[variant(keep@.len() - index@)]
        while index < keep.len() {
            kept = kept.wrapping_add(u32::from(keep[index]));
            offsets.push(kept);
            index += 1;
        }
        Ok(CompactionPlan { offsets, kept })
    }

    #[inline]
    #[allow(
        clippy::indexing_slicing,
        reason = "Creusot proves index < src.len() and index + 1 < plan.offsets.len()"
    )]
    #[ensures(match result {
        Ok(out) => plan.offsets@.len() == src@.len() + 1
            && plan.offsets@[0]@ == 0
            && plan.offsets@[src@.len()]@ == plan.kept@
            && out@.len() == plan.kept@
            && out@.len() <= src@.len()
            && (forall<i: Int> 0 <= i && i < src@.len() ==>
                plan.offsets@[i]@ <= plan.offsets@[i + 1]@
                && plan.offsets@[i + 1]@ <= plan.offsets@[i]@ + 1),
        Err(_) => true,
    })]
    fn apply<T: Clone>(
        &self,
        plan: &CompactionPlan,
        src: &[T],
    ) -> Result<Vec<T>, McError> {
        let expected = src
            .len()
            .checked_add(1)
            .ok_or_else(|| McError::Compaction("source length overflow".into()))?;
        if plan.offsets.len() != expected {
            return Err(McError::Compaction("plan/source length mismatch".into()));
        }
        if plan.offsets.first().copied() != Some(0) {
            return Err(McError::Compaction(
                "compaction offsets must start at zero".into(),
            ));
        }

        // Exact u32 -> usize capacity hint via u16 halves (avoids `as`
        // and fallible `try_from` extern calls in Creusot).
        let bytes = plan.kept.to_le_bytes();
        let lo = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let hi = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
        let kept_cap = hi.saturating_mul(65_536).saturating_add(lo);
        let capacity = kept_cap.min(src.len());
        let mut output = Vec::with_capacity(capacity);
        let mut previous = 0_u32;
        let mut index = 0_usize;
        #[invariant(index@ <= src@.len())]
        #[invariant(output@.len() == previous@)]
        #[invariant(previous@ <= index@)]
        #[invariant(plan.offsets@[index@]@ == previous@)]
        #[invariant(forall<i: Int> 0 <= i && i < index@ ==>
            plan.offsets@[i]@ <= plan.offsets@[i + 1]@
            && plan.offsets@[i + 1]@ <= plan.offsets@[i]@ + 1)]
        #[variant(src@.len() - index@)]
        while index < src.len() {
            let current = plan.offsets[index + 1];
            let delta = current.checked_sub(previous).ok_or_else(|| {
                McError::Compaction("compaction offsets decrease".into())
            })?;
            if delta > 1 {
                return Err(McError::Compaction(
                    "compaction offsets must increase by at most one".into(),
                ));
            }
            if delta == 1 {
                output.push(src[index].clone());
            }
            previous = current;
            index += 1;
        }
        if previous != plan.kept {
            return Err(McError::Compaction(
                "plan kept count disagrees with final offset".into(),
            ));
        }
        Ok(output)
    }
}

impl Compactor {
    /// Gathers kept source indices `0..len` in strictly ascending order
    /// according to a validated [`CompactionPlan`] (stable gather bijection).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] when `plan` fails length, zero-start,
    /// unit-step, or final kept-count validation.
    #[inline]
    #[allow(
        clippy::indexing_slicing,
        reason = "Creusot proves index + 1 < plan.offsets.len()"
    )]
    #[ensures(match result {
        Ok(out) => plan.offsets@.len() == len@ + 1
            && plan.offsets@[0]@ == 0
            && plan.offsets@[len@]@ == plan.kept@
            && out@.len() == plan.kept@
            && (forall<k: Int> 0 <= k && k < out@.len() ==> out@[k]@ < len@)
            && (forall<a: Int, b: Int> 0 <= a && a < b && b < out@.len()
                ==> out@[a]@ < out@[b]@)
            && (forall<i: Int> 0 <= i && i < len@
                && plan.offsets@[i + 1]@ == plan.offsets@[i]@ + 1
                ==> out@[plan.offsets@[i]@]@ == i),
        Err(_) => true,
    })]
    pub fn apply_indices(
        &self,
        plan: &CompactionPlan,
        len: usize,
    ) -> Result<Vec<usize>, McError> {
        let expected = len
            .checked_add(1)
            .ok_or_else(|| McError::Compaction("source length overflow".into()))?;
        if plan.offsets.len() != expected {
            return Err(McError::Compaction("plan/source length mismatch".into()));
        }
        if plan.offsets.first().copied() != Some(0) {
            return Err(McError::Compaction(
                "compaction offsets must start at zero".into(),
            ));
        }
        let bytes = plan.kept.to_le_bytes();
        let lo = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let hi = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
        let kept_cap = hi.saturating_mul(65_536).saturating_add(lo);
        let mut output: Vec<usize> = Vec::with_capacity(kept_cap.min(len));
        let mut previous = 0_u32;
        let mut index = 0_usize;
        #[invariant(index@ <= len@)]
        #[invariant(output@.len() == previous@)]
        #[invariant(previous@ <= index@)]
        #[invariant(plan.offsets@[index@]@ == previous@)]
        #[invariant(forall<i: Int> 0 <= i && i <= index@
            ==> plan.offsets@[i]@ <= previous@)]
        #[invariant(forall<k: Int> 0 <= k && k < output@.len() ==> output@[k]@ < index@)]
        #[invariant(forall<a: Int, b: Int> 0 <= a && a < b && b < output@.len()
            ==> output@[a]@ < output@[b]@)]
        #[invariant(forall<i: Int> 0 <= i && i < index@ ==>
            plan.offsets@[i]@ <= plan.offsets@[i + 1]@
            && plan.offsets@[i + 1]@ <= plan.offsets@[i]@ + 1)]
        #[invariant(forall<i: Int> 0 <= i && i < index@
            && plan.offsets@[i + 1]@ == plan.offsets@[i]@ + 1
            ==> output@[plan.offsets@[i]@]@ == i)]
        #[variant(len@ - index@)]
        while index < len {
            let current = plan.offsets[index + 1];
            let delta = current.checked_sub(previous).ok_or_else(|| {
                McError::Compaction("compaction offsets decrease".into())
            })?;
            if delta > 1 {
                return Err(McError::Compaction(
                    "compaction offsets must increase by at most one".into(),
                ));
            }
            if delta == 1 {
                output.push(index);
            }
            previous = current;
            index += 1;
        }
        if previous != plan.kept {
            return Err(McError::Compaction(
                "plan kept count disagrees with final offset".into(),
            ));
        }
        Ok(output)
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed fixtures and compactor-validated plans"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::rng::{CounterRng, SplitMix64};

    #[test]
    fn empty_all_and_none() -> Result<(), McError> {
        let compactor = Compactor;
        let empty = compactor.plan(&[])?;
        assert_eq!(empty.offsets, vec![0]);
        assert_eq!(empty.kept, 0);
        let empty_src: Vec<u32> = Vec::new();
        assert_eq!(compactor.apply(&empty, &empty_src)?, Vec::<u32>::new());

        let src = [10_u32, 20, 30];
        let none = compactor.plan(&[false, false, false])?;
        assert_eq!(compactor.apply(&none, &src)?, Vec::<u32>::new());
        let all = compactor.plan(&[true, true, true])?;
        assert_eq!(compactor.apply(&all, &src)?, src);
        Ok(())
    }

    #[test]
    fn matches_filtered_subsequence() -> Result<(), McError> {
        let mut rng = SplitMix64::from_state(0x00C0_FFEE);
        let mut keep = Vec::new();
        for _ in 0..256 {
            keep.push((rng.next_word()? & 1) == 1);
        }
        let src: Vec<u32> = (0..256).collect();
        let expected: Vec<u32> = src
            .iter()
            .zip(&keep)
            .filter_map(|(value, flag)| if *flag { Some(*value) } else { None })
            .collect();

        let compactor = Compactor;
        let plan = compactor.plan(&keep)?;
        let repeated = compactor.plan(&keep)?;
        assert_eq!(plan, repeated);
        assert_eq!(plan.offsets.len(), src.len() + 1);
        assert_eq!(compactor.apply(&plan, &src)?, expected);
        Ok(())
    }

    #[test]
    fn rejects_source_length_mismatch() -> Result<(), McError> {
        let compactor = Compactor;
        let plan = compactor.plan(&[true, false])?;
        assert!(compactor.apply(&plan, &[1_u32]).is_err());
        Ok(())
    }

    #[test]
    fn rejects_corrupt_plans() {
        let compactor = Compactor;
        let src = [1_u32, 2];
        let bad_start = CompactionPlan {
            offsets: vec![1, 1, 1],
            kept: 0,
        };
        assert!(compactor.apply(&bad_start, &src).is_err());
        let bad_step = CompactionPlan {
            offsets: vec![0, 2, 2],
            kept: 2,
        };
        assert!(compactor.apply(&bad_step, &src).is_err());
        let decreasing = CompactionPlan {
            offsets: vec![0, 1, 0],
            kept: 0,
        };
        assert!(compactor.apply(&decreasing, &src).is_err());
        let bad_count = CompactionPlan {
            offsets: vec![0, 1, 1],
            kept: 0,
        };
        assert!(compactor.apply(&bad_count, &src).is_err());
    }

    /// Deterministic zero-dependency property test (MC-1a task 0.6):
    /// 2,000 `SplitMix64`-driven trials asserting plan determinism,
    /// unit-step offset scans, kept-count agreement, and stable
    /// gather equivalence with the filtered subsequence.
    #[test]
    fn property_tests_2000_trials() -> Result<(), McError> {
        let compactor = Compactor;
        let mut rng = SplitMix64::from_state(0xC0FF_EE42);
        for _trial in 0..2_000 {
            let len = usize::try_from(rng.next_word()? % 65).unwrap_or(0);
            let mut keep = Vec::with_capacity(len);
            let mut src = Vec::with_capacity(len);
            for index in 0..len {
                keep.push((rng.next_word()? & 1) == 1);
                src.push(u32::try_from(index).unwrap_or(u32::MAX));
            }
            let expected: Vec<u32> = src
                .iter()
                .zip(&keep)
                .filter_map(|(value, flag)| if *flag { Some(*value) } else { None })
                .collect();

            let plan = compactor.plan(&keep)?;
            let repeated = compactor.plan(&keep)?;
            assert_eq!(plan, repeated);
            assert_eq!(plan.offsets.len(), len + 1);
            assert_eq!(plan.offsets.first().copied(), Some(0));
            // Unit-step, non-decreasing offset scan.
            for pair in plan.offsets.windows(2) {
                let delta = pair[1].checked_sub(pair[0]).unwrap_or(u32::MAX);
                assert!(delta <= 1);
            }
            let kept = u32::try_from(expected.len()).unwrap_or(u32::MAX);
            assert_eq!(plan.kept, kept);
            assert_eq!(plan.offsets.last().copied(), Some(kept));
            // Stable gather equals the filtered subsequence, in order.
            assert_eq!(compactor.apply(&plan, &src)?, expected);
            let idx_out = compactor.apply_indices(&plan, len)?;
            assert_eq!(idx_out.len(), expected.len());
            for (k, &src_i) in idx_out.iter().enumerate() {
                assert_eq!(u32::try_from(src_i).unwrap_or(u32::MAX), expected[k]);
            }
        }
        Ok(())
    }
}
