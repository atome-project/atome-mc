// SPDX-License-Identifier: MIT

//! # RNG — seeded, bounded `SplitMix64` counter streams
//!
//! Deterministic counter-based PRNG and schedule-independent stream allocation
//! so CPU histories and GPU warps produce bit-identical random sequences.
//!
//! ## Disjointness contract
//!
//! For one [`StreamAllocator`] configuration and master seed, logical history
//! ordinal `n = batch * histories_per_batch + history` owns counter interval
//! `[n * stride, (n + 1) * stride)`. Word `k` in that interval is
//! `mix64(seed + (base + k + 1) * GOLDEN) mod 2^64`. Because `GOLDEN` is odd
//! and `mix64` is a bijection on `Z / 2^64 Z`, distinct counter indices yield
//! distinct states and words; checked arithmetic rejects counter-space
//! wraparound and bounded exhaustion returns [`McError::Rng`].
//!
//! This establishes algorithmic stream disjointness, not empirical statistical
//! quality (TestU01-class testing remains separate).
//!
//! ## Verification
//!
//! - Rocq `L1_MC_Prng.v`: `mix64` bijection, range disjointness, deterministic
//!   seeded replay, and known-answer vectors (`Qed.`, zero `Admitted`).
//! - Kani: `check_stream_allocator_disjoint` verified over symbolic indices.
//! - Creusot: `#[ensures]` postconditions on allocator, range, and stream state.
//!
//! ```
//! use atome_mc_kernel::error::McError;
//! use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
//! # fn main() -> Result<(), McError> {
//! let alloc = StreamAllocator::new(8, 16)?;
//! let range = alloc.allocate(0, 3)?;
//! let mut a = SplitMix64::from_range(0x5EED, &range)?;
//! let mut b = SplitMix64::from_range(0x5EED, &range)?;
//! assert_eq!(a.next_word()?, b.next_word()?);
//! assert!((0.0..1.0).contains(&a.next_f64()?));
//! # Ok(())
//! # }
//! ```
//!
//! ## Types
//!
//! - [`StreamAllocator`] / [`Allocate`]: checked range assignment per history.
//! - [`StreamRange`]: opaque owned counter interval.
//! - [`SplitMix64`] / [`CounterRng`]: bounded or canonical `SplitMix64` stream.

// Creusot's derive expansion does not count accessor reads of private
// fields (spurious `dead_code` warnings under `cargo creusot` only);
// normal builds read every field and keep the dead-code wall.
#![cfg_attr(
    creusot,
    allow(
        dead_code,
        reason = "creusot misses accessor reads; normal builds read them"
    )
)]

use crate::error::McError;
use creusot_std::prelude::ensures;
#[cfg(creusot)]
use creusot_std::prelude::{Invariant, logic, requires};

// - constants section                                                                - //

/// Golden-ratio counter increment of `SplitMix64` (contract C19).
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// First mixing multiplier of the `SplitMix64` finalizer.
const MIX_1: u64 = 0xBF58_476D_1CE4_E5B9;

/// Second mixing multiplier of the `SplitMix64` finalizer.
const MIX_2: u64 = 0x94D0_49BB_1331_11EB;

/// Bit pattern of the `f64` exponent field for values in `[1, 2)`.
const F64_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

// - stream range and allocator section                                               - //

/// A logical history's owned interval of campaign counter indices.
///
/// Fields are private so only [`StreamAllocator`] can construct a range.
/// Disjointness is guaranteed for ranges from one allocator
/// configuration; mixing configurations is outside the contract.
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub struct StreamRange {
    /// Logical batch index.
    batch: u64,
    /// Logical history index within the batch.
    history: u64,
    /// First campaign counter index owned by this history.
    base: u64,
    /// Number of random words reserved for this history.
    stride: u64,
}

impl StreamRange {
    /// Logical batch index.
    #[inline]
    #[ensures(result == self.batch)]
    #[must_use]
    pub fn batch(&self) -> u64 {
        self.batch
    }

    /// Logical history index within the batch.
    #[inline]
    #[ensures(result == self.history)]
    #[must_use]
    pub fn history(&self) -> u64 {
        self.history
    }

    /// First owned campaign counter index.
    #[inline]
    #[ensures(result == self.base)]
    #[must_use]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Number of owned random words.
    #[inline]
    #[ensures(result == self.stride)]
    #[must_use]
    pub fn stride(&self) -> u64 {
        self.stride
    }
}

/// Checked random-access allocation of disjoint history ranges.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::rng::{Allocate, StreamAllocator};
///
/// # fn main() -> Result<(), McError> {
/// let alloc = StreamAllocator::new(8, 4)?;
/// let first = alloc.allocate(0, 0)?;
/// let second = alloc.allocate(0, 1)?;
/// assert_eq!(first.base() + first.stride(), second.base());
/// # Ok(())
/// # }
/// ```
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub struct StreamAllocator {
    /// Number of counters reserved per history; strictly positive.
    stride: u64,
    /// Number of histories in each batch; strictly positive.
    histories_per_batch: u64,
}

#[cfg(creusot)]
impl Invariant for StreamAllocator {
    #[logic(open(self))]
    fn invariant(self) -> bool {
        pearlite! { self.stride@ > 0 && self.histories_per_batch@ > 0 }
    }
}

impl StreamAllocator {
    /// Creates an allocator for a fixed batch layout.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] when `stride` or `histories_per_batch`
    /// is zero.
    #[ensures(match result {
        Ok(alloc) => {
            stride@ > 0
                && histories_per_batch@ > 0
                && alloc.stride == stride
                && alloc.histories_per_batch == histories_per_batch
        }
        Err(_) => stride@ == 0 || histories_per_batch@ == 0,
    })]
    pub fn new(stride: u64, histories_per_batch: u64) -> Result<Self, McError> {
        if stride == 0 || histories_per_batch == 0 {
            return Err(McError::Rng(
                "allocator stride and histories_per_batch must be positive".into(),
            ));
        }
        Ok(Self {
            stride,
            histories_per_batch,
        })
    }

    /// Configured words per history.
    #[inline]
    #[ensures(result == self.stride)]
    #[must_use]
    pub fn stride(&self) -> u64 {
        self.stride
    }

    /// Configured histories per batch.
    #[inline]
    #[ensures(result == self.histories_per_batch)]
    #[must_use]
    pub fn histories_per_batch(&self) -> u64 {
        self.histories_per_batch
    }
}

/// Disjoint stream-range allocation.
pub trait Allocate {
    /// Returns the range owned by logical `(batch, history)`.
    ///
    /// The computation is random-access and side-effect free: execution
    /// order cannot change a history's stream.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] when `history` is outside the configured
    /// batch or any counter-space computation overflows.
    fn allocate(&self, batch: u64, history: u64) -> Result<StreamRange, McError>;
}

impl Allocate for StreamAllocator {
    #[inline]
    #[ensures(match result {
        Ok(range) => {
            history@ < self.histories_per_batch@
                && range.batch == batch
                && range.history == history
                && range.stride == self.stride
                && range.base@
                    == (batch@ * self.histories_per_batch@ + history@) * self.stride@
                && range.base@ + range.stride@ <= u64::MAX@
        }
        Err(_) => true,
    })]
    fn allocate(&self, batch: u64, history: u64) -> Result<StreamRange, McError> {
        if history >= self.histories_per_batch {
            return Err(McError::Rng(
                "history index outside configured batch".into(),
            ));
        }
        let ordinal = batch
            .checked_mul(self.histories_per_batch)
            .and_then(|value| value.checked_add(history))
            .ok_or_else(|| McError::Rng("history ordinal overflow".into()))?;
        let base = ordinal
            .checked_mul(self.stride)
            .ok_or_else(|| McError::Rng("counter space exhausted".into()))?;
        base.checked_add(self.stride)
            .ok_or_else(|| McError::Rng("counter space exhausted".into()))?;
        Ok(StreamRange {
            batch,
            history,
            base,
            stride: self.stride,
        })
    }
}

/// Proves that distinct `(batch, history)` pairs assigned by the same
/// [`StreamAllocator`] yield disjoint counter intervals
/// `[base, base + stride)` (MC-PRNG-5).
#[cfg(creusot)]
#[logic]
#[requires(alloc.stride@ > 0 && alloc.histories_per_batch@ > 0)]
#[requires(h1@ < alloc.histories_per_batch@ && h2@ < alloc.histories_per_batch@)]
#[requires(b1@ != b2@ || h1@ != h2@)]
#[ensures(
    (b1@ * alloc.histories_per_batch@ + h1@) * alloc.stride@ + alloc.stride@
        <= (b2@ * alloc.histories_per_batch@ + h2@) * alloc.stride@
    || (b2@ * alloc.histories_per_batch@ + h2@) * alloc.stride@ + alloc.stride@
        <= (b1@ * alloc.histories_per_batch@ + h1@) * alloc.stride@
)]
fn stream_ranges_disjoint(alloc: StreamAllocator, b1: u64, h1: u64, b2: u64, h2: u64) {
    let _ = (alloc, b1, h1, b2, h2);
}

// - splitmix64 generator section                                                     - //

/// 64-bit counter-based PRNG (`SplitMix64`, contract C19).
///
/// State is private. [`SplitMix64::from_state`] creates an unbounded
/// canonical generator for local sampling and known-answer tests;
/// [`SplitMix64::from_range`] creates a seeded, bounded history stream.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::error::McError;
/// use atome_mc_kernel::rng::{CounterRng, SplitMix64};
///
/// # fn main() -> Result<(), McError> {
/// let mut a = SplitMix64::from_state(42);
/// let mut b = SplitMix64::from_state(42);
/// assert_eq!(a.next_word()?, b.next_word()?);
/// assert!((0.0..1.0).contains(&a.next_f64()?));
/// # Ok(())
/// # }
/// ```
#[cfg_attr(creusot, derive(creusot_std::prelude::DeepModel))]
#[derive(Debug, Clone)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub struct SplitMix64 {
    /// Canonical state before counter zero of this stream.
    origin: u64,
    /// Index of the next word within this stream.
    counter: u64,
    /// Owned word count; `None` is the unbounded canonical generator.
    limit: Option<u64>,
}

/// Counter-based random stream generation.
pub trait CounterRng {
    /// Returns the next 64-bit word and advances the counter.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] when a bounded stream is exhausted.
    fn next_word(&mut self) -> Result<u64, McError>;

    /// Uniform `f64` in `[0, 1)` from the next word (2^-52 granularity).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] when a bounded stream is exhausted.
    #[cfg(not(creusot))]
    fn next_f64(&mut self) -> Result<f64, McError>;
}

/// Maps a 64-bit pseudorandom word to the IEEE-754 binary64 bit pattern of a
/// value in `[1.0, 2.0)` (exponent `0x3FF`, top 52 bits as mantissa).
#[inline]
#[ensures(result@ >= F64_ONE_BITS@ && result@ < 0x4000_0000_0000_0000)]
#[must_use]
pub fn word_to_unit_f64_bits(word: u64) -> u64 {
    // `word / 4096` equals `word >> 12` (bits 0..52), disjoint from
    // `F64_ONE_BITS` (bits 52..62), so addition is bit-identical to OR.
    F64_ONE_BITS + (word / 4096)
}

/// Applies the `SplitMix64` finalizer (xor-shift/multiply cascade).
///
/// Pure bijection over Z/2^64Z; every step is invertible — the bijection
/// obligation of Rocq `L1_MC_Prng.v` (BRIDGE-MAP MC-PRNG-1).
#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(MIX_1);
    z = (z ^ (z >> 27)).wrapping_mul(MIX_2);
    z ^ (z >> 31)
}

impl SplitMix64 {
    /// Creates an unbounded canonical generator from a raw origin state.
    ///
    /// This is intended for local sampling and reference vectors, not for
    /// allocating transport histories. Use [`StreamAllocator`] and
    /// [`SplitMix64::from_range`] for disjoint history streams.
    #[inline]
    #[ensures(result.origin == state
        && result.counter == 0u64
        && result.limit == None)]
    #[must_use = "the generator is meant to be advanced"]
    pub fn from_state(state: u64) -> Self {
        Self {
            origin: state,
            counter: 0,
            limit: None,
        }
    }

    /// Creates a bounded stream for an allocated range and master seed.
    ///
    /// Word `k` is `mix64(seed + (base + k + 1) * GOLDEN)` modulo
    /// `2^64`, exactly the corresponding offset in the canonical cycle.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Rng`] for a zero stride or counter-range
    /// overflow. Exhaustion is reported by [`CounterRng::next_word`].
    #[inline]
    #[ensures(match result {
        Ok(stream) => {
            range.stride@ > 0
                && range.base@ + range.stride@ <= u64::MAX@
                && stream.counter == 0u64
                && stream.limit == Some(range.stride)
        }
        Err(_) => range.stride@ == 0 || range.base@ + range.stride@ > u64::MAX@,
    })]
    pub fn from_range(seed: u64, range: &StreamRange) -> Result<Self, McError> {
        if range.stride == 0 {
            return Err(McError::Rng("stream range stride must be positive".into()));
        }
        range
            .base
            .checked_add(range.stride)
            .ok_or_else(|| McError::Rng("stream range overflows counter space".into()))?;
        let origin = seed.wrapping_add(range.base.wrapping_mul(GOLDEN));
        Ok(Self {
            origin,
            counter: 0,
            limit: Some(range.stride),
        })
    }

    /// Index of the next word within this stream.
    #[inline]
    #[ensures(result == self.counter)]
    #[must_use]
    pub fn counter(&self) -> u64 {
        self.counter
    }
}

impl CounterRng for SplitMix64 {
    #[inline]
    #[ensures((^self).origin == self.origin && (^self).limit == self.limit)]
    #[ensures(match result {
        Ok(_) => match self.limit {
            Some(limit) => {
                self.counter@ < limit@ && (^self).counter@ == self.counter@ + 1
            }
            None => true,
        },
        Err(_) => match self.limit {
            Some(limit) => {
                self.counter@ >= limit@ && (^self).counter == self.counter
            }
            None => false,
        },
    })]
    fn next_word(&mut self) -> Result<u64, McError> {
        if self.limit.is_some_and(|limit| self.counter >= limit) {
            return Err(McError::Rng("bounded random stream exhausted".into()));
        }
        let next_counter = self.counter.wrapping_add(1);
        let state = self.origin.wrapping_add(next_counter.wrapping_mul(GOLDEN));
        let word = mix64(state);
        self.counter = next_counter;
        Ok(word)
    }

    #[cfg(not(creusot))]
    #[inline]
    fn next_f64(&mut self) -> Result<f64, McError> {
        // The top 52 bits of the word become the mantissa of a value in
        // [1, 2); subtracting 1.0 yields [0, 1) with 2^-52 granularity.
        // `from_bits` avoids lossy integer-to-float casts entirely.
        let word = self.next_word()?;
        Ok(f64::from_bits(word_to_unit_f64_bits(word)) - 1.0)
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed reference vectors"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    /// Reference vectors computed from the canonical `SplitMix64`
    /// reference implementation (state 0, successive outputs).
    const REFERENCE_WORDS: [u64; 4] = [
        0xE220_A839_7B1D_CDAF,
        0x6E78_9E6A_A1B9_65F4,
        0x06C4_5D18_8009_454F,
        0xF88B_B8A8_724C_81EC,
    ];

    #[test]
    fn known_answer_words_from_state_zero() -> Result<(), McError> {
        let mut rng = SplitMix64::from_state(0);
        for expected in REFERENCE_WORDS {
            assert_eq!(rng.next_word()?, expected);
        }
        Ok(())
    }

    #[test]
    fn next_f64_stays_in_unit_interval() -> Result<(), McError> {
        let mut rng = SplitMix64::from_state(42);
        for _ in 0..1_000 {
            let x = rng.next_f64()?;
            assert!((0.0..1.0).contains(&x));
        }
        Ok(())
    }

    #[test]
    fn next_f64_first_value_matches_reference() -> Result<(), McError> {
        // Independent check of the from_bits construction: the first
        // word from state 0 maps to this exact binary64 value.
        let mut rng = SplitMix64::from_state(0);
        let x = rng.next_f64()?;
        let expected = 0.883_310_808_213_642_5_f64;
        assert!((x - expected).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn allocated_range_matches_canonical_offset() -> Result<(), McError> {
        let seed = 0x5EED_1234;
        let allocator = StreamAllocator::new(4, 2)?;
        let range = allocator.allocate(0, 1)?;
        assert_eq!(range.base(), 4);
        let mut ranged = SplitMix64::from_range(seed, &range)?;
        let mut canonical = SplitMix64::from_state(seed);
        for _ in 0..range.base() {
            canonical.next_word()?;
        }
        for _ in 0..range.stride() {
            assert_eq!(ranged.next_word()?, canonical.next_word()?);
        }
        Ok(())
    }

    #[test]
    fn same_logical_range_replays_bitwise() -> Result<(), McError> {
        let allocator = StreamAllocator::new(16, 8)?;
        let range = allocator.allocate(3, 7)?;
        let mut first = SplitMix64::from_range(99, &range)?;
        let mut second = SplitMix64::from_range(99, &range)?;
        assert_eq!(first, second);
        for _ in 0..16 {
            assert_eq!(first.next_word()?, second.next_word()?);
        }
        Ok(())
    }

    #[test]
    fn disjoint_ranges_have_disjoint_words() -> Result<(), McError> {
        let allocator = StreamAllocator::new(4, 2)?;
        let first_range = allocator.allocate(0, 0)?;
        let second_range = allocator.allocate(0, 1)?;
        let mut first = SplitMix64::from_range(7, &first_range)?;
        let mut second = SplitMix64::from_range(7, &second_range)?;
        let mut first_words = Vec::new();
        let mut second_words = Vec::new();
        for _ in 0..4 {
            first_words.push(first.next_word()?);
            second_words.push(second.next_word()?);
        }
        for word in &first_words {
            assert!(!second_words.contains(word));
        }
        Ok(())
    }

    #[test]
    fn bounded_stream_exhaustion_is_an_error() -> Result<(), McError> {
        let allocator = StreamAllocator::new(2, 1)?;
        let range = allocator.allocate(0, 0)?;
        let mut rng = SplitMix64::from_range(0, &range)?;
        rng.next_word()?;
        rng.next_word()?;
        assert!(rng.next_word().is_err());
        assert_eq!(rng.counter(), 2);
        assert!(rng.next_f64().is_err());
        assert_eq!(rng.counter(), 2);
        Ok(())
    }

    #[test]
    fn allocator_validates_layout_and_indices() -> Result<(), McError> {
        assert!(StreamAllocator::new(0, 1).is_err());
        assert!(StreamAllocator::new(1, 0).is_err());
        let allocator = StreamAllocator::new(16, 8)?;
        assert!(allocator.allocate(0, 8).is_err());
        let first = allocator.allocate(3, 7)?;
        let second = allocator.allocate(4, 0)?;
        assert_eq!(first.batch(), 3);
        assert_eq!(first.history(), 7);
        assert_eq!(second.base(), first.base() + 16);
        Ok(())
    }

    #[test]
    fn allocator_overflow_errors() -> Result<(), McError> {
        let allocator = StreamAllocator::new(16, 1)?;
        assert!(allocator.allocate(u64::MAX, 0).is_err());
        let huge = StreamAllocator::new(u64::MAX, 1)?;
        assert!(huge.allocate(1, 0).is_err());
        Ok(())
    }
}
