// SPDX-License-Identifier: MIT

//! # Estimators — track-length, collision, and surface-current tallies
//!
//! Deterministic, auto-registering [`TallyStore`] keyed by [`TallyKey`]
//! (`(TallyId, EstimatorKind)`), keeping track-length, collision, and
//! surface-current accumulators strictly separated.
//!
//! ## Statistical caveat (see `doc/TCB-BOUNDARIES.md`)
//!
//! Unbiasedness is proved in expectation over the probability space, not as a
//! finite-sample convergence guarantee. [`Score`] tracks raw contribution sums
//! plus Welford event diagnostics; physical uncertainty must come from
//! per-batch statistics in `atome-mc-transport::tally`.
//!
//! ## Verification
//!
//! - Rocq `L1_MC_Estimators.v`: track-length and collision unbiasedness and
//!   surface-current consistency (`Qed.`, zero `Admitted`).
//! - Creusot: `TallyStore` invariant, `register`, `score`, `score_mut`, and
//!   `TallyKey::new` postconditions proved.
//! - Guarded inputs: `xs_total <= 0` (collision) and non-positive/non-finite
//!   weights (surface current) score nothing and never divide by zero.
//!
//! ```
//! use atome_mc_kernel::estimator::{
//!     Estimator, EstimatorKind, TallyId, TallyKey, TallyStore,
//! };
//! use atome_mc_kernel::geometry::Sense;
//!
//! let mut store = TallyStore::default();
//! let id = TallyId { cell: 0, reaction: 102, energy_bin: 0 };
//! store.track_length(&id, 1.0, 2.0, 0.5);
//! store.collision(&id, 1.0, 0.25, 0.5);
//! store.surface_current(&id, 1.0, Sense::Positive);
//!
//! let tl = TallyKey::new(id.clone(), EstimatorKind::TrackLength);
//! let col = TallyKey::new(id, EstimatorKind::Collision);
//! assert!((store.score(&tl).map_or(0.0, |s| s.value) - 1.0).abs() < 1e-12);
//! assert!((store.score(&col).map_or(0.0, |s| s.value) - 0.5).abs() < 1e-12);
//! ```
//!
//! Linear key lookup avoids `HashMap` inside the Creusot boundary and preserves
//! deterministic registration order across CPU and GPU replay.

use crate::count_to_f64;
use crate::geometry::Sense;
#[cfg(creusot)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::ensures;
#[cfg(creusot)]
use creusot_std::prelude::{DeepModel as _, Int, Invariant, invariant, logic, requires};
#[cfg(creusot)]
use creusot_std::std::ops::FnExt as _;

// - logic specifications section                                                     - //

/// Proves track-length contribution `weight * path * xs >= 0` for non-negative inputs.
#[cfg(creusot)]
#[logic]
#[requires(weight >= Real::zero() && path >= Real::zero() && xs >= Real::zero())]
#[ensures(weight * path * xs >= Real::zero())]
pub fn track_length_nonneg_real(weight: Real, path: Real, xs: Real) {
    let _ = (weight, path, xs);
}

/// Proves collision estimator `weight * xs_r / xs_t` lies in `[0, weight]` when
/// `0 <= xs_r <= xs_t` and `xs_t > 0`, `weight >= 0`.
#[cfg(creusot)]
#[logic]
#[requires(weight >= Real::zero() && xs_t > Real::zero()
    && Real::zero() <= xs_r && xs_r <= xs_t)]
#[ensures(Real::zero() <= weight * xs_r / xs_t && weight * xs_r / xs_t <= weight)]
pub fn collision_bounded_real(weight: Real, xs_r: Real, xs_t: Real) {
    let _ = (weight, xs_r, xs_t);
}

/// Proves Welford sample variance of the mean `m2 / (n * (n - 1)) >= 0` for
/// `m2 >= 0`, `n >= 2`.
#[cfg(creusot)]
#[logic]
#[requires(m2 >= Real::zero() && n >= Real::from_int(2))]
#[ensures(m2 / (n * (n - Real::one())) >= Real::zero())]
pub fn welford_variance_nonneg_real(m2: Real, n: Real) {
    let _ = (m2, n);
}

/// Signed crossing multiplier (`+1` for [`Sense::Positive`],
/// `-1` for [`Sense::Negative`]).
#[inline]
#[ensures(match sense {
    Sense::Positive => result@ == 1,
    Sense::Negative => result@ == -1,
})]
#[must_use]
pub fn surface_current_sign(sense: Sense) -> i8 {
    match sense {
        Sense::Positive => 1,
        Sense::Negative => -1,
    }
}

// - key and score types section                                                      - //

/// Tally identifier: cell × reaction × energy bin.
#[cfg_attr(
    creusot,
    derive(
        creusot_std::prelude::DeepModel,
        creusot_std::prelude::Clone,
        creusot_std::prelude::PartialEq,
        creusot_std::std::cmp::Eq
    )
)]
#[derive(Debug)]
#[cfg_attr(not(creusot), derive(Clone, PartialEq, Eq, Hash))]
pub struct TallyId {
    /// Cell index.
    pub cell: u32,
    /// Reaction channel (ENDF MT number).
    pub reaction: u32,
    /// Energy bin index.
    pub energy_bin: u32,
}

/// Estimator kinds (unbiasedness proved in Rocq `L1_MC_Estimators.v`).
#[cfg_attr(
    creusot,
    derive(
        creusot_std::prelude::DeepModel,
        creusot_std::prelude::Clone,
        creusot_std::prelude::PartialEq,
        creusot_std::std::cmp::Eq
    )
)]
#[derive(Debug, Copy)]
#[cfg_attr(not(creusot), derive(Clone, PartialEq, Eq, Hash))]
pub enum EstimatorKind {
    /// Track-length estimator.
    TrackLength,
    /// Collision estimator.
    Collision,
    /// Surface-crossing current estimator.
    SurfaceCurrent,
}

/// Complete score key: estimator kind and tally identifier.
///
/// Track-length and collision scores for the same [`TallyId`] are
/// distinct physical estimators and must never share an accumulator.
#[cfg_attr(
    creusot,
    derive(
        creusot_std::prelude::DeepModel,
        creusot_std::prelude::Clone,
        creusot_std::prelude::PartialEq,
        creusot_std::std::cmp::Eq
    )
)]
#[derive(Debug)]
#[cfg_attr(not(creusot), derive(Clone, PartialEq, Eq, Hash))]
pub struct TallyKey {
    /// Tally identifier.
    pub id: TallyId,
    /// Estimator kind.
    pub kind: EstimatorKind,
}

impl TallyKey {
    /// Creates a complete score key.
    #[inline]
    #[ensures(result.id == id && result.kind == kind)]
    #[must_use]
    pub fn new(id: TallyId, kind: EstimatorKind) -> Self {
        Self { id, kind }
    }
}

/// Raw score sum and stable event-diagnostics accumulation.
///
/// `value` is the unnormalized sum used by the transport layer to form
/// one score per history and batch. `events` counts scoring
/// **contributions**, not histories: one history with many track
/// segments increments it many times. Use transport batch statistics for
/// physical uncertainty.
#[cfg_attr(not(creusot), derive(Debug, Clone, Default, PartialEq))]
#[cfg_attr(
    creusot,
    derive(std::fmt::Debug, std::clone::Clone, std::default::Default)
)]
pub struct Score {
    /// Accumulated raw score value.
    pub value: f64,
    /// Number of scoring contributions (saturating).
    pub events: u64,
    /// Welford running mean over contributions.
    mean: f64,
    /// Welford sum of squared deviations over contributions.
    m2: f64,
}

// - traits section                                                                   - //

/// Estimator contributions and event-level diagnostics.
pub trait Estimator {
    /// Track-length contribution: `weight * path_length * xs`.
    fn track_length(&mut self, id: &TallyId, weight: f64, path: f64, xs: f64);

    /// Collision contribution: `weight * xs_reaction / xs_total`.
    fn collision(&mut self, id: &TallyId, weight: f64, xs_reaction: f64, xs_total: f64);

    /// Surface-current contribution: net weighted crossing, `+weight`
    /// when the particle ends on the [`Sense::Positive`] side of the
    /// crossed surface and `-weight` for [`Sense::Negative`].
    ///
    /// Non-finite or non-positive weights score nothing (fail-closed
    /// guard, matching the collision estimator's zero-total guard).
    /// For [`EstimatorKind::SurfaceCurrent`] tallies the transport
    /// layer carries the crossed surface arena index in
    /// [`TallyId::reaction`] (MVP convention).
    #[cfg(not(creusot))]
    fn surface_current(&mut self, id: &TallyId, weight: f64, sense: Sense);

    /// Event statistics `(mean, relative_error)` for a complete key.
    ///
    /// These statistics treat contributions as independent and are only
    /// diagnostics. They are not per-history or per-batch statistics.
    #[cfg(not(creusot))]
    fn event_statistics(&self, key: &TallyKey) -> Option<(f64, f64)>;
}

// - tally store implementation section                                               - //

/// Tally accumulator (impl target for [`Estimator`], MVP).
///
/// Keys and scores are parallel vectors in registration order. Linear
/// key lookup avoids `HashMap` in the Creusot boundary and keeps replay
/// order explicit; indexed lookup can be added without changing keys.
///
/// # Examples
///
/// ```
/// use atome_mc_kernel::estimator::{
///     Estimator, EstimatorKind, TallyId, TallyKey, TallyStore,
/// };
/// use atome_mc_kernel::geometry::Sense;
///
/// let mut store = TallyStore::with_capacity(3);
/// let id = TallyId { cell: 0, reaction: 102, energy_bin: 0 };
/// store.track_length(&id, 1.0, 2.0, 0.5);
/// store.collision(&id, 1.0, 0.2, 0.5);
/// store.surface_current(&id, 1.0, Sense::Positive);
///
/// let key = TallyKey::new(id, EstimatorKind::TrackLength);
/// assert_eq!(store.score(&key).map(|s| s.events), Some(1));
/// assert_eq!(store.scores().len(), 3);
/// ```
#[cfg_attr(not(creusot), derive(Debug, Clone, Default))]
#[cfg_attr(
    creusot,
    derive(std::fmt::Debug, std::clone::Clone, std::default::Default)
)]
pub struct TallyStore {
    /// Complete keys in registration order.
    keys: Vec<TallyKey>,
    /// Scores parallel to `keys`.
    scores: Vec<Score>,
}

#[cfg(creusot)]
impl Invariant for TallyStore {
    #[logic(open(self))]
    fn invariant(self) -> bool {
        pearlite! {
            self.keys@.len() == self.scores@.len()
                && (forall<i: Int, j: Int> 0 <= i && i < j && j < self.keys@.len()
                    ==> self.keys@[i].deep_model() != self.keys@[j].deep_model())
        }
    }
}

impl TallyStore {
    /// Creates an empty tally store pre-allocated for `capacity` keys.
    #[inline]
    #[ensures(result.keys@.len() == 0 && result.scores@.len() == 0)]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            keys: Vec::with_capacity(capacity),
            scores: Vec::with_capacity(capacity),
        }
    }

    /// Registers a complete key (idempotent), returning its score index.
    #[inline]
    #[ensures(result@ < (^self).scores@.len())]
    #[ensures((^self).keys@.len() == (^self).scores@.len())]
    #[ensures((^self).scores@.len() >= self.scores@.len())]
    #[ensures((^self).scores@.len() <= self.scores@.len() + 1)]
    #[ensures((^self).keys@[result@].deep_model() == key.deep_model())]
    #[ensures(forall<i: Int> 0 <= i && i < self.keys@.len()
        ==> (^self).keys@[i] == self.keys@[i])]
    #[must_use]
    pub fn register(&mut self, key: &TallyKey) -> usize {
        let mut index = 0_usize;
        #[invariant(index@ <= self.keys@.len())]
        #[invariant(forall<i: Int> 0 <= i && i < index@
            ==> self.keys@[i].deep_model() != key.deep_model())]
        #[variant(self.keys@.len() - index@)]
        while index < self.keys.len() {
            if let Some(candidate) = self.keys.get(index)
                && candidate == key
            {
                return index;
            }
            index += 1;
        }
        let index = self.scores.len();
        self.keys.push(key.clone());
        self.scores.push(Score::default());
        index
    }

    /// Scores in registration order.
    #[inline]
    #[ensures(result@ == self.scores@)]
    #[must_use]
    pub fn scores(&self) -> &[Score] {
        &self.scores
    }

    /// Mutable score access, auto-registering unknown keys.
    #[inline]
    #[allow(
        clippy::indexing_slicing,
        reason = "Creusot proves register returns index < self.scores.len()"
    )]
    #[ensures((^self).scores@.len() >= self.scores@.len())]
    fn score_mut(&mut self, key: &TallyKey) -> &mut Score {
        let index = self.register(key);
        // `register` maintains equal key/score lengths and returns a
        // freshly pushed or existing valid index.
        &mut self.scores[index]
    }

    /// Immutable score access for a registered key.
    #[inline]
    #[ensures(match result {
        Some(s) => exists<i: Int> 0 <= i && i < self.keys@.len()
            && self.keys@[i].deep_model() == key.deep_model()
            && *s == self.scores@[i],
        None => forall<i: Int> 0 <= i && i < self.keys@.len()
            ==> self.keys@[i].deep_model() != key.deep_model(),
    })]
    #[must_use]
    pub fn score(&self, key: &TallyKey) -> Option<&Score> {
        let mut index = 0_usize;
        #[invariant(index@ <= self.keys@.len())]
        #[invariant(forall<i: Int> 0 <= i && i < index@
            ==> self.keys@[i].deep_model() != key.deep_model())]
        #[variant(self.keys@.len() - index@)]
        while index < self.keys.len() {
            if let Some(candidate) = self.keys.get(index)
                && candidate == key
            {
                return self.scores.get(index);
            }
            index += 1;
        }
        None
    }
}

impl Score {
    /// Adds one contribution with Welford event diagnostics.
    #[inline]
    #[ensures((^self).events@ == if self.events@ < u64::MAX@ {
        self.events@ + 1
    } else {
        u64::MAX@
    })]
    fn accumulate(&mut self, contribution: f64) {
        self.value += contribution;
        self.events = self.events.saturating_add(1);
        let n = count_to_f64(self.events);
        let delta = contribution - self.mean;
        self.mean += delta / n;
        let delta_after = contribution - self.mean;
        self.m2 += delta * delta_after;
    }
}

impl Estimator for TallyStore {
    #[inline]
    #[ensures((^self).scores@.len() >= self.scores@.len())]
    fn track_length(&mut self, id: &TallyId, weight: f64, path: f64, xs: f64) {
        let contribution = weight * path * xs;
        let key = TallyKey::new(id.clone(), EstimatorKind::TrackLength);
        self.score_mut(&key).accumulate(contribution);
    }

    #[inline]
    #[ensures((^self).scores@.len() >= self.scores@.len())]
    fn collision(&mut self, id: &TallyId, weight: f64, xs_reaction: f64, xs_total: f64) {
        // Guard: no contribution when the total cross-section is
        // non-positive (void cell) — avoids a division by zero.
        if xs_total <= 0.0 {
            return;
        }
        let contribution = weight * xs_reaction / xs_total;
        let key = TallyKey::new(id.clone(), EstimatorKind::Collision);
        self.score_mut(&key).accumulate(contribution);
    }

    #[cfg(not(creusot))]
    #[inline]
    fn surface_current(&mut self, id: &TallyId, weight: f64, sense: Sense) {
        if !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let contribution = f64::from(surface_current_sign(sense)) * weight;
        let key = TallyKey::new(id.clone(), EstimatorKind::SurfaceCurrent);
        self.score_mut(&key).accumulate(contribution);
    }

    #[cfg(not(creusot))]
    fn event_statistics(&self, key: &TallyKey) -> Option<(f64, f64)> {
        let score = self.score(key)?;
        if score.events < 2 {
            return None;
        }
        let n = count_to_f64(score.events);
        let mean = score.mean;
        // Welford's M2 avoids the cancellation in sum_sq - n * mean^2.
        let var_mean = score.m2.max(0.0) / (n * (n - 1.0));
        if mean.abs() < 1e-300 {
            return Some((mean, f64::INFINITY));
        }
        let rel_err = var_mean.sqrt() / mean.abs();
        Some((mean, rel_err))
    }
}

// - tests section                                                                    - //

#[allow(
    clippy::indexing_slicing,
    reason = "unit tests index fixed fixtures and registered tally scores"
)]
#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn id(reaction: u32) -> TallyId {
        TallyId {
            cell: 0,
            reaction,
            energy_bin: 0,
        }
    }

    fn key(reaction: u32, kind: EstimatorKind) -> TallyKey {
        TallyKey::new(id(reaction), kind)
    }

    #[test]
    fn track_length_accumulates_and_event_statistics() {
        let mut store = TallyStore::default();
        store.track_length(&id(1), 1.0, 2.0, 0.5); // contribution 1.0
        store.track_length(&id(1), 1.0, 4.0, 0.5); // contribution 2.0
        let tally_key = key(1, EstimatorKind::TrackLength);
        let (mean, rel_err) = store
            .event_statistics(&tally_key)
            .unwrap_or((f64::NAN, f64::NAN));
        assert!(approx(mean, 1.5));
        assert!(rel_err > 0.0);
        let (value, events) = store
            .score(&tally_key)
            .map_or((f64::NAN, 0), |score| (score.value, score.events));
        assert!(approx(value, 3.0));
        assert_eq!(events, 2);
    }

    #[test]
    fn collision_guard_and_auto_register() {
        let mut store = TallyStore::default();
        let tally_key = key(102, EstimatorKind::Collision);
        // xs_total = 0: guarded, nothing registered, no statistics.
        store.collision(&id(102), 1.0, 0.2, 0.0);
        assert!(store.event_statistics(&tally_key).is_none());
        // Valid collisions auto-register the tally.
        store.collision(&id(102), 1.0, 0.2, 0.5); // contribution 0.4
        store.collision(&id(102), 1.0, 0.2, 0.5);
        let (mean, _) = store
            .event_statistics(&tally_key)
            .unwrap_or((f64::NAN, f64::NAN));
        assert!(approx(mean, 0.4));
    }

    #[test]
    fn register_is_idempotent_per_estimator_kind() {
        let mut store = TallyStore::default();
        let track = key(1, EstimatorKind::TrackLength);
        let collision = key(1, EstimatorKind::Collision);
        let first = store.register(&track);
        let second = store.register(&track);
        let other = store.register(&collision);
        assert_eq!(first, second);
        assert_ne!(first, other);
        assert_eq!(store.scores().len(), 2);
        assert!(store.event_statistics(&track).is_none());
    }

    #[test]
    fn event_variance_avoids_catastrophic_cancellation() {
        let mut store = TallyStore::default();
        for contribution in [1e12 + 2.0, 1e12 + 4.0, 1e12 + 6.0] {
            store
                .score_mut(&key(1, EstimatorKind::TrackLength))
                .accumulate(contribution);
        }
        let (_, rel_err) = store
            .event_statistics(&key(1, EstimatorKind::TrackLength))
            .unwrap_or((f64::NAN, f64::NAN));
        let mean = 1e12 + 4.0;
        let sigma_of_mean = mean * rel_err;
        assert!(approx(sigma_of_mean, (4.0_f64 / 3.0).sqrt()));
    }

    #[test]
    fn surface_current_nets_signed_crossings() {
        let mut store = TallyStore::default();
        let current_key = key(1, EstimatorKind::SurfaceCurrent);
        store.surface_current(&id(1), 1.0, Sense::Positive);
        store.surface_current(&id(1), 1.0, Sense::Negative);
        store.surface_current(&id(1), 2.0, Sense::Positive);
        let (value, events) = store
            .score(&current_key)
            .map_or((f64::NAN, 0), |score| (score.value, score.events));
        // +1 -1 +2 = +2 net current over three crossing events.
        assert!(approx(value, 2.0));
        assert_eq!(events, 3);
        // The current accumulator is distinct from other estimator
        // kinds on the same TallyId.
        assert!(store.score(&key(1, EstimatorKind::TrackLength)).is_none());
        assert!(store.score(&key(1, EstimatorKind::Collision)).is_none());
    }

    #[test]
    fn surface_current_guards_invalid_weights() {
        let mut store = TallyStore::default();
        let current_key = key(1, EstimatorKind::SurfaceCurrent);
        for weight in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            store.surface_current(&id(1), weight, Sense::Positive);
        }
        // Nothing was registered: every guarded contribution scored
        // nothing and auto-registration never fired.
        assert!(store.score(&current_key).is_none());
        assert!(store.event_statistics(&current_key).is_none());
    }
}
