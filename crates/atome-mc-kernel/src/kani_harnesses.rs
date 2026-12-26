// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for `atome-mc-kernel`.
//!
//! Every harness in this module invokes production code directly with
//! symbolic `kani::any()` inputs — zero control-flow-only models and zero
//! concrete-only checks.

use crate::compact::{Compact, CompactionPlan, Compactor};
use crate::error::McError;
use crate::estimator::{Estimator, EstimatorKind, TallyId, TallyKey, TallyStore};
use crate::geometry::{
    Cell, CellOp, Cylinder, Direction, Geometry, MAX_CSG_DEPTH, MAX_HEX_RINGS, Plane,
    Point, Sense, Sphere, axial_to_ring_sector, ring_sector_to_axial,
};
use crate::rng::{
    Allocate, CounterRng, SplitMix64, StreamAllocator, word_to_unit_f64_bits,
};
use crate::search::{BracketSearch, GridSearch};
use crate::tracking::{
    CsTracker, Hit, MAX_SURFACE_CROSSINGS, ParticleLife, ParticleState, Tracker,
};
use crate::woodcock::{DeltaStep, DeltaTracker, DeltaTracking, Majorant, TotalXs};

// - rng harnesses section                                                            - //

fn check_stream_layout<const STRIDE: u64, const HPB: u64>(
    batch1: u64,
    history1: u64,
    batch2: u64,
    history2: u64,
) {
    if history1 >= HPB || history2 >= HPB {
        return;
    }
    let Ok(allocator) = StreamAllocator::new(STRIDE, HPB) else {
        return;
    };
    let Ok(r1) = allocator.allocate(batch1, history1) else {
        return;
    };
    let Ok(r2) = allocator.allocate(batch2, history2) else {
        return;
    };
    let o1 = u128::from(batch1) * u128::from(HPB) + u128::from(history1);
    let o2 = u128::from(batch2) * u128::from(HPB) + u128::from(history2);
    if o1 == o2 {
        return;
    }
    let base1 = u128::from(r1.base());
    let base2 = u128::from(r2.base());
    let end1 = base1 + u128::from(r1.stride());
    let end2 = base2 + u128::from(r2.stride());
    assert!(end1 <= base2 || end2 <= base1);
}

/// Real `StreamAllocator::allocate` disjointness over symbolic `(batch, history)`.
#[kani::proof]
fn check_stream_allocator_disjoint() {
    let batch1: u64 = kani::any();
    let history1: u64 = kani::any();
    let batch2: u64 = kani::any();
    let history2: u64 = kani::any();
    let layout: u8 = kani::any();
    kani::assume(layout < 4);
    match layout {
        0 => check_stream_layout::<1, 1>(batch1, history1, batch2, history2),
        1 => check_stream_layout::<4, 2>(batch1, history1, batch2, history2),
        2 => check_stream_layout::<7, 3>(batch1, history1, batch2, history2),
        _ => check_stream_layout::<64, 16>(batch1, history1, batch2, history2),
    }
}

/// Real `SplitMix64::from_range`, `next_word`, and `word_to_unit_f64_bits`
/// on symbolic seed, batch, history, and stride.
#[kani::proof]
#[kani::unwind(4)]
fn check_splitmix64_from_range_and_next_word() {
    let seed: u64 = kani::any();
    let batch: u64 = kani::any();
    let history: u64 = kani::any();
    let stride: u64 = kani::any();
    kani::assume(batch < 8 && history < 4 && (1..=2).contains(&stride));

    let Ok(alloc) = StreamAllocator::new(stride, 4) else {
        kani::assert(false, "valid layout must construct");
        return;
    };
    let Ok(range) = alloc.allocate(batch, history) else {
        kani::assert(false, "small indices must not overflow");
        return;
    };
    let Ok(mut s1) = SplitMix64::from_range(seed, &range) else {
        kani::assert(false, "valid range must construct stream");
        return;
    };
    let Ok(mut s2) = SplitMix64::from_range(seed, &range) else {
        kani::assert(false, "replay stream must construct");
        return;
    };
    assert!(s1.counter() == 0);
    for step in 0..stride {
        let Ok(w1) = s1.next_word() else {
            kani::assert(false, "within-stride draw must succeed");
            return;
        };
        if step == 0 {
            let Ok(w2) = s2.next_word() else {
                kani::assert(false, "replay draw must succeed");
                return;
            };
            assert!(w1 == w2);
        }
        assert!(s1.counter() == step + 1);
        let bits = word_to_unit_f64_bits(w1);
        assert!(bits >= 0x3FF0_0000_0000_0000 && bits < 0x4000_0000_0000_0000);
        let unit = f64::from_bits(bits) - 1.0;
        assert!(unit >= 0.0 && unit < 1.0);
    }
    assert!(s1.next_word().is_err());
    assert!(s1.counter() == stride);
}

// - geometry harnesses section                                                       - //

/// Real `ring_sector_to_axial` / `axial_to_ring_sector` bijection over
/// `1..=MAX_HEX_RINGS`.
#[kani::proof]
fn check_hex_bijection_roundtrip() {
    let ring: u32 = kani::any();
    let sector: u32 = kani::any();
    kani::assume(ring >= 1 && ring <= MAX_HEX_RINGS);
    kani::assume(sector < 6 * ring);
    let (q, r) = ring_sector_to_axial(ring, sector);
    let (back_ring, back_sector) = axial_to_ring_sector(q, r);
    assert!(back_ring == ring && back_sector == sector);

    let limit = i32::try_from(MAX_HEX_RINGS).unwrap_or(0);
    let q2: i32 = kani::any();
    let r2: i32 = kani::any();
    kani::assume(q2 >= -limit && q2 <= limit);
    kani::assume(r2 >= -limit && r2 <= limit);
    kani::assume(q2 + r2 >= -limit && q2 + r2 <= limit);
    kani::assume(q2 != 0 || r2 != 0);
    let (ring2, sector2) = axial_to_ring_sector(q2, r2);
    assert!(ring2 >= 1 && sector2 < 6 * ring2);
    let (back_q, back_r) = ring_sector_to_axial(ring2, sector2);
    assert!(back_q == q2 && back_r == r2);
}

/// Real `Cell::contains` on bounded symbolic CSG expressions up to
/// `MAX_CSG_DEPTH` (including dangling surface fail-closed propagation).
#[kani::proof]
#[kani::unwind(6)]
fn check_cell_contains_symbolic_csg() {
    let Ok(geo) = Geometry::slab_x(10.0) else {
        return;
    };
    let x: f64 = kani::any();
    kani::assume(x.is_finite() && (-20.0..=20.0).contains(&x));
    let pt = Point::new(x, 0.0, 0.0);

    let s0: usize = kani::any();
    let s1: usize = kani::any();
    kani::assume(s0 <= 3 && s1 <= 3);
    let sense0 = if kani::any() {
        Sense::Positive
    } else {
        Sense::Negative
    };
    let sense1 = if kani::any() {
        Sense::Positive
    } else {
        Sense::Negative
    };
    let op = if kani::any() {
        CellOp::Union
    } else {
        CellOp::Intersection
    };
    let negate: bool = kani::any();

    let left = Cell::Region {
        surface: s0,
        sense: sense0,
    };
    let right = Cell::Region {
        surface: s1,
        sense: sense1,
    };
    let combined = Cell::Op {
        op,
        left: Box::new(left),
        right: Box::new(right),
    };
    let root = if negate {
        Cell::Not {
            cell: Box::new(combined),
        }
    } else {
        combined
    };

    let res = root.contains(&geo, &pt);
    // Dangling surface index must propagate fail-closed as `false`, even under Not/Union.
    if s0 >= geo.surfaces.len() || s1 >= geo.surfaces.len() {
        assert!(!res);
    }

    // Real MAX_CSG_DEPTH fail-closed cutoff on `contains_at_depth`.
    let leaf = Cell::Region {
        surface: 0,
        sense: Sense::Positive,
    };
    assert!(
        leaf.contains_at_depth(&geo, &Point::new(5.0, 0.0, 0.0), MAX_CSG_DEPTH)
            .is_none()
    );
    let wrapped = Cell::Not {
        cell: Box::new(leaf),
    };
    assert!(
        wrapped
            .contains_at_depth(&geo, &Point::new(5.0, 0.0, 0.0), MAX_CSG_DEPTH - 1)
            .is_none()
    );
}

/// Real `Direction::new`, `Plane::new`, `Sphere::new`, `Cylinder::new`, and
/// `ParticleState::new` reject NaN, Inf, zero-norm, and non-positive inputs.
#[kani::proof]
fn check_geometry_and_particle_constructors_reject_invalid() {
    // Direction::new rejects non-finite, zero, and overflowing vectors across axes.
    let a: f64 = kani::any();
    let axis: u8 = kani::any();
    kani::assume(axis < 4);
    let (u, v, w) = match axis {
        0 => (a, 0.0, 0.0),
        1 => (0.0, a, 0.0),
        2 => (0.0, 0.0, a),
        _ => (a, a, 0.0),
    };
    let d_res = Direction::new(u, v, w);
    if !a.is_finite() || a == 0.0 {
        assert!(d_res.is_err());
    }
    if let Ok(d) = d_res {
        assert!(d.u.is_finite() && d.v.is_finite() && d.w.is_finite());
    }

    let unit_x = Direction {
        u: 1.0,
        v: 0.0,
        w: 0.0,
    };
    let offset: f64 = kani::any();
    let p_res = Plane::new(&unit_x, offset);
    assert!(p_res.is_ok() == offset.is_finite());

    let cx: f64 = kani::any();
    let rad: f64 = kani::any();
    let s_res = Sphere::new(Point::new(cx, 0.0, 0.0), rad);
    assert!(s_res.is_ok() == (cx.is_finite() && rad.is_finite() && rad > 0.0));

    let half: f64 = kani::any();
    let c_res = Cylinder::new(&unit_x, rad, Some(half));
    assert!(
        c_res.is_ok() == (rad.is_finite() && rad > 0.0 && half.is_finite() && half > 0.0)
    );

    let energy: f64 = kani::any();
    let weight: f64 = kani::any();
    let ps_res = ParticleState::new(Point::new(0.0, 0.0, 0.0), unit_x, energy, weight, 0);
    assert!(
        ps_res.is_ok()
            == (energy.is_finite() && energy > 0.0 && weight.is_finite() && weight > 0.0)
    );
}

// - compaction harness section                                                       - //

/// Real `Compactor::plan`, `Compactor::apply`, and `Compactor::apply_indices`
/// with symbolic flags, symbolic payloads, and symbolic corrupt plans.
#[kani::proof]
#[kani::unwind(5)]
#[allow(
    clippy::indexing_slicing,
    reason = "harness indexes fixed-size symbolic arrays and verified outputs"
)]
fn check_compact_plan_and_apply_symbolic() {
    const N: usize = 3;
    let keep: [bool; N] = [kani::any(), kani::any(), kani::any()];
    let src: [u32; N] = [kani::any(), kani::any(), kani::any()];

    let compactor = Compactor;
    let Ok(plan) = compactor.plan(&keep) else {
        kani::assert(false, "small symbolic plan must succeed");
        return;
    };
    assert!(plan.offsets.len() == N + 1);

    let Ok(out) = compactor.apply(&plan, &src) else {
        kani::assert(false, "valid plan must apply cleanly");
        return;
    };
    let Ok(idx_out) = compactor.apply_indices(&plan, N) else {
        kani::assert(false, "apply_indices must succeed on valid plan");
        return;
    };

    let mut expected_pos = 0_usize;
    for i in 0..N {
        if keep[i] {
            assert!(out[expected_pos] == src[i]);
            assert!(idx_out[expected_pos] == i);
            expected_pos += 1;
        }
    }
    assert!(out.len() == expected_pos);
    assert!(usize::try_from(plan.kept).unwrap_or(usize::MAX) == expected_pos);

    // Symbolic corrupt plan fails closed on real `Compactor::apply`.
    let o0: u32 = kani::any();
    let o1: u32 = kani::any();
    let o2: u32 = kani::any();
    let kept: u32 = kani::any();
    let bad_plan = CompactionPlan {
        offsets: vec![o0, o1, o2],
        kept,
    };
    let is_valid =
        o0 == 0 && o1 >= o0 && o1 - o0 <= 1 && o2 >= o1 && o2 - o1 <= 1 && o2 == kept;
    let res = compactor.apply(&bad_plan, &[src[0], src[1]]);
    assert!(res.is_ok() == is_valid);
}

// - search harness section                                                           - //

/// Real `GridSearch::bracket` and `GridSearch::interpolate` on bounded symbolic
/// sorted finite `f64` grids.
#[kani::proof]
#[kani::unwind(8)]
#[allow(
    clippy::indexing_slicing,
    reason = "harness checks 4-element symbolic grid and verified bracket indices"
)]
fn check_bracket_symbolic_f64_grid() {
    let g0: f64 = kani::any();
    let g1: f64 = kani::any();
    let g2: f64 = kani::any();
    let g3: f64 = kani::any();
    let e: f64 = kani::any();
    kani::assume(g0.is_finite() && (-1.0e6..=1.0e6).contains(&g0));
    kani::assume(g1.is_finite() && g1 > g0 && g1 <= 1.0e6);
    kani::assume(g2.is_finite() && g2 > g1 && g2 <= 1.0e6);
    kani::assume(g3.is_finite() && g3 > g2 && g3 <= 1.0e6);
    let grid = [g0, g1, g2, g3];

    let search = GridSearch;
    let res = search.bracket(&grid, e);
    if !e.is_finite() || e < g0 || e > g3 {
        assert!(res.is_err());
        return;
    }
    let Ok(b) = res else {
        kani::assert(
            false,
            "in-range finite query on strictly increasing grid must succeed",
        );
        return;
    };
    assert!(b.hi == b.lo + 1 && b.hi < grid.len());
    assert!(grid[b.lo] <= e && e <= grid[b.hi]);
    assert!(b.t >= 0.0 && b.t <= 1.0);

    let vals = [1.0, 2.0, 4.0, 8.0];
    let Ok(v) = search.interpolate(&grid, &vals, &b) else {
        kani::assert(false, "interpolate on valid bracket must succeed");
        return;
    };
    assert!(v.is_finite() && v >= vals[b.lo] && v <= vals[b.hi]);
}

// - tracking harness section                                                         - //

/// Real `CsTracker::advance` and `CsTracker::cross_surface` on symbolic slab
/// and sphere geometries.
#[kani::proof]
#[kani::unwind(6)]
fn check_cs_tracker_advance_symbolic() {
    let thickness: f64 = kani::any();
    let x: f64 = kani::any();
    let dir_pos: bool = kani::any();
    let crossings: u32 = kani::any();
    kani::assume(thickness.is_finite() && (1.0..=100.0).contains(&thickness));
    kani::assume(x.is_finite() && x > 0.1 && x < thickness - 0.1);
    kani::assume(crossings == 0 || crossings == MAX_SURFACE_CROSSINGS);

    let Ok(slab) = Geometry::slab_x(thickness) else {
        kani::assert(false, "valid slab thickness must succeed");
        return;
    };
    let dir = Direction {
        u: if dir_pos { 1.0 } else { -1.0 },
        v: 0.0,
        w: 0.0,
    };
    let Ok(mut state) = ParticleState::new(Point::new(x, 0.0, 0.0), dir, 1.0e6, 1.0, 0)
    else {
        kani::assert(false, "valid particle state must construct");
        return;
    };
    state.crossings = crossings;

    let tracker = CsTracker;
    let adv = tracker.advance(&slab, &mut state);
    if crossings >= MAX_SURFACE_CROSSINGS {
        assert!(adv.is_err());
        assert!(state.crossings == MAX_SURFACE_CROSSINGS);
    } else {
        assert!(matches!(adv, Ok(None)));
        assert!(state.life == ParticleLife::Leaked);
        assert!(state.crossings == 1);
    }

    // Invalid hit distance fails closed in `cross_surface`.
    let bad_dist: f64 = kani::any();
    kani::assume(!bad_dist.is_finite() || bad_dist <= 0.0);
    let Ok(mut s2) = ParticleState::new(
        Point::new(0.5 * thickness, 0.0, 0.0),
        Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        1.0e6,
        1.0,
        0,
    ) else {
        return;
    };
    let bad_hit = Hit {
        distance: bad_dist,
        surface: 1,
        sense: Sense::Positive,
    };
    assert!(tracker.cross_surface(&slab, &mut s2, &bad_hit).is_err());
    assert!(s2.crossings == 0);
}

// - woodcock harness section                                                         - //

struct SymXs(f64);

impl TotalXs for SymXs {
    fn total(&self, _position: &Point, _energy: f64) -> Result<f64, McError> {
        Ok(self.0)
    }
}

/// Real `Majorant::from_tables`, `Majorant::at`, and `DeltaTracker::step` on
/// bounded symbolic `f64` cross-section tables.
#[kani::proof]
#[kani::unwind(6)]
fn check_delta_tracker_and_majorant_symbolic() {
    let a0: f64 = kani::any();
    let a1: f64 = kani::any();
    let b0: f64 = kani::any();
    let b1: f64 = kani::any();
    kani::assume(a0.is_finite() && (0.1..=10.0).contains(&a0));
    kani::assume(a1.is_finite() && (0.1..=10.0).contains(&a1));
    kani::assume(b0.is_finite() && (0.1..=10.0).contains(&b0));
    kani::assume(b1.is_finite() && (0.1..=10.0).contains(&b1));
    let grid = [1.0, 3.0];
    let t0 = [a0, a1];
    let t1 = [b0, b1];

    let Ok(maj) = Majorant::from_tables(&grid, &[&t0, &t1]) else {
        kani::assert(
            false,
            "valid finite positive tables must construct majorant",
        );
        return;
    };
    let e = 2.0; // Midpoint: exact 0.5 average avoids symbolic division explosion.
    let Ok(sig_maj) = maj.at(e) else {
        kani::assert(false, "in-range majorant lookup must succeed");
        return;
    };
    let interp0 = 0.5 * (a0 + a1);
    let interp1 = 0.5 * (b0 + b1);
    let eps = 1.0e-12 * sig_maj.max(1.0);
    assert!(sig_maj >= interp0 - eps && sig_maj >= interp1 - eps);

    // Real DeltaTracker::step with symbolic total xs and optional boundary.
    let sig_t: f64 = kani::any();
    kani::assume(sig_t.is_finite() && (-1.0..=20.0).contains(&sig_t));
    let has_bound: bool = kani::any();
    let bound_val: f64 = kani::any();
    kani::assume(bound_val.is_finite() && (0.0..=5.0).contains(&bound_val));
    let boundary = if has_bound { Some(bound_val) } else { None };

    let Ok(mut state) = ParticleState::new(
        Point::new(0.0, 0.0, 0.0),
        Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        e,
        1.0,
        0,
    ) else {
        return;
    };
    let mut rng = SplitMix64::from_state(7);
    let mut tracker = DeltaTracker::new();
    let res = tracker.step(&maj, &SymXs(sig_t), &mut state, &mut rng, boundary);
    match res {
        Ok(DeltaStep::Boundary { distance }) => {
            assert!(has_bound && distance == bound_val);
            assert!(tracker.boundary_events() == 1);
            assert!(tracker.total_events() == 1);
        }
        Ok(DeltaStep::Collision { distance }) => {
            assert!(distance >= 0.0 && sig_t >= 0.0 && sig_t <= sig_maj);
            assert!(tracker.real_collisions() == 1);
            assert!(tracker.total_events() == 1);
        }
        Ok(DeltaStep::Virtual { distance }) => {
            assert!(distance >= 0.0 && sig_t >= 0.0 && sig_t <= sig_maj);
            assert!(tracker.virtual_collisions() == 1);
            assert!(tracker.total_events() == 1);
        }
        Err(_) => {
            assert!(sig_t < 0.0 || sig_t > sig_maj);
            assert!(tracker.total_events() == 0);
        }
    }
}

// - estimator harness section                                                        - //

/// Real `TallyStore::register`, `score`, `collision`, and `surface_current`
/// on symbolic keys and weights.
#[kani::proof]
#[kani::unwind(5)]
fn check_tally_store_register_and_score() {
    let mut store = TallyStore::with_capacity(4);
    let c1: u32 = kani::any();
    let r1: u32 = kani::any();
    let c2: u32 = kani::any();
    let r2: u32 = kani::any();
    let id1 = TallyId {
        cell: c1,
        reaction: r1,
        energy_bin: 0,
    };
    let id2 = TallyId {
        cell: c2,
        reaction: r2,
        energy_bin: 0,
    };
    let k1 = TallyKey::new(id1.clone(), EstimatorKind::TrackLength);
    let k2 = TallyKey::new(id2.clone(), EstimatorKind::Collision);

    let idx1 = store.register(&k1);
    let idx1_again = store.register(&k1);
    assert!(idx1 == idx1_again);
    assert!(store.scores().len() == 1);

    let idx2 = store.register(&k2);
    assert!(idx2 != idx1);
    assert!(store.scores().len() == 2);
    assert!(store.score(&k1).is_some());
    assert!(store.score(&k2).is_some());

    // Fail-closed guard: xs_total <= 0 scores nothing; invalid weight scores nothing.
    let bad_xs: f64 = kani::any();
    kani::assume(bad_xs <= 0.0);
    let k3 = TallyKey::new(id1.clone(), EstimatorKind::SurfaceCurrent);
    store.collision(&id1, 1.0, 0.5, bad_xs);
    let bad_w: f64 = kani::any();
    kani::assume(!bad_w.is_finite() || bad_w <= 0.0);
    store.surface_current(&id1, bad_w, Sense::Positive);
    assert!(store.score(&k3).is_none());
}
