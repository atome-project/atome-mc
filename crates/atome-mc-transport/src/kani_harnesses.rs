// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for `atome-mc-transport`.

use atome_mc_data::schema::{DOPPLER_MIN_K, ReactionChannel, TemperatureTable};
use atome_mc_data::xs::Material;
use atome_mc_kernel::geometry::{
    Cell, Direction, Geometry, Plane, Point, Sense, SurfaceKind,
};
use atome_mc_kernel::rng::SplitMix64;
use atome_mc_kernel::woodcock::TotalXs;

use crate::collision::{
    MAX_FISSION_NU, rotate_direction, sample_multiplicity, sample_watt_spectrum,
};
use crate::eigenvalue::{EigenvalueConfig, EigenvalueController};
use crate::error::McTransportError;
use crate::history::BatchResult;
use crate::tally::wilks_upper_bound;
use crate::woodcock::{MultiRegionTotalXs, RegionMap};

// - eigenvalue harness section                                                       - //

/// Real `EigenvalueController::drive_with_step` driven by a symbolic step
/// closure returning `kani::any()` (`k_eff` or step error).
#[kani::proof]
#[kani::unwind(8)]
fn check_eigenvalue_drive_to_termination_symbolic() {
    let max_batches: u64 = kani::any();
    let required: u32 = kani::any();
    kani::assume(max_batches >= 1 && max_batches <= 5);
    kani::assume(required >= 1 && required <= 3);

    let Ok(config) = EigenvalueConfig::new(0.05, required, 4) else {
        kani::assert(false, "valid eigenvalue config must construct");
        return;
    };
    let mut ctrl = EigenvalueController::default();
    let mut executed: u64 = 0;

    let res = ctrl.drive_with_step(config, max_batches, |_c| {
        executed += 1;
        let fail: bool = kani::any();
        if fail {
            return Err(McTransportError::Eigenvalue("symbolic step fault".into()));
        }
        let k: f64 = kani::any();
        kani::assume(k.is_finite() && (0.5..=2.0).contains(&k));
        Ok(BatchResult {
            batch: executed - 1,
            k_eff: Some(k),
            shannon_entropy: Some(1.0),
            leaked: 0,
            absorbed: 1,
            histories: 1,
        })
    });

    assert!(executed <= max_batches);
    if let Ok(k_final) = res {
        assert!(k_final.is_finite());
        assert!(ctrl.stable_batches >= required);
        // First batch has no previous k, so convergence needs >= required + 1 steps.
        assert!(executed >= u64::from(required) + 1);
    }
    kani::cover!(res.is_ok());
    kani::cover!(res.is_err());
}

// - woodcock majorant harness section                                                - //

/// Real `MultiRegionTotalXs::majorant_over_tables` domination across two
/// symbolic material regions.
#[kani::proof]
#[kani::unwind(4)]
fn check_multi_region_majorant_domination() {
    let s0_lo: f64 = kani::any();
    let s0_hi: f64 = kani::any();
    let s1_lo: f64 = kani::any();
    let s1_hi: f64 = kani::any();
    kani::assume(s0_lo.is_finite() && (0.1..=10.0).contains(&s0_lo));
    kani::assume(s0_hi.is_finite() && (0.1..=10.0).contains(&s0_hi));
    kani::assume(s1_lo.is_finite() && (0.1..=10.0).contains(&s1_lo));
    kani::assume(s1_hi.is_finite() && (0.1..=10.0).contains(&s1_hi));

    // Two-region partition across the plane x = 10 (region 0: x < 10, region 1: x > 10).
    let Ok(plane) = Plane::new(
        &Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        -10.0,
    ) else {
        return;
    };
    let c0 = Cell::Region {
        surface: 0,
        sense: Sense::Negative,
    };
    let c1 = Cell::Region {
        surface: 0,
        sense: Sense::Positive,
    };
    let geo = Geometry {
        surfaces: vec![SurfaceKind::Plane(plane)],
        root: c0.clone(),
    };
    let Ok(regions) = RegionMap::new(vec![c0, c1]) else {
        return;
    };
    let t0 = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![1.0, 3.0],
        reactions: vec![ReactionChannel {
            mt: 1,
            values: vec![s0_lo, s0_hi],
            secondary: None,
        }],
        probability_tables: Vec::new(),
    };
    let t1 = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![1.0, 3.0],
        reactions: vec![ReactionChannel {
            mt: 1,
            values: vec![s1_lo, s1_hi],
            secondary: None,
        }],
        probability_tables: Vec::new(),
    };
    let tables = [t0, t1];
    let materials = [
        Material {
            id: 0,
            nuclides: vec![(0, 1.0)],
        },
        Material {
            id: 1,
            nuclides: vec![(1, 1.0)],
        },
    ];
    let provider = MultiRegionTotalXs::new(&geo, Some(&regions), &materials, &tables);
    let Ok(maj) = provider.majorant_over_tables() else {
        kani::assert(false, "valid tables must construct multi-region majorant");
        return;
    };
    let e = 2.0;
    let Ok(ceil) = maj.at(e) else {
        kani::assert(false, "majorant lookup at midpoint must succeed");
        return;
    };
    let reg_sel: bool = kani::any();
    let pt = if reg_sel {
        Point::new(5.0, 0.0, 0.0)
    } else {
        Point::new(15.0, 0.0, 0.0)
    };
    let Ok(local) = provider.total(&pt, e) else {
        kani::assert(false, "local total xs lookup must succeed");
        return;
    };
    assert!(ceil >= local - 1.0e-12 * ceil.max(1.0));
}

// - collision physics harnesses section                                              - //

/// Real MF=4 `rotate_direction` pole safety (`w = ±1` and general unit vectors),
/// invalid-input rejection, and unit-norm preservation over symbolic inputs.
#[kani::proof]
fn check_mf4_pole_safe_rotation_unit_norm() {
    let pole_case: u8 = kani::any();
    kani::assume(pole_case < 4);
    let inc = match pole_case {
        0 => Direction {
            u: 0.0,
            v: 0.0,
            w: 1.0,
        },
        1 => Direction {
            u: 0.0,
            v: 0.0,
            w: -1.0,
        },
        2 => Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        _ => Direction {
            u: 0.6,
            v: 0.8,
            w: 0.0,
        },
    };
    let mu_sel: u8 = kani::any();
    kani::assume(mu_sel < 6);
    let (mu, phi, expect_ok) = match mu_sel {
        0 => (f64::NAN, 0.0, false),
        1 => (1.5, 0.0, false),
        2 => (0.0, f64::INFINITY, false),
        3 => (-1.0, 0.5, true),
        4 => (0.0, 0.5, true),
        _ => (0.6, 0.5, true),
    };
    let res = rotate_direction(&inc, mu, phi);
    assert!(res.is_ok() == expect_ok);
    if let Ok(out) = res {
        assert!(out.u.is_finite() && out.v.is_finite() && out.w.is_finite());
        let norm_sq = out.u * out.u + out.v * out.v + out.w * out.w;
        assert!((norm_sq - 1.0).abs() <= 1.0e-9);
    }
}

/// Real `sample_multiplicity` and `sample_watt_spectrum` input validation and
/// positivity bounds.
#[kani::proof]
#[kani::unwind(6)]
fn check_watt_and_multiplicity_positivity() {
    let mut rng = SplitMix64::from_state(235);
    let nu: f64 = kani::any();
    let mult_res = sample_multiplicity(nu, &mut rng);
    if !nu.is_finite() || nu <= 0.0 || nu > MAX_FISSION_NU {
        assert!(mult_res.is_err());
    } else if let Ok(n) = mult_res {
        assert!(f64::from(n) <= MAX_FISSION_NU);
    }

    // Watt spectrum rejects non-positive / non-finite parameters and produces
    // strictly positive finite energy on valid bounded parameters.
    let a: f64 = kani::any();
    let b: f64 = kani::any();
    let mut rng2 = SplitMix64::from_state(235);
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        assert!(sample_watt_spectrum(a, b, &mut rng2).is_err());
    } else if (0.5..=2.0).contains(&a) && (1.0..=4.0).contains(&b) {
        let Ok(e_ev) = sample_watt_spectrum(a, b, &mut rng2) else {
            kani::assert(false, "valid Watt draw must succeed");
            return;
        };
        assert!(e_ev.is_finite() && e_ev > 0.0);
    }
}

// - wilks tally harness section                                                      - //

/// Real `wilks_upper_bound` `n >= 59` threshold, invalid-input rejection, and
/// sample-maximum domination over symbolic scores.
#[kani::proof]
#[kani::unwind(62)]
fn check_wilks_upper_bound_n59() {
    // Below 59 samples: 95/95 bound must be None.
    let short = [1.0_f64; 58];
    assert!(wilks_upper_bound(&short, 0.95, 0.95).is_none());

    // Invalid coverage/confidence rejected.
    let bad_cov: f64 = kani::any();
    if !bad_cov.is_finite() || bad_cov <= 0.0 || bad_cov >= 1.0 {
        assert!(wilks_upper_bound(&short, bad_cov, 0.95).is_none());
    }

    // 59 samples with symbolic finite entries at multiple slots: returned bound
    // exists, is finite, and dominates every slot (and any NaN fails closed).
    let mut scores = [1.0_f64; 59];
    let s0: f64 = kani::any();
    let s29: f64 = kani::any();
    let s58: f64 = kani::any();
    scores[0] = s0;
    scores[29] = s29;
    scores[58] = s58;
    let res = wilks_upper_bound(&scores, 0.95, 0.95);
    if !s0.is_finite() || !s29.is_finite() || !s58.is_finite() {
        assert!(res.is_none());
    } else {
        let Some(bound) = res else {
            kani::assert(false, "59 finite samples must yield Wilks 95/95 bound");
            return;
        };
        assert!(bound.is_finite());
        assert!(bound >= 1.0 && bound >= s0 && bound >= s29 && bound >= s58);
    }
}
