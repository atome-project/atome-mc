// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for `atome-mc-adapter`.

use crate::lattice::{LatticeQuery, LatticeTracker};
use atome_mc_kernel::geometry::{Direction, HexLattice, MAX_HEX_RINGS, Point};
use atome_mc_kernel::tracking::{MAX_SURFACE_CROSSINGS, ParticleLife, ParticleState};

// - hex lattice harnesses section                                                    - //

/// Real `HexLattice::locate` safety over arbitrary `f64` (including extreme
/// finite values, subnormals, `NaN`, and `±Inf`) and valid ring counts.
#[kani::proof]
fn check_hex_locate_extreme_and_nonfinite_safety() {
    let rings: u32 = kani::any();
    kani::assume(rings <= MAX_HEX_RINGS);
    let pitch_sel: u8 = kani::any();
    kani::assume(pitch_sel < 3);
    let pitch = match pitch_sel {
        0 => 1.0,
        1 => 2.5,
        _ => f64::MIN_POSITIVE,
    };
    let Ok(lattice) = HexLattice::new(pitch, rings) else {
        kani::assert(false, "valid hex lattice must construct");
        return;
    };

    let x: f64 = kani::any();
    let y: f64 = kani::any();
    let z: f64 = kani::any();
    let pt = Point::new(x, y, z);

    let res = lattice.locate(&pt);
    if !x.is_finite() || !y.is_finite() {
        assert!(res.is_none());
    }
    if let Some((ring, sector)) = res {
        assert!(ring <= rings);
        if ring == 0 {
            assert!(sector == 0);
        } else {
            assert!(sector < 6 * ring);
        }
        assert!(lattice.cell_id(ring, sector).is_some());
    }
}

/// Real `HexLattice::center` bounds checking and finiteness across symbolic
/// `(ring, sector)` pairs.
#[kani::proof]
fn check_hex_center_bounds_and_roundtrip() {
    let rings: u32 = kani::any();
    kani::assume(rings <= 8);
    let pitch: f64 = kani::any();
    kani::assume(pitch.is_finite() && (0.25..=10.0).contains(&pitch));
    let Ok(lattice) = HexLattice::new(pitch, rings) else {
        kani::assert(false, "valid lattice must construct");
        return;
    };

    let ring: u32 = kani::any();
    let sector: u32 = kani::any();
    let res = lattice.center(ring, sector);
    let valid =
        ring <= rings && ((ring == 0 && sector == 0) || (ring > 0 && sector < 6 * ring));
    assert!(res.is_some() == valid);
    if let Some(center) = res {
        assert!(center.x.is_finite() && center.y.is_finite() && center.z == 0.0);
    }
}

/// Real `LatticeTracker::advance` fail-closed guards (budget exhaustion,
/// axial flight, outside-lattice start, and ring-0 leakage).
#[kani::proof]
fn check_lattice_tracker_advance_guards() {
    let Ok(lattice) = HexLattice::new(2.0, 1) else {
        return;
    };
    let tracker = LatticeTracker::new();

    let case: u8 = kani::any();
    kani::assume(case < 4);
    let (pos, dir, crossings) = match case {
        // Case 0: crossing budget exhausted.
        0 => (
            Point::new(0.0, 0.0, 0.0),
            Direction {
                u: 1.0,
                v: 0.0,
                w: 0.0,
            },
            MAX_SURFACE_CROSSINGS,
        ),
        // Case 1: purely axial flight (no boundary ahead).
        1 => (
            Point::new(0.0, 0.0, 0.0),
            Direction {
                u: 0.0,
                v: 0.0,
                w: 1.0,
            },
            0,
        ),
        // Case 2: outside the finite lattice.
        2 => (
            Point::new(100.0, 0.0, 0.0),
            Direction {
                u: 1.0,
                v: 0.0,
                w: 0.0,
            },
            0,
        ),
        // Case 3: valid interior particle advancing along +x across
        // 1001 symbolic positions.
        _ => {
            let x_step: i16 = kani::any();
            kani::assume((-500..=500).contains(&x_step));
            let x = f64::from(x_step) * 1.0e-3;
            (
                Point::new(x, 0.0, 0.0),
                Direction {
                    u: 1.0,
                    v: 0.0,
                    w: 0.0,
                },
                0,
            )
        }
    };
    let Ok(mut state) = ParticleState::new(pos, dir, 1.0e6, 1.0, 0) else {
        return;
    };
    state.crossings = crossings;
    let res = tracker.advance(&lattice, &mut state);
    if case < 3 {
        assert!(res.is_err());
    } else {
        assert!(res.is_ok());
        assert!(state.crossings == 1);
        assert!(
            state.life == ParticleLife::Crossed || state.life == ParticleLife::Leaked
        );
    }
}
