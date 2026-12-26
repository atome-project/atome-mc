// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for `atome-mc-data`.

use crate::ace::{parse_ace_17_fast, parse_ace_line_4x20};
use crate::schema::{
    DOPPLER_MAX_K, DOPPLER_MIN_K, ProbabilityTable, ReactionChannel, TemperatureTable,
};
use crate::xs::union_grid;

// - ace scanner harness section                                                      - //

/// Real `parse_ace_17_fast` and `parse_ace_line_4x20` panic-freedom and
/// finiteness over arbitrary symbolic byte buffers.
#[kani::proof]
fn check_ace_4e20_scanner_panic_free() {
    let token: [u8; 17] = kani::any();
    if let Some(val) = parse_ace_17_fast(&token) {
        assert!(val.is_finite() && val >= 0.0);
    }

    // Bounded symbolic 81-byte line with symbolic offset checking panic-freedom.
    let mut line = [b' '; 81];
    line[80] = kani::any();
    let p0: usize = kani::any();
    kani::assume(p0 < 81);
    line[p0] = kani::any();
    let offset: usize = kani::any();
    kani::assume(offset <= 4);
    if let Some(vals) = parse_ace_line_4x20(&line, offset) {
        for v in vals {
            assert!(v.is_finite() && v >= 0.0);
        }
    }
}

// - schema and probability table harnesses section                                   - //

/// Real `ProbabilityTable::sample_band` CDF validation and output bounds.
#[kani::proof]
#[kani::unwind(6)]
fn check_probability_table_sample_band_bounds() {
    let lo: f64 = kani::any();
    let hi: f64 = kani::any();
    let p0: f64 = kani::any();
    let p1: f64 = kani::any();
    let p2: f64 = kani::any();
    let xs0: f64 = kani::any();
    let xs1: f64 = kani::any();
    let xs2: f64 = kani::any();
    let energy: f64 = kani::any();
    let xi: f64 = kani::any();

    let pt = ProbabilityTable {
        window: (lo, hi),
        probabilities: vec![p0, p1, p2],
        total_xs: vec![xs0, xs1, xs2],
    };
    let res = pt.sample_band(energy, xi);
    let valid_window = lo > 0.0 && lo < hi && hi.is_finite();
    let valid_query = energy >= lo && energy <= hi && xi >= 0.0 && xi < 1.0;
    let valid_cdf = p0 >= 0.0
        && p1 >= p0
        && p2 >= p1
        && p2.to_bits() == 1.0_f64.to_bits()
        && xs0 >= 0.0
        && xs0.is_finite()
        && xs1 >= 0.0
        && xs1.is_finite()
        && xs2 >= 0.0
        && xs2.is_finite();

    assert!(res.is_ok() == (valid_window && valid_query && valid_cdf));
    if let Ok(sampled) = res {
        assert!(sampled.is_finite() && sampled >= 0.0);
        let b = sampled.to_bits();
        assert!(b == xs0.to_bits() || b == xs1.to_bits() || b == xs2.to_bits());
    }
}

/// Real `TemperatureTable::new` schema header, grid, and channel validation.
#[kani::proof]
#[kani::unwind(5)]
fn check_temperature_table_schema_validation() {
    let kelvin: f64 = kani::any();
    let e0: f64 = kani::any();
    let e1: f64 = kani::any();
    let v0: f64 = kani::any();
    let v1: f64 = kani::any();
    let mt0: u32 = kani::any();
    let mt1: u32 = kani::any();

    let res = TemperatureTable::new(
        kelvin,
        vec![e0, e1],
        vec![
            ReactionChannel {
                mt: mt0,
                values: vec![v0, v1],
                secondary: None,
            },
            ReactionChannel {
                mt: mt1,
                values: vec![v0, v1],
                secondary: None,
            },
        ],
        vec![],
    );
    let valid = kelvin.is_finite()
        && kelvin >= DOPPLER_MIN_K
        && kelvin <= DOPPLER_MAX_K
        && e0.is_finite()
        && e1.is_finite()
        && e0 < e1
        && v0.is_finite()
        && v0 >= 0.0
        && v1.is_finite()
        && v1 >= 0.0
        && mt0 != mt1;
    assert!(res.is_ok() == valid);
}

// - unionized grid harness section                                                   - //

/// Real `union_grid` strict monotonicity and bit-deduplication over two
/// symbolic temperature tables.
#[kani::proof]
#[kani::unwind(6)]
fn check_union_grid_monotonic_and_dedup() {
    let a0: f64 = kani::any();
    let a1: f64 = kani::any();
    let b0: f64 = kani::any();
    let b1: f64 = kani::any();
    kani::assume(a0.is_finite() && a1.is_finite() && a0 < a1);
    kani::assume(b0.is_finite() && b1.is_finite() && b0 < b1);
    // Exclude opposite-sign zero pair (-0.0 vs +0.0) handled as explicit error.
    kani::assume(a0 != 0.0 && a1 != 0.0 && b0 != 0.0 && b1 != 0.0);

    let ta = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![a0, a1],
        reactions: Vec::new(),
        probability_tables: Vec::new(),
    };
    let tb = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![b0, b1],
        reactions: Vec::new(),
        probability_tables: Vec::new(),
    };
    let Ok(merged) = union_grid(&[ta, tb]) else {
        kani::assert(false, "valid non-zero strictly increasing grids must merge");
        return;
    };
    assert!(merged.len() >= 2 && merged.len() <= 4);
    for i in 0..merged.len() {
        assert!(merged[i].is_finite());
        if i + 1 < merged.len() {
            assert!(merged[i] < merged[i + 1]);
            assert!(merged[i].to_bits() != merged[i + 1].to_bits());
        }
    }
}
