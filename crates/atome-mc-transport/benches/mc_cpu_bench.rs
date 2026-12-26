// SPDX-License-Identifier: MIT

//! Zero-dependency CPU performance benchmark harness for `atome-mc`.
//!
//! Measures median latency and throughput across the core CPU hot paths:
//! 1. `SplitMix64::next_word` and `next_f64` (`1_000_000` draws)
//! 2. `GridSearch::bracket` and `interpolate` (`1312`-pt U-238 grid, `1_000_000` ops)
//! 3. `Compactor::plan` and `apply` (`65_536` lanes)
//! 4. `HexLattice::locate` and `distance_to_cell_boundary` (`500_000` queries)
//! 5. `TableLookup::macro_xs`, `macro_xs_on_grid`, `union_grid`, `Hdf5BundleReader::open`
//! 6. Full `CpuTransport` `demo slab` (`100_000` histories) and `demo eigenvalue`
//!    (`10_000` histories/batch)
//! 7. `AsciiAceReader::parse` (`u238_300k.ace`, `x50`) and
//!    `PathCrossValidator::compare` (`bundle.h5` vs `u238_300k.ace`, `x20`)
//! 8. `elastic_two_body_scatter` (`500k` draws, `A=238` & `A=1`),
//!    `sample_watt_spectrum` (`500k` draws, U-235), `ProbabilityTable::sample_band`
//!    (`500k` draws), and `sample_urr_total_xs` (`500k` draws)
//! 9. `CpuTransport::run_delta_fixed_source` (2-region heterogeneous slab,
//!    `50k` histories)

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "standalone benchmark harness prints structured timing tables to stdout"
)]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use atome_mc_adapter::lattice::LatticeQuery;
use atome_mc_data::ace::{AceReader, AsciiAceReader, CrossValidate, PathCrossValidator};
use atome_mc_data::bundle::{Bundle, BundleReader, Hdf5BundleReader};
use atome_mc_data::schema::{
    DOPPLER_MIN_K, ProbabilityTable, ReactionChannel, TemperatureTable,
};
use atome_mc_data::toy;
use atome_mc_data::xs::{Material, TableLookup, XsLookup, union_grid};
use atome_mc_kernel::compact::{Compact, Compactor};
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::estimator::TallyId;
use atome_mc_kernel::geometry::{Direction, Geometry, HexLattice, Point};
use atome_mc_kernel::rng::{CounterRng, SplitMix64};
use atome_mc_kernel::search::{BracketSearch, GridSearch};
use atome_mc_transport::collision::{
    WATT_U235_A_MEV, WATT_U235_B_INV_MEV, elastic_two_body_scatter, sample_urr_total_xs,
    sample_watt_spectrum,
};
use atome_mc_transport::eigenvalue::{
    Eigenvalue, EigenvalueConfig, EigenvalueContext, EigenvalueController, FissionModel,
};
use atome_mc_transport::history::{CpuTransport, RunConfig, TransportContext};
use atome_mc_transport::source::SourceDist;
use atome_mc_transport::tally::{EstimatorKind, TallyRequest};
use atome_mc_transport::woodcock::{MultiRegionTotalXs, RegionMap};

// - constants section                                                                - //

const U238_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atome-mc-data/tests/fixtures/ce/bundle.h5"
);

const U238_ACE_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atome-mc-data/tests/fixtures/ace/u238_300k.ace"
);

const SAMPLES: usize = 9;
const WARMUP: usize = 2;

// - harness helpers section                                                          - //

struct BenchResult {
    name: &'static str,
    ops: u64,
    median: Duration,
}

fn measure<F, E>(
    name: &'static str,
    ops: u64,
    warmup: usize,
    samples: usize,
    mut f: F,
) -> Result<BenchResult, E>
where
    F: FnMut() -> Result<(), E>,
{
    for _ in 0..warmup {
        f()?;
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        f()?;
        times.push(start.elapsed());
    }
    times.sort_unstable();
    let median = times
        .get(times.len() / 2)
        .copied()
        .unwrap_or(Duration::ZERO);
    Ok(BenchResult { name, ops, median })
}

fn print_result(res: &BenchResult) {
    let secs = res.median.as_secs_f64();
    let ms = secs * 1.0e3;
    let ops_f = count_to_f64(res.ops);
    let ns_per_op = if ops_f > 0.0 {
        (secs * 1.0e9) / ops_f
    } else {
        0.0
    };
    let mops_per_s = if secs > 0.0 {
        ops_f / (secs * 1.0e6)
    } else {
        0.0
    };
    println!(
        "{:<42} {:>10.3} ms {:>10.2} ns/op {:>10.3} M ops/s",
        res.name, ms, ns_per_op, mops_per_s
    );
}

// - kernel benchmarks section                                                        - //

fn bench_rng() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const N: u64 = 1_000_000;
    let r_word = measure("1a. SplitMix64::next_word (1M)", N, WARMUP, SAMPLES, || {
        let mut rng = SplitMix64::from_state(black_box(0x5EED_1234));
        let mut acc = 0_u64;
        for _ in 0..N {
            acc ^= rng.next_word()?;
        }
        black_box(acc);
        Ok::<(), Box<dyn std::error::Error>>(())
    })?;

    let r_f64 = measure("1b. SplitMix64::next_f64 (1M)", N, WARMUP, SAMPLES, || {
        let mut rng = SplitMix64::from_state(black_box(0x5EED_5678));
        let mut acc = 0.0_f64;
        for _ in 0..N {
            acc += rng.next_f64()?;
        }
        black_box(acc);
        Ok::<(), Box<dyn std::error::Error>>(())
    })?;

    Ok(vec![r_word, r_f64])
}

fn bench_search(
    grid: &[f64],
    values: &[f64],
) -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const N: usize = 1_000_000;
    let e_min = grid.first().copied().ok_or("empty grid")?;
    let e_max = grid.last().copied().ok_or("empty grid")?;
    let log_min = e_min.ln();
    let log_span = e_max.ln() - log_min;

    let mut rng = SplitMix64::from_state(0xBEEF_0002);
    let mut queries = Vec::with_capacity(N);
    for _ in 0..N {
        let u = rng.next_f64()?;
        let e = (log_min + u * log_span).exp().clamp(e_min, e_max);
        queries.push(e);
    }

    let search = GridSearch;
    let r_bracket = measure(
        "2a. GridSearch::bracket (1312pt, 1M)",
        u64::try_from(N)?,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0_usize;
            let mut t_acc = 0.0_f64;
            for &e in &queries {
                let b = search.bracket(black_box(grid), black_box(e))?;
                acc = acc.wrapping_add(b.lo);
                t_acc += b.t;
            }
            black_box((acc, t_acc));
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let r_both = measure(
        "2b. GridSearch::bracket+interp (1312pt, 1M)",
        u64::try_from(N)?,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for &e in &queries {
                let b = search.bracket(black_box(grid), black_box(e))?;
                acc += search.interpolate(grid, black_box(values), &b)?;
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_bracket, r_both])
}

fn bench_compact() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const LANES: usize = 65_536;
    const ITERS: u64 = 100;
    let mut rng = SplitMix64::from_state(0xC049_AC70);
    let mut keep = Vec::with_capacity(LANES);
    let mut src = Vec::with_capacity(LANES);
    for i in 0..LANES {
        keep.push((rng.next_word()? & 1) == 1);
        src.push(u32::try_from(i)?);
    }

    let compactor = Compactor;
    let lanes_u64 = u64::try_from(LANES)?;
    let r_plan = measure(
        "3a. Compactor::plan (65536 lanes x100)",
        lanes_u64 * ITERS,
        WARMUP,
        SAMPLES,
        || {
            let mut kept_sum = 0_u64;
            for _ in 0..ITERS {
                let plan = compactor.plan(black_box(&keep))?;
                kept_sum = kept_sum.wrapping_add(u64::from(plan.kept));
                black_box(plan);
            }
            black_box(kept_sum);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let plan = compactor.plan(&keep)?;
    let r_apply = measure(
        "3b. Compactor::apply (65536 lanes x100)",
        lanes_u64 * ITERS,
        WARMUP,
        SAMPLES,
        || {
            let mut len_sum = 0_usize;
            for _ in 0..ITERS {
                let out = compactor.apply(black_box(&plan), black_box(&src))?;
                len_sum = len_sum.wrapping_add(out.len());
                black_box(out);
            }
            black_box(len_sum);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_plan, r_apply])
}

fn bench_hex_lattice() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const N: usize = 500_000;
    let lattice = HexLattice::new(1.26, 20)?;
    let radius = 18.0 * lattice.pitch();
    let mut rng = SplitMix64::from_state(0x4E41_771C);
    let mut points = Vec::with_capacity(N);
    let mut dirs = Vec::with_capacity(N);
    for _ in 0..N {
        let x = (2.0 * rng.next_f64()? - 1.0) * radius;
        let y = (2.0 * rng.next_f64()? - 1.0) * radius;
        let phi = 2.0 * std::f64::consts::PI * rng.next_f64()?;
        let mu = 2.0 * rng.next_f64()? - 1.0;
        let st = (1.0 - mu * mu).sqrt();
        points.push(Point::new(x, y, 0.0));
        dirs.push(Direction::new(st * phi.cos(), st * phi.sin(), mu)?);
    }

    let n_u64 = u64::try_from(N)?;
    let r_locate = measure(
        "4a. HexLattice::locate (500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0_u64;
            for p in &points {
                if let Some((r, s)) = black_box(&lattice).locate(black_box(p)) {
                    acc = acc.wrapping_add(u64::from(r) ^ u64::from(s));
                }
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let r_dist = measure(
        "4b. HexLattice::dist_to_cell_bnd (500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for (p, d) in points.iter().zip(&dirs) {
                if let Some(t) = black_box(&lattice)
                    .distance_to_cell_boundary(black_box(p), black_box(d))
                {
                    acc += t;
                }
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_locate, r_dist])
}

// - data benchmarks section                                                          - //

fn bench_data(
    fixture: &Path,
    tables: &[atome_mc_data::schema::TemperatureTable],
) -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const MACRO_N: usize = 500_000;
    const GRID_ITERS: u64 = 500;
    const UNION_ITERS: u64 = 500;
    const OPEN_ITERS: u64 = 20;

    let first = tables.first().ok_or("no tables")?;
    let e_min = first.grid.first().copied().ok_or("empty grid")?;
    let e_max = first.grid.last().copied().ok_or("empty grid")?;
    let log_min = e_min.ln();
    let log_span = e_max.ln() - log_min;

    let mut rng = SplitMix64::from_state(0xDA7A_0005);
    let mut queries = Vec::with_capacity(MACRO_N);
    for _ in 0..MACRO_N {
        let u = rng.next_f64()?;
        queries.push((log_min + u * log_span).exp().clamp(e_min, e_max));
    }

    let material = Material {
        id: 0,
        nuclides: vec![(0, 0.02)],
    };
    let lookup = TableLookup;

    let r_macro = measure(
        "5a. TableLookup::macro_xs (U238, 500k)",
        u64::try_from(MACRO_N)?,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for &e in &queries {
                let xs = lookup.macro_xs(
                    black_box(&material),
                    black_box(tables),
                    black_box(e),
                )?;
                acc += xs.total + xs.absorption + xs.fission.unwrap_or(0.0);
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let grid = &first.grid;
    let r_on_grid = measure(
        "5b. TableLookup::macro_xs_on_grid (x500)",
        GRID_ITERS * u64::try_from(grid.len())?,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for _ in 0..GRID_ITERS {
                let vals = lookup.macro_xs_on_grid(
                    black_box(&material),
                    black_box(tables),
                    black_box(grid),
                    1,
                )?;
                acc += vals.first().copied().unwrap_or(0.0);
                black_box(vals);
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let r_union = measure(
        "5c. xs::union_grid (2x1312pt, x500)",
        UNION_ITERS,
        WARMUP,
        SAMPLES,
        || {
            let mut len_sum = 0_usize;
            for _ in 0..UNION_ITERS {
                let u = union_grid(black_box(tables))?;
                len_sum = len_sum.wrapping_add(u.len());
                black_box(u);
            }
            black_box(len_sum);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let reader = Hdf5BundleReader;
    let r_open = measure(
        "5d. Hdf5BundleReader::open (U238, x20)",
        OPEN_ITERS,
        1,
        5,
        || {
            let mut n_sum = 0_usize;
            for _ in 0..OPEN_ITERS {
                let b = reader.open(black_box(fixture))?;
                n_sum = n_sum.wrapping_add(b.nuclides.len());
                black_box(b);
            }
            black_box(n_sum);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_macro, r_on_grid, r_union, r_open])
}

// - transport benchmarks section                                                     - //

fn bench_transport() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    let slab_ctx = TransportContext {
        geometry: Geometry::slab_x(toy::TOY_SLAB_THICKNESS)?,
        materials: vec![toy::slab_material()],
        tables: vec![toy::absorber_table()?],
        source: SourceDist::Beam {
            position: Point::new(1e-6, 0.0, 0.0),
            direction: Direction::new(1.0, 0.0, 0.0)?,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 10,
            histories_per_batch: 10_000,
            seed: 0x5EED_1234,
        },
    };
    let slab_tally = TallyRequest {
        id: TallyId {
            cell: 0,
            reaction: 102,
            energy_bin: 0,
        },
        kind: EstimatorKind::TrackLength,
    };

    let r_slab = measure(
        "6a. CpuTransport demo slab (100k hist)",
        100_000,
        1,
        7,
        || {
            let mut transport = CpuTransport::new();
            transport.register_tally(&slab_tally)?;
            let summary = transport.run_fixed_source(black_box(&slab_ctx))?;
            black_box(summary);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let eig_transport = TransportContext {
        geometry: Geometry::sphere(5_000.0)?,
        materials: vec![toy::fissile_material()],
        tables: vec![toy::fissile_table()?],
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch: 10_000,
            seed: 0x5EED_1234,
        },
    };
    let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)?;
    let eig_cfg = EigenvalueConfig::new(0.02, 3, 4)?;
    let eig_ctx = EigenvalueContext {
        transport: &eig_transport,
        fission: &fission,
        config: eig_cfg,
    };

    // 4 batches x 10_000 histories = 40_000 histories at seed 0x5EED_1234.
    let r_eig = measure(
        "6b. CpuTransport demo eigenvalue (4x10k)",
        40_000,
        1,
        7,
        || {
            let mut controller = EigenvalueController::default();
            let k = controller.drive_to_termination(black_box(&eig_ctx), 100)?;
            black_box((k, controller.batch));
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_slab, r_eig])
}

// - ace and cross-validation benchmarks section                                      - //

fn bench_ace(
    bundle: &Bundle,
    ace_path: &Path,
) -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const PARSE_ITERS: u64 = 50;
    const XVAL_ITERS: u64 = 20;

    let ace_bytes = std::fs::read(ace_path)?;
    let reader = AsciiAceReader;
    let r_parse = measure(
        "7a. AsciiAceReader::parse (U238, x50)",
        PARSE_ITERS,
        1,
        7,
        || {
            let mut pts = 0_usize;
            for _ in 0..PARSE_ITERS {
                let tbl = reader.parse(black_box(&ace_bytes))?;
                pts = pts.wrapping_add(tbl.grid.len());
                black_box(tbl);
            }
            black_box(pts);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let ace = reader.parse(&ace_bytes)?;
    let validator = PathCrossValidator;
    let r_xval = measure(
        "7b. PathCrossValidator::compare (x20)",
        XVAL_ITERS,
        1,
        7,
        || {
            let mut acc = 0.0_f64;
            for _ in 0..XVAL_ITERS {
                let rep = validator.compare(
                    black_box(bundle),
                    black_box(&ace),
                    black_box(300.0),
                )?;
                acc += rep.max_rel_diff;
                black_box(rep);
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_parse, r_xval])
}

// - collision physics and urr benchmarks section                                     - //

fn bench_collision_physics() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const N: usize = 500_000;
    let n_u64 = u64::try_from(N)?;

    let mut rng = SplitMix64::from_state(0xC011_0008);
    let mut mus = Vec::with_capacity(N);
    let mut phis = Vec::with_capacity(N);
    for _ in 0..N {
        mus.push(2.0 * rng.next_f64()? - 1.0);
        phis.push(std::f64::consts::TAU * rng.next_f64()?);
    }
    let inc = Direction::new(0.3, -0.4, 0.866_025_403_784_438_6)?;

    let r_elastic_u238 = measure(
        "8a1. elastic_two_body (A=238, 500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for (&mu, &phi) in mus.iter().zip(&phis) {
                let (e_out, d_out) = elastic_two_body_scatter(
                    black_box(1.0e6),
                    black_box(&inc),
                    black_box(238.0),
                    black_box(mu),
                    black_box(phi),
                )?;
                acc += e_out + d_out.u;
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let r_elastic_h1 = measure(
        "8a2. elastic_two_body (A=1, 500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for (&mu, &phi) in mus.iter().zip(&phis) {
                let (e_out, d_out) = elastic_two_body_scatter(
                    black_box(2.0e6),
                    black_box(&inc),
                    black_box(1.0),
                    black_box(mu),
                    black_box(phi),
                )?;
                acc += e_out + d_out.u;
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let r_watt = measure(
        "8b. sample_watt_spectrum (U235, 500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut stream = SplitMix64::from_state(black_box(0xFA77_0235));
            let mut acc = 0.0_f64;
            for _ in 0..N {
                acc += sample_watt_spectrum(
                    black_box(WATT_U235_A_MEV),
                    black_box(WATT_U235_B_INV_MEV),
                    &mut stream,
                )?;
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_elastic_u238, r_elastic_h1, r_watt])
}

fn bench_urr() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    const N: usize = 500_000;
    let n_u64 = u64::try_from(N)?;

    let mut rng = SplitMix64::from_state(0xC011_0009);
    let mut xis = Vec::with_capacity(N);
    for _ in 0..N {
        xis.push(rng.next_f64()?);
    }

    let pt = ProbabilityTable {
        window: (1.0e3, 2.5e4),
        probabilities: vec![
            0.05, 0.12, 0.21, 0.31, 0.42, 0.54, 0.65, 0.75, 0.84, 0.91, 0.96, 1.0,
        ],
        total_xs: vec![
            1.8, 3.1, 4.7, 6.5, 8.9, 11.4, 14.8, 19.2, 26.0, 38.5, 62.0, 120.0,
        ],
    };

    let r_pt_band = measure(
        "8c. ProbabilityTable::sample_band (500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut acc = 0.0_f64;
            for &xi in &xis {
                acc += black_box(&pt).sample_band(black_box(1.0e4), black_box(xi))?;
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    let r_urr = measure(
        "8d. sample_urr_total_xs (500k)",
        n_u64,
        WARMUP,
        SAMPLES,
        || {
            let mut stream = SplitMix64::from_state(black_box(0x0BB7_0500));
            let mut acc = 0.0_f64;
            for _ in 0..N {
                acc += sample_urr_total_xs(black_box(&pt), &mut stream)?;
            }
            black_box(acc);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_pt_band, r_urr])
}

// - woodcock delta-tracking benchmark section                                        - //

fn delta_region_table(
    sigma_t: f64,
    sigma_s: f64,
    sigma_c: f64,
) -> Result<TemperatureTable, Box<dyn std::error::Error>> {
    Ok(TemperatureTable::new(
        DOPPLER_MIN_K,
        vec![1.0e5, toy::TOY_SOURCE_ENERGY, 1.0e7],
        vec![
            ReactionChannel {
                mt: 1,
                values: vec![sigma_t; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values: vec![sigma_s; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values: vec![sigma_c; 3],
                secondary: None,
            },
        ],
        vec![],
    )?)
}

fn bench_delta_tracking() -> Result<Vec<BenchResult>, Box<dyn std::error::Error>> {
    let (geometry, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])?;
    let tables = vec![
        delta_region_table(0.4, 0.3, 0.1)?,
        delta_region_table(0.8, 0.4, 0.4)?,
    ];
    let materials = vec![
        Material {
            id: 0,
            nuclides: vec![(0, 0.1)],
        },
        Material {
            id: 1,
            nuclides: vec![(1, 0.1)],
        },
    ];
    let ctx = TransportContext {
        geometry,
        materials,
        tables,
        source: SourceDist::Beam {
            position: Point::new(1.0e-6, 0.0, 0.0),
            direction: Direction::new(1.0, 0.0, 0.0)?,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 5,
            histories_per_batch: 10_000,
            seed: 0x5EED_1234,
        },
    };
    let req0 = TallyRequest {
        id: TallyId {
            cell: 0,
            reaction: 102,
            energy_bin: 0,
        },
        kind: EstimatorKind::Collision,
    };
    let req1 = TallyRequest {
        id: TallyId {
            cell: 1,
            reaction: 102,
            energy_bin: 0,
        },
        kind: EstimatorKind::Collision,
    };
    let total_xs = MultiRegionTotalXs::from_context(&ctx, Some(&regions));
    let majorant = total_xs.majorant_over_tables()?;

    let r_delta = measure(
        "9. CpuTransport delta 2-reg slab (50k)",
        50_000,
        1,
        7,
        || {
            let mut transport = CpuTransport::new().with_regions(regions.clone());
            transport.register_tally(&req0)?;
            transport.register_tally(&req1)?;
            let summary = transport.run_delta_fixed_source(
                black_box(&ctx),
                black_box(&majorant),
                black_box(&total_xs),
            )?;
            black_box(summary);
            Ok::<(), Box<dyn std::error::Error>>(())
        },
    )?;

    Ok(vec![r_delta])
}

// - main section                                                                     - //

fn run_all() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = PathBuf::from(U238_FIXTURE);
    let ace_fixture = PathBuf::from(U238_ACE_FIXTURE);
    let bundle = Hdf5BundleReader.open(&fixture)?;
    let nuclide = bundle.nuclides.first().ok_or("fixture has no nuclides")?;
    let first_temp = nuclide
        .temperatures
        .first()
        .ok_or("fixture has no temperatures")?;
    let total_channel = first_temp
        .reactions
        .iter()
        .find(|c| c.mt == 1)
        .ok_or("fixture missing MT 1")?;

    println!("atome-mc CPU benchmark suite (release, median of samples)");
    println!(
        "{:<42} {:>13} {:>16} {:>18}",
        "Benchmark", "Median", "Per-op", "Throughput"
    );
    println!("{}", "-".repeat(92));

    let mut all = Vec::new();
    all.extend(bench_rng()?);
    all.extend(bench_search(&first_temp.grid, &total_channel.values)?);
    all.extend(bench_compact()?);
    all.extend(bench_hex_lattice()?);
    all.extend(bench_data(&fixture, &nuclide.temperatures)?);
    all.extend(bench_transport()?);
    all.extend(bench_ace(&bundle, &ace_fixture)?);
    all.extend(bench_collision_physics()?);
    all.extend(bench_urr()?);
    all.extend(bench_delta_tracking()?);

    for res in &all {
        print_result(res);
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_all() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mc_cpu_bench error: {err}");
            ExitCode::FAILURE
        }
    }
}
