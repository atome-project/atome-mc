// SPDX-License-Identifier: MIT

//! Reproducible host-emulation benchmarks and memory-footprint probe for
//! `atome-mc-cuda` (zero external benchmark dependencies).
//!
//! Measures:
//! 1. [`ParticleBank`] `push` + `compact_into` at `65_536` and `262_144`
//!    particles with exact `bytes/neutron` reporting.
//! 2. [`EventEngine`] full 6-stage batched transport (`100_000` histories)
//!    across [`DispatchOrder::Stable`], [`DispatchOrder::ByEnergy`], and
//!    [`DispatchOrder::ByLaneIndex`].
//! 3. [`canonical_reduce_f64`] and [`reduce_tallies`] at `262_144` lanes
//!    across `8` tallies (`2_097_152` `f64` elements).

#![allow(
    clippy::print_stdout,
    reason = "standalone benchmark harness reports timing tables to stdout"
)]

use std::hint::black_box;
use std::time::{Duration, Instant};

use atome_mc_cuda::bank::{
    BYTES_PER_NEUTRON, BankOps, MAX_BYTES_PER_NEUTRON, Particle, ParticleBank,
    device_aligned_bytes,
};
use atome_mc_cuda::queues::{
    DispatchOrder, EventEngine, EventRunOptions, REDUCTION_BLOCK_SIZE,
    canonical_reduce_f64, reduce_tallies,
};
use atome_mc_data::toy;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::estimator::{EstimatorKind, TallyId};
use atome_mc_kernel::geometry::{Direction, Geometry, Point};
use atome_mc_transport::history::{FixedSourceSummary, RunConfig, TransportContext};
use atome_mc_transport::source::SourceDist;
use atome_mc_transport::tally::TallyRequest;

// - constants section                                                                - //

const BANK_SIZES: [u32; 2] = [65_536, 262_144];
const ENGINE_BATCHES: u32 = 4;
const ENGINE_HISTORIES_PER_BATCH: u64 = 25_000;
const ENGINE_HISTORIES: u64 = 100_000;
const ENGINE_SEED: u64 = 0x2026_BE4C_0001;
const REDUCE_LANES: usize = 262_144;
const REDUCE_TALLIES: usize = 8;

// - timing helpers section                                                           - //

fn median_duration(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples
        .get(samples.len() / 2)
        .copied()
        .unwrap_or(Duration::ZERO)
}

fn duration_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1.0e3
}

fn m_per_sec(items: usize, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if secs <= 0.0 {
        return 0.0;
    }
    let count = f64::from(u32::try_from(items).unwrap_or(u32::MAX));
    (count / secs) * 1.0e-6
}

fn k_per_sec_u64(items: u64, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if secs <= 0.0 {
        return 0.0;
    }
    let count = f64::from(u32::try_from(items).unwrap_or(u32::MAX));
    (count / secs) * 1.0e-3
}

fn f64_slice_xor_digest(slice: &[f64]) -> u64 {
    let mut acc = 0_u64;
    for &v in slice {
        acc ^= v.to_bits().rotate_left(7);
    }
    acc
}

// - particle bank benchmark section                                                  - //

fn bench_particle_bank() -> Result<(), McError> {
    println!("=== 1. ParticleBank push + compact_into ===");
    println!(
        "  persistent SoA layout: {BYTES_PER_NEUTRON} B/neutron \
         (budget <= {MAX_BYTES_PER_NEUTRON} B/neutron)"
    );

    let dir = Direction::new(1.0, 0.0, 0.0)?;
    let iters = 7_usize;

    for n in BANK_SIZES {
        let n_usize = usize::try_from(n)
            .map_err(|_| McError::Compaction("size overflow".into()))?;
        let mut src = ParticleBank::with_capacity(n)?;
        let mut dst = ParticleBank::with_capacity(n)?;
        let keep: Vec<bool> = (0..n).map(|i| ((i * 37 + 11) % 5) < 2).collect();

        let dev_bytes = device_aligned_bytes(n).unwrap_or(0);
        let host_alloc_bytes = src.allocated_lane_capacity() * BYTES_PER_NEUTRON;
        let host_b_per_n = host_alloc_bytes / n_usize;

        let mut push_times = Vec::with_capacity(iters);
        let mut compact_times = Vec::with_capacity(iters);
        let mut kept_last = 0_u32;

        // 3 warmup + `iters` timed iterations.
        for run in 0..(iters + 3) {
            let t0 = Instant::now();
            src.clear();
            for i in 0..n {
                let f = f64::from(i);
                let p = Particle {
                    position: Point::new(f * 1.0e-3, f * 2.0e-3, 0.0),
                    direction: dir.clone(),
                    energy: 1.0e5 + f * 10.0,
                    weight: 1.0,
                    material: i & 3,
                    cell: i & 7,
                    rng_base: u64::from(i) * 64,
                    rng_stride: 64,
                    rng_ctr: 0,
                };
                let _ = src.push(black_box(&p))?;
            }
            let dt_push = t0.elapsed();

            let t1 = Instant::now();
            kept_last = src.compact_into(black_box(&keep), &mut dst)?;
            let dt_compact = t1.elapsed();
            black_box(dst.len());

            if run >= 3 {
                push_times.push(dt_push);
                compact_times.push(dt_compact);
            }
        }

        let med_push = median_duration(&mut push_times);
        let med_compact = median_duration(&mut compact_times);
        let total = med_push + med_compact;
        let digest = f64_slice_xor_digest(dst.energy_slice());

        println!(
            "  n={n:<7} | host={host_b_per_n} B/n (dev_aligned={dev_bytes} B) \
             | push={:.3} ms ({:.2} M/s) \
             | compact_into={:.3} ms ({:.2} M/s) \
             | total={:.3} ms | kept={kept_last} | digest=0x{digest:016x}",
            duration_ms(med_push),
            m_per_sec(n_usize, med_push),
            duration_ms(med_compact),
            m_per_sec(n_usize, med_compact),
            duration_ms(total),
        );
    }
    Ok(())
}

// - event engine benchmark section                                                   - //

fn engine_context() -> Result<TransportContext, McError> {
    let table = toy::fissile_table()
        .map_err(|err| McError::Estimator(format!("fissile table: {err}")))?;
    Ok(TransportContext {
        geometry: Geometry::slab_x(50.0)?,
        materials: vec![toy::fissile_material()],
        tables: vec![table],
        source: SourceDist::Point {
            position: Point::new(25.0, 0.0, 0.0),
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: ENGINE_BATCHES,
            histories_per_batch: ENGINE_HISTORIES_PER_BATCH,
            seed: ENGINE_SEED,
        },
    })
}

fn engine_tallies() -> Vec<TallyRequest> {
    vec![
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::Collision,
        },
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 1,
                energy_bin: 0,
            },
            kind: EstimatorKind::SurfaceCurrent,
        },
    ]
}

fn run_one_engine_mode(
    label: &str,
    dispatch: DispatchOrder,
    iters: usize,
) -> Result<FixedSourceSummary, McError> {
    let ctx = engine_context()?;
    let tallies = engine_tallies();
    let cap = usize::try_from(ENGINE_HISTORIES_PER_BATCH)
        .map_err(|_| McError::Compaction("histories overflow".into()))?;
    let mut engine = EventEngine::with_capacity(cap);
    let opts = EventRunOptions {
        dispatch,
        cta_schedule: None,
    };

    let mut samples = Vec::with_capacity(iters);
    let mut last_summary: Option<FixedSourceSummary> = None;

    for run in 0..=iters {
        let t0 = Instant::now();
        let sum = engine
            .run_fixed_source_with_options(black_box(&ctx), &tallies, &opts)
            .map_err(|err| McError::Estimator(format!("engine run: {err}")))?;
        let dt = t0.elapsed();
        black_box(&sum);
        if run > 0 {
            samples.push(dt);
        }
        last_summary = Some(sum);
    }

    let med = median_duration(&mut samples);
    let sum = last_summary
        .ok_or_else(|| McError::Estimator("missing engine summary".into()))?;
    let t0_bits = sum.tallies.first().map_or(0, |r| r.mean.to_bits());
    let t1_bits = sum.tallies.get(1).map_or(0, |r| r.mean.to_bits());
    let t2_bits = sum.tallies.get(2).map_or(0, |r| r.mean.to_bits());
    println!(
        "  mode={label:<11} | n={ENGINE_HISTORIES} | med={:.3} ms ({:.2} k hist/s) \
         | leaked={} absorbed={} | bits=[0x{t0_bits:016x}, 0x{t1_bits:016x}, \
         0x{t2_bits:016x}]",
        duration_ms(med),
        k_per_sec_u64(ENGINE_HISTORIES, med),
        sum.leaked,
        sum.absorbed,
    );
    Ok(sum)
}

fn bench_event_engine(only_mode: Option<DispatchOrder>) -> Result<(), McError> {
    println!("=== 2. EventEngine 6-stage transport ({ENGINE_HISTORIES} histories) ===");
    let iters = 3_usize;
    match only_mode {
        Some(DispatchOrder::Stable) => {
            let _ = run_one_engine_mode("Stable", DispatchOrder::Stable, iters)?;
        }
        Some(DispatchOrder::ByEnergy) => {
            let _ = run_one_engine_mode("ByEnergy", DispatchOrder::ByEnergy, iters)?;
        }
        Some(DispatchOrder::ByLaneIndex) => {
            let _ =
                run_one_engine_mode("ByLaneIndex", DispatchOrder::ByLaneIndex, iters)?;
        }
        None => {
            let s_stable = run_one_engine_mode("Stable", DispatchOrder::Stable, iters)?;
            let s_energy =
                run_one_engine_mode("ByEnergy", DispatchOrder::ByEnergy, iters)?;
            let s_lane =
                run_one_engine_mode("ByLaneIndex", DispatchOrder::ByLaneIndex, iters)?;
            let bits = |s: &FixedSourceSummary| -> Vec<u64> {
                s.tallies.iter().map(|r| r.mean.to_bits()).collect()
            };
            if bits(&s_stable) != bits(&s_energy) || bits(&s_stable) != bits(&s_lane) {
                return Err(McError::Estimator(
                    "dispatch modes diverged bitwise in benchmark".into(),
                ));
            }
            println!(
                "  bitwise parity across Stable/ByEnergy/ByLaneIndex: EXACT (0 diff)"
            );
        }
    }
    Ok(())
}

// - canonical reduction benchmark section                                            - //

fn build_reduction_scratch(n_lanes: usize, n_tallies: usize) -> Vec<f64> {
    let mut scratch = Vec::with_capacity(n_lanes * n_tallies);
    for t in 0..n_tallies {
        let t_u32 = u32::try_from(t).unwrap_or(0);
        for i in 0..n_lanes {
            let i_u32 = u32::try_from(i).unwrap_or(0);
            let v = if i == 0 {
                1.0e16 + f64::from(t_u32) * 1.0e15
            } else if i == REDUCTION_BLOCK_SIZE {
                -1.0e16 - f64::from(t_u32) * 1.0e15
            } else {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                let frac = f64::from((i_u32.wrapping_mul(17) + t_u32 * 7) % 97);
                sign * (0.125 + frac * 1.0e-4)
            };
            scratch.push(v);
        }
    }
    scratch
}

fn bench_reductions() -> Result<(), McError> {
    println!(
        "=== 3. canonical_reduce_f64 & reduce_tallies ({REDUCE_LANES} x \
         {REDUCE_TALLIES}) ==="
    );
    let scratch = build_reduction_scratch(REDUCE_LANES, REDUCE_TALLIES);
    let row0 = scratch
        .get(..REDUCE_LANES)
        .ok_or_else(|| McError::Estimator("row0 slice error".into()))?;

    // 3a. canonical_reduce_f64 (single tally, 262_144 lanes).
    let canon_iters = 25_usize;
    let mut canon_times = Vec::with_capacity(canon_iters);
    let mut canon_val = 0.0_f64;
    for run in 0..=canon_iters {
        let t0 = Instant::now();
        canon_val = canonical_reduce_f64(black_box(row0))?;
        let dt = t0.elapsed();
        black_box(canon_val);
        if run > 0 {
            canon_times.push(dt);
        }
    }
    let med_canon = median_duration(&mut canon_times);
    let canon_gb_s = (f64::from(u32::try_from(REDUCE_LANES).unwrap_or(u32::MAX)) * 8.0)
        / (med_canon.as_secs_f64() * 1.0e9);
    println!(
        "  canonical_reduce_f64 ({REDUCE_LANES} lanes) | med={:.3} ms ({:.2} M/s, \
         {:.2} GB/s) | bits=0x{:016x}",
        duration_ms(med_canon),
        m_per_sec(REDUCE_LANES, med_canon),
        canon_gb_s,
        canon_val.to_bits(),
    );

    // 3b. reduce_tallies (262_144 lanes x 8 tallies, canonical ascending).
    let multi_iters = 9_usize;
    let total_elems = REDUCE_LANES * REDUCE_TALLIES;
    let mut multi_times = Vec::with_capacity(multi_iters);
    let mut multi_vals = Vec::new();
    for run in 0..=multi_iters {
        let t0 = Instant::now();
        multi_vals =
            reduce_tallies(black_box(&scratch), REDUCE_LANES, REDUCE_TALLIES, None)?;
        let dt = t0.elapsed();
        black_box(&multi_vals);
        if run > 0 {
            multi_times.push(dt);
        }
    }
    let med_multi = median_duration(&mut multi_times);
    let multi_gb_s = (f64::from(u32::try_from(total_elems).unwrap_or(u32::MAX)) * 8.0)
        / (med_multi.as_secs_f64() * 1.0e9);

    // Verify reversed CTA schedule matches bit-for-bit.
    let n_blocks = REDUCE_LANES.div_ceil(REDUCTION_BLOCK_SIZE);
    let rev_sched: Vec<usize> = (0..n_blocks).rev().collect();
    let rev_vals =
        reduce_tallies(&scratch, REDUCE_LANES, REDUCE_TALLIES, Some(&rev_sched))?;
    for (a, b) in multi_vals.iter().zip(&rev_vals) {
        if a.to_bits() != b.to_bits() {
            return Err(McError::Estimator(
                "reversed CTA schedule diverged bitwise".into(),
            ));
        }
    }
    let first_bits = multi_vals.first().map_or(0, |v| v.to_bits());
    let last_bits = multi_vals.last().map_or(0, |v| v.to_bits());
    println!(
        "  reduce_tallies ({REDUCE_LANES} x {REDUCE_TALLIES})   | med={:.3} ms \
         ({:.2} M/s, {:.2} GB/s) | t0=0x{first_bits:016x} t7=0x{last_bits:016x}",
        duration_ms(med_multi),
        m_per_sec(total_elems, med_multi),
        multi_gb_s,
    );
    Ok(())
}

// - main section                                                                     - //

fn main() -> Result<(), McError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut only: Option<String> = None;
    let mut i = 0_usize;
    while i < args.len() {
        if args.get(i).map(String::as_str) == Some("--only") {
            only = args.get(i + 1).cloned();
            i += 2;
        } else {
            i += 1;
        }
    }

    match only.as_deref() {
        Some("bank") => bench_particle_bank()?,
        Some("engine-stable") => bench_event_engine(Some(DispatchOrder::Stable))?,
        Some("engine-energy") => bench_event_engine(Some(DispatchOrder::ByEnergy))?,
        Some("engine-lane") => bench_event_engine(Some(DispatchOrder::ByLaneIndex))?,
        Some("reduce") => bench_reductions()?,
        _ => {
            bench_particle_bank()?;
            bench_event_engine(None)?;
            bench_reductions()?;
        }
    }
    Ok(())
}
