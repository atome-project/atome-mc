// SPDX-License-Identifier: MIT

//! Reproducible host-emulation benchmarks and memory-footprint probe for
//! physics-agnostic `atome-mc-cuda` (zero external benchmark dependencies).
//!
//! Measures:
//! 1. [`ParticleBank`] `push` + `compact_into` at `65_536` and `262_144`
//!    particles with exact `bytes/particle` reporting.
//! 2. [`canonical_reduce_f64`] and [`reduce_tallies`] at `262_144` lanes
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
use atome_mc_cuda::reduce::{REDUCTION_BLOCK_SIZE, canonical_reduce_f64, reduce_tallies};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::{Direction, Point};

// - constants section                                                                - //

const BANK_SIZES: [u32; 2] = [65_536, 262_144];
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
        "  persistent SoA layout: {BYTES_PER_NEUTRON} B/particle \
         (budget <= {MAX_BYTES_PER_NEUTRON} B/particle)"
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

        let particles: Vec<Particle> = (0..n)
            .map(|i| {
                let f = f64::from(i);
                Particle {
                    position: Point::new(f * 1.0e-3, f * 2.0e-3, 0.0),
                    direction: dir.clone(),
                    energy: 1.0e5 + f * 10.0,
                    weight: 1.0,
                    material: i & 3,
                    cell: i & 7,
                    rng_base: u64::from(i) * 64,
                    rng_stride: 64,
                    rng_ctr: 0,
                }
            })
            .collect();

        let mut push_times = Vec::with_capacity(iters);
        let mut push_batch_times = Vec::with_capacity(iters);
        let mut compact_times = Vec::with_capacity(iters);
        let mut kept_last = 0_u32;

        for run in 0..(iters + 3) {
            let t0 = Instant::now();
            src.clear();
            for p in &particles {
                let _ = src.push(black_box(p))?;
            }
            let dt_push = t0.elapsed();

            let t1 = Instant::now();
            kept_last = src.compact_into(black_box(&keep), &mut dst)?;
            let dt_compact = t1.elapsed();
            black_box(dst.len());

            let tb = Instant::now();
            src.clear();
            let _ = src.push_batch(black_box(&particles))?;
            let dt_push_batch = tb.elapsed();

            if run >= 3 {
                push_times.push(dt_push);
                push_batch_times.push(dt_push_batch);
                compact_times.push(dt_compact);
            }
        }

        let med_push = median_duration(&mut push_times);
        let med_push_batch = median_duration(&mut push_batch_times);
        let med_compact = median_duration(&mut compact_times);
        let total = med_push + med_compact;
        let digest = f64_slice_xor_digest(dst.energy_slice());

        println!(
            "  n={n:<7} | host={host_b_per_n} B/p (dev_aligned={dev_bytes} B) \
             | push={:.3} ms ({:.2} M/s) \
             | compact_into={:.3} ms ({:.2} M/s) \
             | total={:.3} ms | kept={kept_last} | digest=0x{digest:016x}",
            duration_ms(med_push),
            m_per_sec(n_usize, med_push),
            duration_ms(med_compact),
            m_per_sec(n_usize, med_compact),
            duration_ms(total),
        );
        println!(
            "  n={n:<7} | push_batch={:.3} ms ({:.2} M/s)",
            duration_ms(med_push_batch),
            m_per_sec(n_usize, med_push_batch),
        );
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
        "=== 2. canonical_reduce_f64 & reduce_tallies ({REDUCE_LANES} x \
         {REDUCE_TALLIES}) ==="
    );
    let scratch = build_reduction_scratch(REDUCE_LANES, REDUCE_TALLIES);
    let row0 = scratch
        .get(..REDUCE_LANES)
        .ok_or_else(|| McError::Estimator("row0 slice error".into()))?;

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
        Some("reduce") => bench_reductions()?,
        _ => {
            bench_particle_bank()?;
            bench_reductions()?;
        }
    }
    Ok(())
}
