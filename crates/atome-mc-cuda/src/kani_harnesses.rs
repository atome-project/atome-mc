// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for physics-agnostic `atome-mc-cuda`.

use atome_mc_kernel::geometry::{Direction, Point};

use crate::bank::{
    BYTES_PER_NEUTRON, BankOps, CUDA_LANE_ALIGNMENT, MAX_BANK_CAPACITY,
    MAX_BYTES_PER_NEUTRON, Particle, ParticleBank, device_aligned_bytes,
};
use crate::launch::{
    BlockRule, CUDA_MAX_BLOCK_DIM, CheckedLaunch, DeviceLimits, GridRule, KernelSig,
    LaunchRegistry, Registry, grid_for_work, kernel_descriptor,
};
use crate::reduce::{canonical_reduce_f64, scheduled_reduce_f64};

// - launch validation harnesses section                                              - //

/// Real `grid_for_work`, `Registry::register`, and `CheckedLaunch::new`
/// overflow, zero-dimension, device-limit, and shared-memory rejection.
#[kani::proof]
#[kani::unwind(12)]
fn check_checked_launch_validate_bounds() {
    let n_items: u32 = kani::any();
    let block_sel: u8 = kani::any();
    kani::assume(block_sel < 6);
    let block: u32 = match block_sel {
        0 => 0,
        1 => 1,
        2 => 64,
        3 => 256,
        4 => CUDA_MAX_BLOCK_DIM,
        _ => CUDA_MAX_BLOCK_DIM + 1,
    };
    let g_res = grid_for_work(n_items, block);
    if n_items == 0 || block == 0 || block > CUDA_MAX_BLOCK_DIM {
        assert!(g_res.is_err());
    } else if let Ok(calc_grid) = g_res {
        assert!(calc_grid >= 1);
        assert!(calc_grid.checked_mul(block).is_some());
        assert!(u64::from(calc_grid) * u64::from(block) >= u64::from(n_items));
    }

    let grid: u32 = kani::any();
    let shared: u32 = kani::any();
    let device: u32 = kani::any();
    let sig = KernelSig {
        name: "custom_op",
        grid,
        block,
        shared_bytes: shared,
    };
    let mut reg = Registry::new();
    let reg_res = reg.register(sig.clone());
    let valid_sig = grid >= 1
        && block >= 1
        && block <= CUDA_MAX_BLOCK_DIM
        && grid.checked_mul(block).is_some();
    assert!(reg_res.is_ok() == valid_sig);
    if reg_res.is_ok() {
        let limits = DeviceLimits::cuda_baseline();
        let launch_res = CheckedLaunch::new(&reg, sig, device, &limits);
        let valid_launch = device < limits.device_count
            && grid <= limits.max_grid
            && block <= limits.max_block
            && shared <= limits.max_shared_bytes;
        assert!(launch_res.is_ok() == valid_launch);
    }
}

/// Real `BlockRule::accepts`, `GridRule::accepts`, and `Registry::register`
/// enforcement against embedded `KERNEL_CATALOG` descriptors.
#[kani::proof]
fn check_kernel_sig_rules_and_catalog() {
    let grid: u32 = kani::any();
    let block: u32 = kani::any();
    assert!(!BlockRule::Any.accepts(0));
    assert!(!BlockRule::Exact(256).accepts(0));
    assert!(BlockRule::Exact(256).accepts(block) == (block == 256));
    assert!(GridRule::SingleBlock.accepts(grid) == (grid == 1));
    assert!(GridRule::Any.accepts(grid) == (grid >= 1));

    let Some(desc) = kernel_descriptor("compact_queue_scan_blocks") else {
        kani::assert(false, "catalog must contain compact_queue_scan_blocks");
        return;
    };
    assert!(desc.block_rule == BlockRule::Exact(256));
    assert!(desc.grid_rule == GridRule::SingleBlock);

    let mut reg = Registry::new();
    let res = reg.register(KernelSig {
        name: "compact_queue_scan_blocks",
        grid,
        block,
        shared_bytes: 0,
    });
    assert!(res.is_ok() == (grid == 1 && block == 256));
}

// - particle bank harness section                                                    - //

/// Real `ParticleBank` `96 B/particle` SoA alignment and over-limit capacity rejection.
#[kani::proof]
#[kani::unwind(2)]
fn check_particle_bank_soa_alignment() {
    assert!(BYTES_PER_NEUTRON == 96 && BYTES_PER_NEUTRON <= MAX_BYTES_PER_NEUTRON);

    let cap_query: u32 = kani::any();
    if let Some(bytes) = device_aligned_bytes(cap_query) {
        assert!(bytes % CUDA_LANE_ALIGNMENT == 0);
        if let Ok(cap_usize) = usize::try_from(cap_query)
            && let Some(raw) = cap_usize.checked_mul(BYTES_PER_NEUTRON)
        {
            assert!(bytes >= raw);
        }
    }

    let too_big: u32 = kani::any();
    kani::assume(too_big > MAX_BANK_CAPACITY);
    assert!(ParticleBank::with_capacity(too_big).is_err());
}

/// Real `ParticleBank::push` atomic fail-closed validation and capacity bounds.
#[kani::proof]
fn check_particle_bank_push_and_capacity() {
    let Ok(mut bank) = ParticleBank::with_capacity(1) else {
        kani::assert(false, "unit-capacity bank must allocate");
        return;
    };
    let x: f64 = kani::any();
    let energy: f64 = kani::any();
    let weight: f64 = kani::any();
    let rng_stride: u64 = kani::any();
    let rng_ctr: u64 = kani::any();
    let rng_base: u64 = kani::any();
    let p = Particle {
        position: Point::new(x, 0.0, 0.0),
        direction: Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        energy,
        weight,
        material: 0,
        cell: 0,
        rng_base,
        rng_stride,
        rng_ctr,
    };
    let valid_p = x.is_finite()
        && energy.is_finite()
        && energy > 0.0
        && weight.is_finite()
        && weight > 0.0
        && rng_stride > 0
        && rng_ctr < rng_stride
        && rng_base.checked_add(rng_stride).is_some();
    let push_res = bank.push(&p);
    assert!(push_res.is_ok() == valid_p);
    if valid_p {
        assert!(bank.len() == 1);
        assert!(bank.push(&p).is_err());
        assert!(bank.get(0).is_some());
        assert!(bank.get(1).is_none());
    } else {
        assert!(bank.is_empty());
    }
}

// - canonical reduction harness section                                              - //

fn sym_reduce_val() -> f64 {
    let sel: u8 = kani::any();
    kani::assume(sel < 8);
    match sel {
        0 => 0.0,
        1 => -0.0,
        2 => 1.0e16,
        3 => -1.0e16,
        4 => 0.125,
        5 => f64::MAX,
        6 => f64::INFINITY,
        _ => f64::NAN,
    }
}

/// Real `canonical_reduce_f64` and `scheduled_reduce_f64` non-finite rejection
/// and schedule validation on symbolic IEEE-754 inputs.
#[kani::proof]
#[kani::unwind(6)]
fn check_canonical_reduce_bounds_and_schedule_invariance() {
    assert!(canonical_reduce_f64(&[]).is_err());

    let a = sym_reduce_val();
    let b = sym_reduce_val();
    let c = sym_reduce_val();
    let vals = [a, b, c];

    let canon = canonical_reduce_f64(&vals);
    let sched_ok = scheduled_reduce_f64(&vals, &[0]);
    // Corrupt schedules fail closed.
    assert!(scheduled_reduce_f64(&vals, &[]).is_err());
    assert!(scheduled_reduce_f64(&vals, &[1]).is_err());

    let inputs_finite = a.is_finite() && b.is_finite() && c.is_finite();
    if !inputs_finite {
        assert!(canon.is_err());
        assert!(sched_ok.is_err());
    } else if let Ok(v_canon) = canon {
        assert!(v_canon.is_finite());
        let Ok(v_sched) = sched_ok else {
            kani::assert(false, "valid schedule must match canonical reduction");
            return;
        };
        assert!(v_canon.to_bits() == v_sched.to_bits());
    } else {
        // Finite overflow to +/-Inf must fail closed identically on both paths.
        assert!(sched_ok.is_err());
    }
}
