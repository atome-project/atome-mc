// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for `atome-mc-cuda`.

use atome_mc_kernel::geometry::{Direction, Point};

use crate::bank::{
    BYTES_PER_NEUTRON, BankOps, CUDA_LANE_ALIGNMENT, MAX_BANK_CAPACITY,
    MAX_BYTES_PER_NEUTRON, Particle, ParticleBank, device_aligned_bytes,
};
use crate::launch::{
    BlockRule, CUDA_MAX_BLOCK_DIM, CheckedLaunch, DeviceLimits, GridRule, KernelSig,
    LaunchRegistry, Registry, grid_for_work, kernel_descriptor,
};
use crate::queues::{EventEngine, EventQueue, EventQueues, QueueOps};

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
        name: "xs_lookup",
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

/// Real `ParticleBank` `96 B/n` SoA alignment and over-limit capacity rejection.
#[kani::proof]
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

    // Over-limit capacity fails closed.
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

// - event queue harnesses section                                                    - //

/// Real `EventQueues::push_back`, `swap_queue`, `swap_all`, and
/// `compact_in_place` length and fail-closed invariants.
#[kani::proof]
#[kani::unwind(6)]
fn check_event_queues_push_swap_and_compact() {
    let lanes: [u32; 3] = [kani::any(), kani::any(), kani::any()];
    let keep: [bool; 3] = [kani::any(), kani::any(), kani::any()];
    let q = EventQueue::XsLookup;

    let mut eq = EventQueues::with_capacity(4);
    eq.push_back(q, &lanes);
    assert!(eq.lanes(q).is_empty());
    assert!(eq.back_lanes(q).len() == 3);

    eq.swap_queue(q);
    assert!(eq.lanes(q).len() == 3);
    assert!(eq.back_lanes(q).is_empty());

    // Keep-length mismatch fails closed.
    assert!(eq.compact_in_place(q, &[true, false]).is_err());
    assert!(eq.lanes(q).len() == 3);

    let Ok(kept) = eq.compact_in_place(q, &keep) else {
        kani::assert(false, "matching keep length must compact");
        return;
    };
    let expected = u32::from(keep[0]) + u32::from(keep[1]) + u32::from(keep[2]);
    assert!(kept == expected);
    assert!(eq.lanes(q).len() == usize::try_from(expected).unwrap_or(usize::MAX));
    assert!(eq.back_lanes(q).is_empty());

    eq.swap_all();
    assert!(eq.lanes(q).is_empty());
}

fn queue_from_u8(v: u8) -> EventQueue {
    match v {
        0 => EventQueue::XsLookup,
        1 => EventQueue::AdvanceTrack,
        2 => EventQueue::SurfaceCross,
        3 => EventQueue::Collision,
        _ => EventQueue::FissionBank,
    }
}

/// Real `EventQueue::allows_transition` and `EventEngine::route` transition
/// matrix enforcement across all symbolic `(from, to)` pairs.
#[kani::proof]
fn check_event_queue_state_machine_and_route() {
    let from_i: u8 = kani::any();
    let to_i: u8 = kani::any();
    kani::assume(from_i < 5 && to_i < 6);
    let from = queue_from_u8(from_i);
    let to = if to_i < 5 {
        Some(queue_from_u8(to_i))
    } else {
        None
    };

    let lane: u32 = kani::any();
    let mut engine = EventEngine::with_capacity(2);
    let res = engine.route(from, to, &[lane]);
    assert!(res.is_ok() == from.allows_transition(to));
    if res.is_ok() {
        match to {
            Some(dst) => {
                assert!(engine.lanes(dst).is_some_and(|l| l.len() == 1));
            }
            None => {
                assert!(engine.terminated_count() == 1);
            }
        }
    } else {
        assert!(engine.terminated_count() == 0);
    }
}
