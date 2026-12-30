// SPDX-License-Identifier: MIT
//! Integration tests compiling both physics-agnostic core
//! `crates/atome-mc-cuda/kernels/{compact_queue,reduce_tallies}.cu` kernels
//! against `opgraph/cpp/expr_dag.h` (`-ffp-contract=off -Wall -Wextra -Werror`)
//! and asserting exact structural `ExprDag`, CTA-schedule, and 100%
//! mutation-kill equivalence against Rust mirrors.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "integration tests assert compilation, DAG identity, and mutation kills"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use atome_mc_opgraph::{
    Real64, compact_queue_mirror, reduce_tallies_mirror, with_fresh_arena,
};

// - harness compilation section                                                      - //

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

fn harness_is_fresh(bin: &Path, srcs: &[&Path], kernels: &Path) -> bool {
    let Some(bin_mtime) = file_mtime(bin) else {
        return false;
    };
    for src in srcs {
        match file_mtime(src) {
            Some(t) if t <= bin_mtime => {}
            _ => return false,
        }
    }
    let Ok(entries) = std::fs::read_dir(kernels) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("cu") {
            match file_mtime(&p) {
                Some(t) if t <= bin_mtime => {}
                _ => return false,
            }
        }
    }
    true
}

fn build_harness() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let kernels = root.join("../crates/atome-mc-cuda/kernels");
        assert!(
            kernels.is_dir(),
            "core CUDA kernels not found at {}",
            kernels.display()
        );
        let build_dir = root.join("build");
        std::fs::create_dir_all(&build_dir).expect("create opgraph/build");
        let bin = build_dir.join("opgraph_harness");
        let cpp = root.join("cpp/opgraph_harness.cpp");
        let inc_cpp = root.join("cpp");
        let expr_dag = inc_cpp.join("expr_dag.h");
        let shim = inc_cpp.join("cuda_host_shim.h");
        if harness_is_fresh(&bin, &[&cpp, &expr_dag, &shim], &kernels) {
            return bin;
        }
        let cxx = std::env::var("CXX").unwrap_or_else(|_| "clang++".to_owned());
        let status = Command::new(&cxx)
            .args([
                "-std=c++20",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
            ])
            .arg("-I")
            .arg(&inc_cpp)
            .arg("-I")
            .arg(&kernels)
            .arg(&cpp)
            .arg("-o")
            .arg(&bin)
            .status()
            .expect("invoke C++20 compiler");
        assert!(status.success(), "{cxx} compilation failed");
        bin
    })
    .clone()
}

fn run_cpp(subcmd: &str) -> BTreeMap<String, String> {
    static CACHE: OnceLock<Mutex<BTreeMap<String, BTreeMap<String, String>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = cache.lock().expect("opgraph cache mutex poisoned");
    if let Some(hit) = guard.get(subcmd) {
        return hit.clone();
    }
    let bin = build_harness();
    let out = Command::new(&bin)
        .arg(subcmd)
        .output()
        .expect("run opgraph_harness");
    assert!(
        out.status.success(),
        "opgraph_harness {subcmd} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("utf8 stdout");
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("OUT ") {
            let (name, expr) = rest.split_once(' ').expect("OUT line format");
            map.insert(name.to_owned(), expr.to_owned());
        } else if let Some(rest) = line.strip_prefix("MUT ") {
            let (name, val) = rest.split_once('=').expect("MUT line format");
            map.insert(format!("MUT:{name}"), val.to_owned());
        } else if let Some(rest) = line.strip_prefix("META ") {
            let (name, val) = rest.split_once(' ').expect("META line format");
            map.insert(format!("META:{name}"), val.to_owned());
        } else if let Some(rest) = line.strip_prefix("TRACE ") {
            let (name, trace) = rest.split_once(' ').expect("TRACE line format");
            map.insert(format!("TRACE:{name}"), trace.to_owned());
        }
    }
    guard.insert(subcmd.to_owned(), map.clone());
    map
}

// - equivalence tests section                                                        - //

#[test]
fn opgraph_compact_queue_permuted_matches_live_cu() {
    let got = run_cpp("compact_queue");
    with_fresh_arena(|| {
        let n = 600_u32;
        let queue_in: Vec<u32> = (0..n).map(|i| i * 3 + 1).collect();
        let keep: Vec<u8> = (0..n).map(|i| u8::from(((i * 7 + 3) % 5) < 2)).collect();
        let payload: Vec<Real64> = (0..n)
            .map(|i| Real64::input(&format!("cq_p_{i}"), f64::from(i) * 0.25))
            .collect();
        let out = compact_queue_mirror(&queue_in, &keep);
        let mut acc = Real64::constant(0.0);
        for &q in &out.queue_out {
            let lane = usize::try_from((q - 1) / 3).unwrap();
            acc += payload[lane];
        }
        let first_lane = usize::try_from((out.queue_out[0] - 1) / 3).unwrap();
        let last_lane =
            usize::try_from((*out.queue_out.last().unwrap() - 1) / 3).unwrap();
        assert_eq!(got["cq_sum"], acc.sexpr());
        assert_eq!(got["cq_first"], payload[first_lane].sexpr());
        assert_eq!(got["cq_last"], payload[last_lane].sexpr());
        let expected_meta = format!(
            "kept={},off0={},off256={},off512={},offN={},q0={},qLast={}",
            out.total_kept,
            out.offsets[0],
            out.offsets[256],
            out.offsets[512],
            out.offsets[600],
            out.queue_out[0],
            out.queue_out.last().unwrap()
        );
        assert_eq!(got["META:cq_meta"], expected_meta);
    });
}

#[test]
fn opgraph_reduce_tallies_permuted_matches_live_cu() {
    let got = run_cpp("reduce_tallies");
    with_fresh_arena(|| {
        let n_lanes = 600_usize;
        let n_tallies = 2_usize;
        let mut scratch = Vec::with_capacity(n_tallies * n_lanes);
        for t in 0..n_tallies {
            for i in 0..n_lanes {
                let factor = if t == 0 { 0.01 } else { -0.02 };
                let v = factor * f64::from(u32::try_from((i % 19) + 1).unwrap());
                scratch.push(Real64::input(&format!("rt_{t}_{i}"), v));
            }
        }
        let out = reduce_tallies_mirror(&scratch, n_lanes, n_tallies);
        assert_eq!(got["rt_0"], out[0].sexpr());
        assert_eq!(got["rt_1"], out[1].sexpr());
        assert_eq!(got["META:rt_meta"], "schedules=6,blocks=3,lanes=600");
    });
}

// - mutation kill tests section                                                      - //

/// Verifies 100% mutation-kill rate across the ExprDag core and both live
/// physics-agnostic `.cu` kernels (`8/8` mutations killed).
#[test]
fn opgraph_100_percent_mutation_kill_core_kernels() {
    let mut killed = 0_u32;
    let total_mutations = 8_u32;

    let neg = run_cpp("neg_mutations");
    for key in [
        "MUT:reassoc_diff",
        "MUT:mul_swap_diff",
        "MUT:fma_diff",
        "MUT:signed_zero_diff",
    ] {
        assert_eq!(neg[key], "1", "C++ ExprDag mutation {key} was not killed");
        killed += 1;
    }

    let cq = run_cpp("compact_queue");
    with_fresh_arena(|| {
        let n = 600_u32;
        let queue_in: Vec<u32> = (0..n).map(|i| i * 3 + 1).collect();
        let keep: Vec<u8> = (0..n).map(|i| u8::from(((i * 7 + 3) % 5) < 2)).collect();
        let payload: Vec<Real64> = (0..n)
            .map(|i| Real64::input(&format!("cq_p_{i}"), f64::from(i) * 0.25))
            .collect();
        let out = compact_queue_mirror(&queue_in, &keep);
        let mut ctrl = Real64::constant(0.0);
        for &q in &out.queue_out {
            ctrl += payload[usize::try_from((q - 1) / 3).unwrap()];
        }
        assert_eq!(cq["cq_sum"], ctrl.sexpr(), "compact_queue positive control");

        let mut rev = Real64::constant(0.0);
        for &q in out.queue_out.iter().rev() {
            rev += payload[usize::try_from((q - 1) / 3).unwrap()];
        }
        assert_ne!(cq["cq_sum"], rev.sexpr(), "compact_queue reversed order");
        killed += 1;

        let mut dropped = Real64::constant(0.0);
        for &q in &out.queue_out[..out.queue_out.len() - 1] {
            dropped += payload[usize::try_from((q - 1) / 3).unwrap()];
        }
        assert_ne!(cq["cq_sum"], dropped.sexpr(), "compact_queue dropped item");
        killed += 1;
    });

    let rt = run_cpp("reduce_tallies");
    with_fresh_arena(|| {
        let n_lanes = 600_usize;
        let mut row0 = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let v = 0.01 * f64::from(u32::try_from((i % 19) + 1).unwrap());
            row0.push(Real64::input(&format!("rt_0_{i}"), v));
        }
        let mut partials = Vec::with_capacity(3);
        for blk in 0..3 {
            let base = blk * 256;
            let count = (n_lanes - base).min(256);
            let mut acc = Real64::constant(0.0);
            for i in 0..count {
                acc += row0[base + i];
            }
            partials.push(acc);
        }
        let ctrl = Real64::constant(0.0) + partials[0] + partials[1] + partials[2];
        assert_eq!(rt["rt_0"], ctrl.sexpr(), "reduce_tallies positive control");

        let mut_rev = Real64::constant(0.0) + partials[2] + partials[1] + partials[0];
        assert_ne!(
            rt["rt_0"],
            mut_rev.sexpr(),
            "reduce_tallies reversed blocks"
        );
        killed += 1;

        let mut_tree =
            Real64::constant(0.0) + (partials[0] + (partials[1] + partials[2]));
        assert_ne!(rt["rt_0"], mut_tree.sexpr(), "reduce_tallies reassociated");
        killed += 1;
    });

    assert_eq!(killed, total_mutations, "expected 100% mutation kill");
}
