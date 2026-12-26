# opgraph/mirrors/ — Rust mirror crate (MC-5)

Pure-Rust mirrors of the six CUDA kernels, built on the same `ExprDag`
builder API as the C++ side. The mirror is the executable
specification the symbolic C++ compilation is compared against.

## Planned layout

```text
opgraph/mirrors/
├── Cargo.toml
├── src/
│   ├── lib.rs            # ExprDag builder + canonical serializer
│   ├── xs_lookup.rs
│   ├── advance_track.rs
│   ├── surface_cross.rs
│   ├── collision.rs
│   ├── compact_queue.rs
│   └── reduce_tallies.rs
└── tests/
    ├── dag_equivalence.rs     # C++ serialization vs Rust serialization
    ├── branch_traces.rs       # concrete branch-decision trace parity
    ├── cta_permutations.rs    # 40-schedule invariance suite
    └── mutations.rs           # negative-mutation suite (100% caught)
```

## Rules

- Mirrors use the same operation set as the C++ `Real64` scalar; the
  final op list is locked at MC-5 with the count checked in CI (the
  upstream lock pattern: 12 ops in proof-layering).
- Mirror code is `unsafe`-free and `panic`-free outside tests.
- Every mirror function documents which `.cu` kernel it mirrors.
- Mirrors are excluded from the main workspace (`opgraph/` builds on
  its own, like proof-layering's standalone opgraph).
