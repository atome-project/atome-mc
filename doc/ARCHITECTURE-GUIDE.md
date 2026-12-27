# Architecture Guide — `atome-mc`

Visual walkthrough of the three-layer verification stack, the event-based GPU queue loop, the dual-ingestion / dual-oracle independence architecture, and CI gates. For theorem details and caveats, see [`PROOF-LAYERS.md`](PROOF-LAYERS.md), [`BRIDGE-MAP.md`](BRIDGE-MAP.md), [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md), and [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md).

---

## 1. Three-Layer Verification Stack

<div align="center">

```mermaid
flowchart TD
    CORE["Planned upstream reuse: atome-core (C2, C16, C17/C23, C19, C30 after 0.1.0 publish)"]
    L1["Layer 1: rocq/theories/ (AtomeMc, Rocq 9.3.1, Flocq 4.2.2, Interval 4.11.5)"]
    L1M["7 modules, 156 Qed., 84/84 audited theorems (72 closed + 12 Flocq stdlib-classical, 0 custom axioms)"]
    L2["Layer 2: crates/atome-mc-kernel/ (#![forbid(unsafe_code)]) + atome-mc-adapter"]
    L2M["Creusot 0.16 (185/185 proved [185/189 .coma], 99 non-derive, 83 contracted fns, 0/0 warn) + 19/19 symbolic Kani"]
    L3["Layer 3: opgraph/ (C++20 -ffp-contract=off -Werror) + 19-op ExprDag + Faial DRF"]
    L3M["2 core .cu kernels (5 __global__), 407 checks, 40+40 CTA, 3/3 ExprDag + 8/8 (100%) mutation-kill, 2/2 Faial"]
    BR["Seam check: scripts/check_bridge_map.sh (31 rows)"]
    TCB["Residual TCB: Rocq kernel, rustc/LLVM, Why3/SMT, CBMC, libhdf5, NVRTC"]

    CORE --> L2
    L1 --> L1M
    L1M --> BR
    BR --> L2
    BR --> L3
    L2 --> L2M
    L3 --> L3M
    L2M --> TCB
    L3M --> TCB
```

</div>

---

## 2. Event-Based SoA GPU Queue Loop (`MC-5`)

<div align="center">

```mermaid
flowchart TD
    INIT["Upload SoA particle bank (96 B/neutron <= 128 B/n budget, counter-based SplitMix64)"]
    XS["xs_lookup.cu (unionized energy grid binary search, C2)"]
    ADV["advance_track.cu (hybrid macro-surface + Woodcock delta-tracking)"]
    SC["surface_cross.cu (boundary/zone crossing, leak detection)"]
    COL["collision.cu (MF=4/5/6, URR prob tables, capture/scatter/fission)"]
    FB["fission_bank (secondary source banking for next power-iteration batch)"]
    CMP["compact_queue.cu (deterministic prefix-sum compaction, C16)"]
    RED["reduce_tallies.cu (fixed two-pass permutation-invariant reduction)"]
    CHK["CPU<->GPU bitwise parity gate (atome-mc-cuda/src/parity.rs)"]

    INIT --> XS
    XS --> ADV
    ADV --> SC
    ADV --> COL
    COL --> FB
    SC --> CMP
    COL --> CMP
    CMP --> XS
    COL --> RED
    SC --> RED
    RED --> CHK
```

</div>

---

## 3. Dual-Ingestion & Dual-Oracle Independence

<div align="center">

```mermaid
flowchart TD
    ENDF["JEFF-3.3 / JEFF-4.0 ENDF-6 tapes"]
    NDG["atome-ndgen (Schema 3.0.0-ce HDF5 + SHA-256, Hdf5BundleReader)"]
    ACE["Independent ASCII ACE ingestion (AsciiAceReader, offline verified)"]
    XV["PathCrossValidator: offline U-238/Fe-56 green; 8-nuclide JEFF-3.3 gate (MC-2)"]
    MC["atome-mc (CPU gold + Woodcock delta -> CUDA event-based)"]
    OM["CPU OpenMC 0.15.3 (external oracle)"]
    EXP["ICSBEP fast experiments (permanent anchor, Tier 1 builders ready)"]
    RES["atome-results dual-oracle C-E & --oracle promotion (MC-7)"]

    ENDF --> NDG
    ENDF --> ACE
    NDG --> XV
    ACE --> XV
    XV --> MC
    MC --> RES
    OM --> RES
    EXP --> MC
    EXP --> OM
```

</div>

---

## 4. CI Jobs & Required Gate

<div align="center">

```mermaid
flowchart TD
    PUSH["PR / Push"]
    J1["fast-checks (ubuntu + macos + HDF5): fmt, style, trusted, bridge, status-claims, clippy, doc-check, test (263), cuda-check"]
    J2["rocq-replay (ghcr.io/atome-project/rocq:9.3.1): switch 10/10, dune build, strict axioms, 84/84 assumptions, bridge"]
    J3["layer2 (ubuntu + HDF5): Kani 19/19 real-code symbolic (all 5 crates) + creusot-replay (185/185 proved, 0/0 warn)"]
    J4["opgraph + faial-drf: 2/2 .cu C++20 emulation (407 checks), 3/3 ExprDag (100% kill), 2/2 Faial DRF"]
    J5["hygiene (ubuntu): shellcheck, cargo-deny, cargo-machete"]
    J6["msrv (1.89.0 + HDF5) + windows-check (pure-Rust: kernel + adapter)"]
    GATE["ci-gate (single required status check)"]

    PUSH --> J1
    PUSH --> J2
    PUSH --> J3
    PUSH --> J4
    PUSH --> J5
    PUSH --> J6
    J1 --> GATE
    J2 --> GATE
    J3 --> GATE
    J4 --> GATE
    J5 --> GATE
    J6 --> GATE
```

</div>
