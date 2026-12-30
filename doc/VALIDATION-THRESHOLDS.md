# Validation Thresholds — `atome-mc`

Concrete numeric pass/fail gates per benchmark tier, pre-registered in
Paper 3 (`atome-articles/papers/atome-mc-an-event-based-blackwell-gpu-continuous-energy-monte-carlo-transport-engine-on-jeff-3-3-4-0.typ`) and binding on
every release. The oracle-promotion rule is summarized at the end.

**Accuracy rule (inherited from `atome-results`):** every accuracy gate
is the same as, or tighter than, the best published result for the same
quantity on a comparable system; where the reference is CPU OpenMC, the
comparison is code-to-code within combined statistical uncertainty
(2σ), and code-to-experiment gates use ICSBEP evaluation uncertainties.

## Tier 1 — ICSBEP fast spectrum (MC-4)

| Case | Reference | Acceptance gate |
| :--- | :--- | :--- |
| Jezebel (Pu-239) | ICSBEP eval. + CPU OpenMC 0.15.3 | `|Δk| ≤ 10 pcm` code-to-code; within eval. uncertainty code-to-experiment |
| Godiva (U-235) | same | same |
| Flattop | same | same |
| ZPPR | same | same |

Tier 1 is the **permanent, never-replaced anchor**: code-to-experiment
agreement cannot be substituted by internal code agreement.

## Tier 2 — Superphénix 9-state campaign (MC-6)

| Case set | Reference | Acceptance gate |
| :--- | :--- | :--- |
| hom: `cmp`, `c1d`, `nominal`, `cmp_void`, `cmp_ari`, `cmp_dop600`, `cmp_dop2500` | VPS OpenMC CE (σ ≤ 2–4 pcm) | `|Δρ| ≤ 2–4 pcm` (within 2σ) |
| het: `cmp_het` (ARO), `cmp_het_ari` (ARI), 271-pin form factors | VPS OpenMC CE (σ ≤ 4.5 pcm) | `|Δρ| ≤ 5 pcm`; pin-power RMS ≤ 0.5 % |

## Tier 3 — Fusion 14.1 MeV (MC-7)

| Case | Reference | Acceptance gate |
| :--- | :--- | :--- |
| D-T breeding blanket (LiPb / ceramic, W armor, Eurofer) | CPU OpenMC 0.15.3 (JEFF-4.0) | `|ΔTBR| ≤ 0.002`; nuclear heating ≤ 0.5 % |

## Performance targets (MC-6 — confirm by roofline before locking)

| Metric | Baseline (measured) | Target |
| :--- | :--- | :--- |
| Superphénix hom throughput | 13,400 active p/s (6-core Haswell VPS, OpenMC 0.15.3) | ≥ 1.34 M p/s (≥ 100×) on sm_120 |
| Superphénix het throughput | 3,252 active p/s | ≥ 325 k p/s (≥ 100×) |
| 9-state campaign wall time | 143.8 h | ≤ 1.5 h |
| Scaling | — | weak/strong over 10⁵–10⁸ bank; `ncu` DRAM/L2/warp characterization |

These are **targets**, not gates, until the MC-6 roofline
characterization confirms them (plan decision D3).

## Correctness gates (all milestones)

| Gate | Threshold |
| :--- | :--- |
| CPU↔GPU bitwise parity (fixed seeds) | 0 mismatches, no tolerance |
| Deterministic replay (same seed) | bit-identical track sequences |
| `compute-sanitizer` (memcheck/racecheck/initcheck) | clean |
| Style/lint gates | `make fmt-check`, `clippy -D warnings` green |

## Oracle-promotion rule (per domain, MC-7)

`atome-mc` may serve as sole oracle for a reactor domain only when:

1. Tier 1 experimental agreement is green;
2. Tier 2 dual-oracle divergence ≤ combined 2σ for N ≥ 3 consecutive
   releases;
3. the domain sits inside the validated envelope (fast spectrum,
   CSG/hex geometry, JEFF-3.3 data).

Outside the envelope, OpenMC (or another external code) remains the
oracle. ICSBEP experimental data and periodic OpenMC spot-checks are
permanent anchors and are never replaced.
