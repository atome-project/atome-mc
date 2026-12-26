# Security Policy (`atome-mc`)

## Supported Versions

| Version | Status |
| :--- | :--- |
| `0.1.x` | Supported (active scaffold & correctness fixes) |
| `< 0.1.0` | Unsupported |

## Reporting a Vulnerability

Please report security issues privately by emailing **contact@buzzybis.com**. Do **not** open a public GitHub issue or pull request for an unpatched vulnerability.

Include:
- Affected crate, module, kernel, or version (`0.1.x`).
- Minimal reproduction case (e.g., malformed geometry, ACE/HDF5 bundle, CLI input, or CUDA launch configuration).
- Impact assessment (memory safety, crash/DoS, silent transport corruption, or verification gate bypass).

We aim to acknowledge reports within **72 hours** and coordinate disclosure once a fix is verified.

## Security Scope & Safety Posture

- **Isolated `unsafe` boundary:**
  - `crates/atome-mc-kernel` enforces `#![forbid(unsafe_code)]` (`0` `unsafe` blocks, `0` `#[trusted]` methods).
  - Workspace lint sets `unsafe_code = "deny"`. Planned `unsafe` FFI is restricted strictly to HDF5 reading in `atome-mc-data` (`MC-2`) and CUDA driver calls in `atome-mc-cuda` (`MC-5`), each with scoped crate-level allows, `SAFETY:` banners, and sanitizer coverage.
- **In scope:** Panics, overflows, or unbounded loops on malformed geometry/grid/deck inputs; future HDF5/ACE parsing flaws on untrusted nuclear data; out-of-bounds GPU accesses or `CheckedLaunch` bypasses; bypasses of Rocq, Creusot, Kani, or `opgraph` verification gates.
- **Out of scope:** Physical nuclear reactor licensing/regulatory qualification (e.g., ASME NQA-1 / ISO 19443); defects in external system libraries (`libhdf5`, CUDA runtime/driver, GPU silicon); see [`doc/TCB-BOUNDARIES.md`](doc/TCB-BOUNDARIES.md).
