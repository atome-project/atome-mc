# atome-mc-cuda

Physics-agnostic deterministic CUDA substrate for `atome-mc`, shared across
domain solvers (`atome-nuclear/crates/atome-continuous-mc`, `atome-astro`).

## Architecture

Default builds are **100% pure Rust** (zero `unsafe`, zero nuclear or
`libhdf5` dependencies) and provide:

- **`bank`**: Fixed-capacity `SoA` `ParticleBank` (`96 B/particle <= 128
  B/particle`, 256-byte lane alignment, zero-allocation `clear()`, in-place
  `compact()`, and stack-chunked `compact_into()`).
- **`reduce`**: Canonical two-pass 256-lane `f64` reduction matching Rocq
  `L1_MC_Reduction.v` (`MC-RED-1`) and `kernels/reduce_tallies.cu`,
  bit-invariant under arbitrary CTA arrival schedules (`GOLDEN_REDUCE_1000_T0
  = 0x403507a786c22683`).
- **`launch`**: Fail-closed `CheckedLaunch`, extensible `Registry`, hardened
  `NVRTC_HARDENED_FLAGS` (`--std=c++20 --fmad=false --ftz=false
  --prec-div=true --prec-sqrt=true`), and embedded `.cu` contract auditing
  (`parse_cu_entry_points`, `strip_cu_comments`) covering `compact_queue.cu`
  and `reduce_tallies.cu`.
- **`driver`**: Dynamic `cudarc` driver/NVRTC FFI behind `--features cuda`,
  `GpuArch`/`GpuDeviceInfo` provenance, and SHA-256 `PtxDiskCache`.
- **`kernels/{compact_queue,reduce_tallies}.cu`**: Self-contained header-free
  C++20 `.cu` kernels with zero `atomicAdd` and balanced Faial `/*@ ... @*/`
  DRF contracts.

## Verification Commands

```bash
cargo check -p atome-mc --features cuda
cargo clippy -p atome-mc-cuda --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-mc-cuda --no-deps
cargo test -p atome-mc-cuda
cargo test -p atome-mc-cuda --features cuda
ATOME_REQUIRE_CXX=1 make opgraph
make faial-drf
```
