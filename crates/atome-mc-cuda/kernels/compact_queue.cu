// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernel: compact_queue.cu.
// Deterministic two-phase multi-block prefix-sum compaction matching
// atome-mc-kernel::compact::Compactor and Rocq L1_MC_Compaction.v (MC-COMP-1).
// Phase 1: per-CTA 256-lane Blelloch exclusive scan in shared memory.
// Phase 2: ascending block-partial scan.
// Phase 3: stable scatter with zero atomics and CTA arrival invariance.


// - types section                                                         - //

#ifndef ATOME_MC_CUDA_TYPES_DEFINED
#define ATOME_MC_CUDA_TYPES_DEFINED
namespace atome_mc {

using int8_t   = signed char;
using uint8_t  = unsigned char;
using int16_t  = short;
using uint16_t = unsigned short;
using int32_t  = int;
using uint32_t = unsigned int;
using int64_t  = long long;
using uint64_t = unsigned long long;
using f32      = float;
using f64      = double;

static_assert(sizeof(int8_t) == 1U && sizeof(uint8_t) == 1U);
static_assert(sizeof(int16_t) == 2U && sizeof(uint16_t) == 2U);
static_assert(sizeof(int32_t) == 4U && sizeof(uint32_t) == 4U);
static_assert(sizeof(int64_t) == 8U && sizeof(uint64_t) == 8U);
static_assert(sizeof(f32) == 4U && sizeof(f64) == 8U);

}  // namespace atome_mc
#endif


// - host shims section                                                    - //

#ifndef __CUDACC__
#ifndef ATOME_MC_CUDA_SHIMS_DEFINED
#define ATOME_MC_CUDA_SHIMS_DEFINED
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
namespace atome_mc_shim {

struct Dim3 {
    unsigned x;
    unsigned y;
    unsigned z;
};

}  // namespace atome_mc_shim
inline thread_local atome_mc_shim::Dim3 threadIdx{0U, 0U, 0U};
inline thread_local atome_mc_shim::Dim3 blockIdx{0U, 0U, 0U};
inline atome_mc_shim::Dim3              blockDim{1U, 1U, 1U};
inline atome_mc_shim::Dim3              gridDim{1U, 1U, 1U};
inline void                             __syncthreads() {}
#endif
#endif


// - math helpers section                                                  - //

#ifndef ATOME_MC_CUDA_MATH_DEFINED
#define ATOME_MC_CUDA_MATH_DEFINED
namespace atome_mc {

template <class T>
[[nodiscard]] __device__ __forceinline__ T ro_load(const T* ptr)
{
#ifdef __CUDACC__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

[[nodiscard]] __device__ __forceinline__ bool mc_isfinite(const f64 x)
{
#ifdef __CUDACC__
    return isfinite(x);
#else
    return __builtin_isfinite(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_fabs(const f64 x)
{
#ifdef __CUDACC__
    return fabs(x);
#else
    return __builtin_fabs(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_log(const f64 x)
{
#ifdef __CUDACC__
    return log(x);
#else
    return __builtin_log(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sqrt(const f64 x)
{
#ifdef __CUDACC__
    return sqrt(x);
#else
    return __builtin_sqrt(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sin(const f64 x)
{
#ifdef __CUDACC__
    return sin(x);
#else
    return __builtin_sin(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_cos(const f64 x)
{
#ifdef __CUDACC__
    return cos(x);
#else
    return __builtin_cos(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64
mc_bits_to_f64(const uint64_t bits)
{
#ifdef __CUDACC__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return __builtin_bit_cast(f64, bits);
#endif
}

}  // namespace atome_mc
#endif


// - status constants section                                              - //

#ifndef ATOME_MC_CUDA_CONSTANTS_DEFINED
#define ATOME_MC_CUDA_CONSTANTS_DEFINED
namespace atome_mc {

inline constexpr uint32_t k_ok                      = 0U;
inline constexpr uint32_t k_err_xs_grid             = 1U;
inline constexpr uint32_t k_err_xs_material         = 2U;
inline constexpr uint32_t k_err_xs_energy           = 3U;
inline constexpr uint32_t k_err_xs_values           = 4U;
inline constexpr uint32_t k_err_rng_exhausted       = 5U;
inline constexpr uint32_t k_err_majorant            = 6U;
inline constexpr uint32_t k_err_invalid_zone        = 7U;
inline constexpr uint32_t k_err_crossing_budget     = 8U;
inline constexpr uint32_t k_err_invalid_hit         = 9U;
inline constexpr uint32_t k_err_collision_budget    = 10U;
inline constexpr uint32_t k_err_invalid_xs          = 11U;
inline constexpr uint32_t k_err_invalid_nu          = 12U;
inline constexpr uint32_t k_err_fission_unsupported = 13U;
inline constexpr uint32_t k_err_bad_flag            = 14U;
inline constexpr uint32_t k_err_overflow            = 15U;
inline constexpr uint32_t k_err_nonfinite_input     = 16U;
inline constexpr uint32_t k_err_nonfinite_output    = 17U;
inline constexpr uint32_t k_err_empty_reduction     = 18U;

inline constexpr uint32_t k_route_terminated    = 0U;
inline constexpr uint32_t k_route_surface_cross = 1U;
inline constexpr uint32_t k_route_collision     = 2U;
inline constexpr uint32_t k_route_xs_lookup     = 3U;
inline constexpr uint32_t k_route_fission_bank  = 4U;

inline constexpr uint32_t k_block_size = 256U;

}  // namespace atome_mc
#endif


// - scan helpers section                                                  - //

namespace atome_mc {

// Bank-conflict-free shared-memory index padding for 32-bank NVIDIA SMEM:
// maps 0..255 into 0..262 inside a 264-element shared array.
[[nodiscard]] __device__ __forceinline__ uint32_t
smem_pad_idx(const uint32_t idx)
{
    return idx + (idx >> 5U);
}

}  // namespace atome_mc


// - kernels section                                                       - //

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(keep, n, read)
        && \pointer(local_offsets, n, write)
        && \pointer(block_totals, gridDim.x, write)
        && \pointer(status, n, write);
  ensures each block b writes strictly disjoint local_offsets[b*256..b*256+256)
          and block_totals[b], invariant under CTA arrival permutations;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void compact_queue_block_scan(
    const atome_mc::uint8_t* __restrict__ keep,
    atome_mc::uint32_t* __restrict__ local_offsets,
    atome_mc::uint32_t* __restrict__ block_totals,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = threadIdx.x;
    const atome_mc::uint32_t gid = blockIdx.x * 256U + tid;

    atome_mc::uint32_t val = 0U;
    if (gid < n) {
        const atome_mc::uint8_t flag = atome_mc::ro_load(keep + gid);
        if (flag > 1U) {
            status[gid] = atome_mc::k_err_bad_flag;
        } else {
            val         = static_cast<atome_mc::uint32_t>(flag);
            status[gid] = atome_mc::k_ok;
        }
    }

#ifdef __CUDACC__
    // GPU fast path: warp-level __ballot_sync + __popc (single __syncthreads,
    // zero bank conflicts, bit-identical exclusive prefix sums to Blelloch).
    __shared__ atome_mc::uint32_t s_warp_totals[8];

    const atome_mc::uint32_t warp_id   = tid >> 5U;
    const atome_mc::uint32_t lane_id   = tid & 31U;
    const atome_mc::uint32_t ballot    = __ballot_sync(0xFFFFFFFFU, val != 0U);
    const atome_mc::uint32_t lane_mask = (1U << lane_id) - 1U;
    const atome_mc::uint32_t warp_off  = static_cast<atome_mc::uint32_t>(
        __popc(ballot & lane_mask));
    const atome_mc::uint32_t warp_total = static_cast<atome_mc::uint32_t>(
        __popc(ballot));

    if (lane_id == 0U) {
        s_warp_totals[warp_id] = warp_total;
    }
    __syncthreads();

    atome_mc::uint32_t warp_prefix = 0U;
    for (atome_mc::uint32_t w = 0U; w < warp_id; ++w) {
        warp_prefix += s_warp_totals[w];
    }
    if (tid == 0U) {
        atome_mc::uint32_t blk_sum = 0U;
        for (atome_mc::uint32_t w = 0U; w < 8U; ++w) {
            blk_sum += s_warp_totals[w];
        }
        block_totals[blockIdx.x] = blk_sum;
    }
    if (gid < n) {
        local_offsets[gid] = warp_prefix + warp_off;
    }
#else
    // Bank-conflict-free 264-element padded Blelloch exclusive prefix scan.
    __shared__ atome_mc::uint32_t s_data[264];

    s_data[atome_mc::smem_pad_idx(tid)] = val;
    __syncthreads();

    for (atome_mc::uint32_t stride = 1U; stride < 256U; stride <<= 1U) {
        const atome_mc::uint32_t idx = (tid + 1U) * (stride << 1U) - 1U;
        if (idx < 256U) {
            const atome_mc::uint32_t ai = atome_mc::smem_pad_idx(idx - stride);
            const atome_mc::uint32_t bi = atome_mc::smem_pad_idx(idx);
            s_data[bi] += s_data[ai];
        }
        __syncthreads();
    }

    if (tid == 0U) {
        const atome_mc::uint32_t last_idx = atome_mc::smem_pad_idx(255U);
        block_totals[blockIdx.x]          = s_data[last_idx];
        s_data[last_idx]                  = 0U;
    }
    __syncthreads();

    for (atome_mc::uint32_t stride = 128U; stride >= 1U; stride >>= 1U) {
        const atome_mc::uint32_t idx = (tid + 1U) * (stride << 1U) - 1U;
        if (idx < 256U) {
            const atome_mc::uint32_t ai = atome_mc::smem_pad_idx(idx - stride);
            const atome_mc::uint32_t bi = atome_mc::smem_pad_idx(idx);
            const atome_mc::uint32_t left = s_data[ai];
            s_data[ai]                    = s_data[bi];
            s_data[bi] += left;
        }
        __syncthreads();
    }

    if (gid < n) {
        local_offsets[gid] = s_data[atome_mc::smem_pad_idx(tid)];
    }
#endif
}

/*@
  context_everywhere n_blocks > 0 && gridDim.x == 1;
  requires \pointer(block_totals, n_blocks, read)
        && \pointer(block_offsets, n_blocks, write)
        && \pointer(out_kept, 1, write)
        && \pointer(scan_status, 1, write);
  ensures thread 0 computes ascending block-order exclusive prefix sums
          without overflow or atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void compact_queue_scan_blocks(
    const atome_mc::uint32_t* __restrict__ block_totals,
    atome_mc::uint32_t* __restrict__ block_offsets,
    atome_mc::uint32_t* __restrict__ out_kept,
    atome_mc::uint32_t* __restrict__ scan_status,
    const atome_mc::uint32_t n_blocks)
{
#ifdef __CUDACC__
#define SMEM_PAD(i) ((i) + ((i) >> 5U))
    __shared__ atome_mc::uint64_t s_vals[264];
    if (blockIdx.x != 0U) {
        return;
    }

    const atome_mc::uint32_t tid    = threadIdx.x;
    atome_mc::uint64_t       acc    = 0ULL;
    bool                     failed = false;

    for (atome_mc::uint32_t base = 0U; base < n_blocks; base += 256U) {
        const atome_mc::uint32_t rem   = n_blocks - base;
        const atome_mc::uint32_t count = (rem < 256U) ? rem : 256U;
        const atome_mc::uint64_t v =
            (tid < count)
                ? static_cast<atome_mc::uint64_t>(
                      atome_mc::ro_load(block_totals + (base + tid)))
                : 0ULL;
        s_vals[SMEM_PAD(tid)] = v;
        __syncthreads();

        for (atome_mc::uint32_t s = 1U; s < 256U; s <<= 1U) {
            const atome_mc::uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
            if (idx < 256U) {
                s_vals[SMEM_PAD(idx)] += s_vals[SMEM_PAD(idx - s)];
            }
            __syncthreads();
        }

        const atome_mc::uint64_t chunk_sum = s_vals[SMEM_PAD(255U)];
        const bool               ovf =
            (chunk_sum > 0xFFFFFFFFULL) || (acc > (0xFFFFFFFFULL - chunk_sum));
        if (ovf) {
            if (tid == 0U) {
                scan_status[0] = atome_mc::k_err_overflow;
                out_kept[0]    = 0U;
            }
            failed = true;
            break;
        }
        __syncthreads();

        if (tid == 0U) {
            s_vals[SMEM_PAD(255U)] = 0ULL;
        }
        __syncthreads();

        for (atome_mc::uint32_t s = 128U; s >= 1U; s >>= 1U) {
            const atome_mc::uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
            if (idx < 256U) {
                const atome_mc::uint64_t left = s_vals[SMEM_PAD(idx - s)];
                s_vals[SMEM_PAD(idx - s)]     = s_vals[SMEM_PAD(idx)];
                s_vals[SMEM_PAD(idx)] += left;
            }
            __syncthreads();
        }

        if (tid < count) {
            block_offsets[base + tid] =
                static_cast<atome_mc::uint32_t>(acc + s_vals[SMEM_PAD(tid)]);
        }
        acc += chunk_sum;
        __syncthreads();
    }

    if (!failed && tid == 0U) {
        out_kept[0]    = static_cast<atome_mc::uint32_t>(acc);
        scan_status[0] = atome_mc::k_ok;
    }
#undef SMEM_PAD
#else
    if (blockIdx.x != 0U || threadIdx.x != 0U) {
        return;
    }

    atome_mc::uint32_t acc = 0U;
    for (atome_mc::uint32_t b = 0U; b < n_blocks; ++b) {
        const atome_mc::uint32_t count = atome_mc::ro_load(block_totals + b);
        if (count > (0xFFFFFFFFU - acc)) {
            scan_status[0] = atome_mc::k_err_overflow;
            out_kept[0]    = 0U;
            return;
        }
        block_offsets[b] = acc;
        acc += count;
    }
    out_kept[0]    = acc;
    scan_status[0] = atome_mc::k_ok;
#endif
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(queue_in, n, read)
        && \pointer(keep, n, read)
        && \pointer(local_offsets, n, read)
        && \pointer(block_offsets, gridDim.x, read)
        && \pointer(total_kept, 1, read)
        && \pointer(queue_out, n, write)
        && \pointer(offsets, n + 1, write)
        && \pointer(status, n, write);
  ensures each thread gid writes strictly disjoint offsets[gid] and, when
          keep[gid] == 1, unique queue_out[offsets[gid]] with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void compact_queue(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::uint8_t* __restrict__ keep,
    const atome_mc::uint32_t* __restrict__ local_offsets,
    const atome_mc::uint32_t* __restrict__ block_offsets,
    const atome_mc::uint32_t* __restrict__ total_kept,
    atome_mc::uint32_t* __restrict__ queue_out,
    atome_mc::uint32_t* __restrict__ offsets,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t gid = blockIdx.x * 256U + threadIdx.x;
    if (gid >= n) {
        return;
    }

    const atome_mc::uint8_t flag = atome_mc::ro_load(keep + gid);
    if (flag > 1U) {
        status[gid] = atome_mc::k_err_bad_flag;
        return;
    }

    const atome_mc::uint32_t global_off = atome_mc::ro_load(block_offsets
                                                            + blockIdx.x)
                                          + atome_mc::ro_load(local_offsets
                                                              + gid);

    offsets[gid] = global_off;
    if (flag == 1U) {
        queue_out[global_off] = atome_mc::ro_load(queue_in + gid);
    }
    if (gid == 0U) {
        offsets[n] = atome_mc::ro_load(total_kept);
    }
    status[gid] = atome_mc::k_ok;
}
