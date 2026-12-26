// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernel: reduce_tallies.cu.
// Canonical two-pass deterministic tally reduction matching Rocq
// L1_MC_Reduction.v (MC-RED-1):
//   Pass 1: coalesced 256-lane load + fixed ascending within-block sum.
//   Pass 2: fixed ascending block-index sum per tally.
// Zero atomicAdd; bit-invariant under all CTA arrival permutations
// (--fmad=false --ftz=false --prec-div=true --prec-sqrt=true).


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


// - kernels section                                                       - //

/*@
  context_everywhere n_lanes > 0 && n_tallies > 0 && n_blocks > 0
                  && blockDim.x == 256;
  requires \pointer(scratch, n_tallies * n_lanes, read)
        && \pointer(partials, n_tallies * n_blocks, write)
        && \pointer(block_status, n_tallies * n_blocks, write);
  ensures each CTA (tally, blk) stages 256 lanes via coalesced parallel loads
          into shared memory and writes strictly disjoint slot
          partials[tally * n_blocks + blk] and block_status[...] with zero
          atomics, invariant under all CTA arrival permutations;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void reduce_tallies_pass1(
    const atome_mc::f64* __restrict__ scratch,
    atome_mc::f64* __restrict__ partials,
    atome_mc::uint32_t* __restrict__ block_status,
    const atome_mc::uint32_t n_lanes,
    const atome_mc::uint32_t n_tallies,
    const atome_mc::uint32_t n_blocks)
{
    __shared__ atome_mc::f64 s_vals[256];

    if (n_blocks == 0U) {
        return;
    }

    const atome_mc::uint32_t tally = blockIdx.x / n_blocks;
    const atome_mc::uint32_t blk   = blockIdx.x % n_blocks;
    if (tally >= n_tallies) {
        return;
    }

    // Coalesced 256-thread parallel global load into shared memory.
    const atome_mc::uint32_t tid  = threadIdx.x;
    const atome_mc::uint32_t lane = blk * 256U + tid;
    atome_mc::f64            val  = 0.0;

    if (lane < n_lanes) {
        const atome_mc::uint64_t idx = static_cast<atome_mc::uint64_t>(tally)
                                           * static_cast<atome_mc::uint64_t>(
                                               n_lanes)
                                       + static_cast<atome_mc::uint64_t>(lane);
        val                          = atome_mc::ro_load(scratch + idx);
    }

    s_vals[tid] = val;
    __syncthreads();

    // Canonical Pass 1: fixed ascending lane order inside each 256-lane block
    // (L1_MC_Reduction.v MC-RED-1). In IEEE-754, any NaN or +/-Inf input
    // forces acc non-finite, so a single post-loop check validates all lanes.
    if (tid == 0U) {
        const atome_mc::uint64_t slot = static_cast<atome_mc::uint64_t>(tally)
                                            * static_cast<atome_mc::uint64_t>(
                                                n_blocks)
                                        + static_cast<atome_mc::uint64_t>(blk);
        const atome_mc::uint32_t base = blk * 256U;
        if (base >= n_lanes) {
            partials[slot]     = 0.0;
            block_status[slot] = atome_mc::k_err_empty_reduction;
            return;
        }

        const atome_mc::uint32_t rem   = n_lanes - base;
        const atome_mc::uint32_t count = (rem < 256U) ? rem : 256U;
        atome_mc::f64            acc   = 0.0;
        atome_mc::uint32_t       i     = 0U;

        for (; i + 4U <= count; i += 4U) {
            acc = acc + s_vals[i];
            acc = acc + s_vals[i + 1U];
            acc = acc + s_vals[i + 2U];
            acc = acc + s_vals[i + 3U];
        }
        for (; i < count; ++i) {
            acc = acc + s_vals[i];
        }

        atome_mc::uint32_t err = atome_mc::k_ok;
        if (!atome_mc::mc_isfinite(acc)) {
            err = atome_mc::k_err_nonfinite_output;
            for (atome_mc::uint32_t k = 0U; k < count; ++k) {
                if (!atome_mc::mc_isfinite(s_vals[k])) {
                    err = atome_mc::k_err_nonfinite_input;
                    break;
                }
            }
        }

        partials[slot]     = (err == atome_mc::k_ok) ? acc : 0.0;
        block_status[slot] = err;
    }
}

/*@
  context_everywhere n_tallies > 0 && blockDim.x > 0 && blockDim.x <= 256;
  requires \pointer(partials, n_tallies * n_blocks, read)
        && \pointer(block_status, n_tallies * n_blocks, read)
        && \pointer(out, n_tallies, write)
        && \pointer(status, n_tallies, write);
  ensures each CTA stages <= 256 block partials per chunk via coalesced
          parallel global loads into shared memory and writes strictly
          disjoint out[tally] and status[tally] in ascending block order;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void reduce_tallies(
    const atome_mc::f64* __restrict__ partials,
    const atome_mc::uint32_t* __restrict__ block_status,
    atome_mc::f64* __restrict__ out,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t n_lanes,
    const atome_mc::uint32_t n_tallies,
    const atome_mc::uint32_t n_blocks)
{
    __shared__ atome_mc::f64 s_partials[256];
    __shared__ atome_mc::uint32_t s_err[256];

    const atome_mc::uint32_t tid    = threadIdx.x;
    const atome_mc::uint32_t stride = (blockDim.x < 256U) ? blockDim.x : 256U;

    if (n_lanes == 0U || n_blocks == 0U) {
        for (atome_mc::uint32_t tally = blockIdx.x; tally < n_tallies;
             tally += gridDim.x) {
            if (tid == 0U) {
                out[tally]    = 0.0;
                status[tally] = atome_mc::k_err_empty_reduction;
            }
        }
        return;
    }

    // Canonical Pass 2: grid-stride over tallies with coalesced <= 256-chunk
    // shared-memory staging and strictly ascending block-index reduction.
    for (atome_mc::uint32_t tally = blockIdx.x; tally < n_tallies;
         tally += gridDim.x) {
        const atome_mc::uint64_t row   = static_cast<atome_mc::uint64_t>(tally)
                                         * static_cast<atome_mc::uint64_t>(
                                             n_blocks);
        atome_mc::f64            total = 0.0;
        atome_mc::uint32_t       err   = atome_mc::k_ok;

        for (atome_mc::uint32_t chunk_base = 0U; chunk_base < n_blocks;
             chunk_base += stride) {
            const atome_mc::uint32_t rem   = n_blocks - chunk_base;
            const atome_mc::uint32_t count = (rem < stride) ? rem : stride;

            if (tid < count) {
                const atome_mc::uint64_t slot =
                    row + static_cast<atome_mc::uint64_t>(chunk_base + tid);
                s_partials[tid] = atome_mc::ro_load(partials + slot);
                s_err[tid]      = atome_mc::ro_load(block_status + slot);
            }
            __syncthreads();

            if (tid == 0U && err == atome_mc::k_ok) {
                for (atome_mc::uint32_t i = 0U; i < count; ++i) {
                    if (s_err[i] != atome_mc::k_ok) {
                        err = s_err[i];
                        break;
                    }
                    const atome_mc::f64 partial = s_partials[i];
                    if (!atome_mc::mc_isfinite(partial)) {
                        err = atome_mc::k_err_nonfinite_input;
                        break;
                    }
                    total = total + partial;
                }
            }
            __syncthreads();
        }

        if (tid == 0U) {
            if (err == atome_mc::k_ok && !atome_mc::mc_isfinite(total)) {
                err = atome_mc::k_err_nonfinite_output;
            }
            out[tally]    = (err == atome_mc::k_ok) ? total : 0.0;
            status[tally] = err;
        }
    }
}
