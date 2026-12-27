// SPDX-License-Identifier: MIT
// Symbolic ExprDag harness compiling both physics-agnostic core atome-mc CUDA
// C++20 kernels (`compact_queue.cu`, `reduce_tallies.cu`) with
// `atome_mc::f64 = opgraph::Real64`.

#include "cuda_host_shim.h"
#include "expr_dag.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>


// - types and math overrides section                                      - //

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
using f64      = opgraph::Real64;

}  // namespace atome_mc

#define ATOME_MC_CUDA_MATH_DEFINED
namespace atome_mc {

template <class T>
[[nodiscard]] __device__ __forceinline__ T ro_load(const T* ptr)
{
    return *ptr;
}

[[nodiscard]] __device__ __forceinline__ bool mc_isfinite(const f64 x)
{
    return opgraph::isfinite(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_fabs(const f64 x)
{
    return opgraph::fabs(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_log(const f64 x)
{
    return opgraph::log(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sqrt(const f64 x)
{
    return opgraph::sqrt(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sin(const f64 x)
{
    return opgraph::sin(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_cos(const f64 x)
{
    return opgraph::cos(x);
}

[[nodiscard]] __device__ __forceinline__ f64
mc_bits_to_f64(const uint64_t bits)
{
    return opgraph::Real64::from_bits(bits);
}

}  // namespace atome_mc

#define __restrict__
#include "compact_queue.cu"
#include "reduce_tallies.cu"
#undef __restrict__


// - subcommands section                                                   - //

static void run_compact_queue()
{
    opgraph::arena().reset();
    constexpr atome_mc::uint32_t kN      = 600U;
    constexpr atome_mc::uint32_t kBlocks = (kN + 255U) / 256U;

    std::vector<atome_mc::uint32_t> queue_in(kN);
    std::vector<atome_mc::uint8_t>  keep(kN);
    std::vector<atome_mc::f64>      payload(kN);
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        queue_in[i] = i * 3U + 1U;
        keep[i]     = static_cast<atome_mc::uint8_t>(((i * 7U + 3U) % 5U) < 2U
                                                         ? 1U
                                                         : 0U);
        payload[i]  = opgraph::Real64::input("cq_p_" + std::to_string(i),
                                             static_cast<double>(i) * 0.25);
    }

    const std::vector<std::vector<unsigned>> schedules = {
        {0U, 1U, 2U},
        {2U, 1U, 0U},
        {1U, 2U, 0U},
        {2U, 0U, 1U},
        {0U, 2U, 1U},
        {1U, 0U, 2U},
    };

    std::vector<atome_mc::uint32_t> ref_out;
    std::vector<atome_mc::uint32_t> ref_off;
    atome_mc::uint32_t              ref_kept = 0U;

    for (std::size_t s = 0U; s < schedules.size(); ++s) {
        std::vector<atome_mc::uint32_t> local_off(kN, 0U);
        std::vector<atome_mc::uint32_t> blk_tot(kBlocks, 0U);
        std::vector<atome_mc::uint32_t> blk_off(kBlocks, 0U);
        std::vector<atome_mc::uint32_t> status1(kN, 99U);
        atome_mc::uint32_t              total_kept  = 0U;
        atome_mc::uint32_t              scan_status = 99U;
        std::vector<atome_mc::uint32_t> queue_out(kN, 0xFFFFFFFFU);
        std::vector<atome_mc::uint32_t> offsets(kN + 1U, 0xFFFFFFFFU);
        std::vector<atome_mc::uint32_t> status3(kN, 99U);

        atome_mc_shim::launch_permuted_1d(schedules[s], kBlocks, 256U, [&] {
            compact_queue_block_scan(keep.data(),
                                     local_off.data(),
                                     blk_tot.data(),
                                     status1.data(),
                                     kN);
        });
        atome_mc_shim::launch_serial_1d(1U, 1U, [&] {
            compact_queue_scan_blocks(blk_tot.data(),
                                      blk_off.data(),
                                      &total_kept,
                                      &scan_status,
                                      kBlocks);
        });
        atome_mc_shim::launch_permuted_1d(schedules[s], kBlocks, 256U, [&] {
            compact_queue(queue_in.data(),
                          keep.data(),
                          local_off.data(),
                          blk_off.data(),
                          &total_kept,
                          queue_out.data(),
                          offsets.data(),
                          status3.data(),
                          kN);
        });

        if (scan_status != atome_mc::k_ok) {
            std::cerr << "FAIL: compact_queue scan_status != k_ok\n";
            std::exit(2);
        }
        queue_out.resize(total_kept);
        if (s == 0U) {
            ref_out  = queue_out;
            ref_off  = offsets;
            ref_kept = total_kept;
        } else if (queue_out != ref_out || offsets != ref_off
                   || total_kept != ref_kept) {
            std::cerr << "FAIL: compact_queue schedule permutation mismatch\n";
            std::exit(2);
        }
    }

    atome_mc::f64 acc = 0.0;
    for (atome_mc::uint32_t i = 0U; i < ref_kept; ++i) {
        const atome_mc::uint32_t lane = (ref_out[i] - 1U) / 3U;
        acc = acc + payload[lane];
    }
    std::cout << "OUT cq_sum " << acc.sexpr() << "\n";
    std::cout << "OUT cq_first " << payload[(ref_out[0] - 1U) / 3U].sexpr()
              << "\n";
    std::cout << "OUT cq_last "
              << payload[(ref_out[ref_kept - 1U] - 1U) / 3U].sexpr() << "\n";
    std::cout << "META cq_meta kept=" << ref_kept
              << ",off0=" << ref_off[0]
              << ",off256=" << ref_off[256]
              << ",off512=" << ref_off[512]
              << ",offN=" << ref_off[kN]
              << ",q0=" << ref_out[0]
              << ",qLast=" << ref_out[ref_kept - 1U] << "\n";
}

static void run_reduce_tallies()
{
    opgraph::arena().reset();
    constexpr atome_mc::uint32_t kLanes   = 600U;
    constexpr atome_mc::uint32_t kTallies = 2U;
    constexpr atome_mc::uint32_t kBlocks  = (kLanes + 255U) / 256U;
    constexpr atome_mc::uint32_t kGrid1   = kTallies * kBlocks;

    std::vector<atome_mc::f64> scratch(kTallies * kLanes);
    for (atome_mc::uint32_t t = 0U; t < kTallies; ++t) {
        for (atome_mc::uint32_t i = 0U; i < kLanes; ++i) {
            const double v = (t == 0U ? 0.01 : -0.02)
                             * static_cast<double>((i % 19U) + 1U);
            scratch[t * kLanes + i] = opgraph::Real64::input(
                "rt_" + std::to_string(t) + "_" + std::to_string(i), v);
        }
    }

    const std::vector<std::vector<unsigned>> schedules = {
        {0U, 1U, 2U, 3U, 4U, 5U},
        {5U, 4U, 3U, 2U, 1U, 0U},
        {2U, 0U, 4U, 1U, 5U, 3U},
        {3U, 5U, 1U, 4U, 0U, 2U},
        {1U, 3U, 5U, 0U, 2U, 4U},
        {4U, 2U, 0U, 5U, 3U, 1U},
    };

    std::vector<std::string> ref_sexpr(kTallies);
    for (std::size_t s = 0U; s < schedules.size(); ++s) {
        std::vector<atome_mc::f64>      partials(kTallies * kBlocks);
        std::vector<atome_mc::uint32_t> blk_status(kTallies * kBlocks, 99U);
        std::vector<atome_mc::f64>      out(kTallies);
        std::vector<atome_mc::uint32_t> status(kTallies, 99U);

        atome_mc_shim::launch_permuted_1d(schedules[s], kGrid1, 256U, [&] {
            reduce_tallies_pass1(scratch.data(),
                                 partials.data(),
                                 blk_status.data(),
                                 kLanes,
                                 kTallies,
                                 kBlocks);
        });
        const std::vector<unsigned> p2_sched = (s % 2U == 0U)
                                                   ? std::vector<unsigned>{0U,
                                                                           1U}
                                                   : std::vector<unsigned>{1U,
                                                                           0U};
        atome_mc_shim::launch_permuted_1d(p2_sched, kTallies, 256U, [&] {
            reduce_tallies(partials.data(),
                           blk_status.data(),
                           out.data(),
                           status.data(),
                           kLanes,
                           kTallies,
                           kBlocks);
        });

        for (atome_mc::uint32_t t = 0U; t < kTallies; ++t) {
            if (status[t] != atome_mc::k_ok) {
                std::cerr << "FAIL: reduce_tallies status != k_ok\n";
                std::exit(2);
            }
            const std::string sx = out[t].sexpr();
            if (s == 0U) {
                ref_sexpr[t] = sx;
            } else if (sx != ref_sexpr[t]) {
                std::cerr << "FAIL: reduce_tallies CTA permutation DAG drift\n";
                std::exit(2);
            }
        }
    }

    for (atome_mc::uint32_t t = 0U; t < kTallies; ++t) {
        std::cout << "OUT rt_" << t << " " << ref_sexpr[t] << "\n";
    }
    std::cout << "META rt_meta schedules=" << schedules.size()
              << ",blocks=" << kBlocks << ",lanes=" << kLanes << "\n";
}

static void run_neg_mutations()
{
    opgraph::arena().reset();
    const atome_mc::f64 a = opgraph::Real64::input("a", 1.5);
    const atome_mc::f64 b = opgraph::Real64::input("b", 2.25);
    const atome_mc::f64 c = opgraph::Real64::input("c", 0.75);

    const atome_mc::f64 ref_add = (a + b) + c;
    const atome_mc::f64 mut_re  = a + (b + c);
    const atome_mc::f64 ref_mul = a * b + c;
    const atome_mc::f64 mut_sw  = b * a + c;
    const atome_mc::f64 mut_fma = opgraph::fma(a, b, c);
    const atome_mc::f64 pos_z   = opgraph::Real64(0.0);
    const atome_mc::f64 neg_z   = opgraph::Real64(-0.0);

    std::cout << "MUT reassoc_diff="
              << (ref_add.sexpr() != mut_re.sexpr() ? "1" : "0") << "\n";
    std::cout << "MUT mul_swap_diff="
              << (ref_mul.sexpr() != mut_sw.sexpr() ? "1" : "0") << "\n";
    std::cout << "MUT fma_diff="
              << (ref_mul.sexpr() != mut_fma.sexpr() ? "1" : "0") << "\n";
    std::cout << "MUT signed_zero_diff="
              << (pos_z.sexpr() != neg_z.sexpr() ? "1" : "0") << "\n";
}


// - main section                                                          - //

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: opgraph_harness "
                     "<compact_queue|reduce_tallies|neg_mutations>\n";
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "compact_queue") {
        run_compact_queue();
    } else if (cmd == "reduce_tallies") {
        run_reduce_tallies();
    } else if (cmd == "neg_mutations") {
        run_neg_mutations();
    } else {
        std::cerr << "unknown command: " << cmd << "\n";
        return 1;
    }
    opgraph::arena().release();
    return 0;
}
