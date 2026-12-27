// SPDX-License-Identifier: MIT
// Host C++20 emulation and bit-exact verification harness compiling the two
// physics-agnostic core CUDA C++20 kernels directly from
// crates/atome-mc-cuda/kernels/{compact_queue,reduce_tallies}.cu
// under -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror.

#include "cuda_host_shim.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "../../crates/atome-mc-cuda/kernels/compact_queue.cu"
#include "../../crates/atome-mc-cuda/kernels/reduce_tallies.cu"


// - test utilities section                                                - //

namespace {

using atome_mc::uint32_t;
using atome_mc::uint64_t;
using atome_mc::uint8_t;

int g_checks = 0;
int g_failed = 0;

uint64_t f64_bits(const double x)
{
    return std::bit_cast<uint64_t>(x);
}

void require(const bool cond, const char* label)
{
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::cerr << "FAIL: " << label << "\n";
    }
}

void require_bits_eq(const double a, const double b, const char* label)
{
    ++g_checks;
    if (f64_bits(a) != f64_bits(b)) {
        ++g_failed;
        std::cerr << "FAIL BITS [" << label << "]: got 0x" << std::hex
                  << f64_bits(a) << " expected 0x" << f64_bits(b) << std::dec
                  << "\n";
    }
}

constexpr unsigned ceil_div(const unsigned n, const unsigned d)
{
    return (n + d - 1U) / d;
}

double scalar_canonical_reduce(const std::vector<double>& vals)
{
    const std::size_t   n_blocks = (vals.size() + 255U) / 256U;
    std::vector<double> partials(n_blocks, 0.0);
    for (std::size_t b = 0U; b < n_blocks; ++b) {
        const std::size_t start = b * 256U;
        const std::size_t end   = std::min(start + 256U, vals.size());
        double            acc   = 0.0;
        for (std::size_t i = start; i < end; ++i) {
            acc = acc + vals[i];
        }
        partials[b] = acc;
    }
    double total = 0.0;
    for (const double p : partials) {
        total = total + p;
    }
    return total;
}

std::vector<std::vector<unsigned>> build_s4_schedules()
{
    std::vector<unsigned>              perm{0U, 1U, 2U, 3U};
    std::vector<std::vector<unsigned>> out;
    out.reserve(24U);
    do {
        out.push_back(perm);
    } while (std::next_permutation(perm.begin(), perm.end()));
    return out;
}

std::vector<std::vector<unsigned>> build_grid6_schedules()
{
    return {
        {0U, 1U, 2U, 3U, 4U, 5U},
        {5U, 4U, 3U, 2U, 1U, 0U},
        {1U, 3U, 5U, 0U, 2U, 4U},
        {4U, 2U, 0U, 5U, 3U, 1U},
        {2U, 5U, 0U, 3U, 1U, 4U},
        {3U, 0U, 4U, 1U, 5U, 2U},
        {5U, 0U, 4U, 1U, 3U, 2U},
        {2U, 3U, 1U, 4U, 0U, 5U},
        {0U, 2U, 4U, 5U, 3U, 1U},
        {1U, 0U, 3U, 2U, 5U, 4U},
        {4U, 5U, 2U, 3U, 0U, 1U},
        {3U, 5U, 1U, 4U, 2U, 0U},
        {0U, 5U, 1U, 4U, 2U, 3U},
        {2U, 0U, 5U, 1U, 4U, 3U},
        {4U, 1U, 5U, 2U, 0U, 3U},
        {3U, 2U, 4U, 0U, 5U, 1U},
    };
}


// - compact_queue tests section                                           - //

void run_compact_with_schedule(const unsigned               n,
                               const std::vector<unsigned>& sched)
{
    const unsigned        n_blocks = ceil_div(n, 256U);
    std::vector<uint32_t> q_in(n);
    std::vector<uint8_t>  keep(n);
    std::vector<uint32_t> expected;
    std::vector<uint32_t> expected_offsets(n + 1U, 0U);
    uint32_t              acc = 0U;

    for (unsigned i = 0U; i < n; ++i) {
        q_in[i]             = 1000U + i * 3U;
        const uint8_t f     = static_cast<uint8_t>(((i * 37U + 11U) % 5U) < 2U);
        keep[i]             = f;
        expected_offsets[i] = acc;
        if (f == 1U) {
            expected.push_back(q_in[i]);
            ++acc;
        }
    }
    expected_offsets[n] = acc;

    std::vector<uint32_t> local_off(n, 0U);
    std::vector<uint32_t> blk_tot(n_blocks, 0U);
    std::vector<uint32_t> blk_off(n_blocks, 0U);
    std::vector<uint32_t> out_kept(1U, 0U);
    std::vector<uint32_t> scan_status(1U, 99U);
    std::vector<uint32_t> q_out(n, 0U);
    std::vector<uint32_t> offsets(n + 1U, 0U);
    std::vector<uint32_t> status(n, 99U);

    atome_mc_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
        compact_queue_block_scan(
            keep.data(), local_off.data(), blk_tot.data(), status.data(), n);
    });
    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        compact_queue_scan_blocks(blk_tot.data(),
                                  blk_off.data(),
                                  out_kept.data(),
                                  scan_status.data(),
                                  n_blocks);
    });
    atome_mc_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
        compact_queue(q_in.data(),
                      keep.data(),
                      local_off.data(),
                      blk_off.data(),
                      out_kept.data(),
                      q_out.data(),
                      offsets.data(),
                      status.data(),
                      n);
    });

    require(scan_status[0] == atome_mc::k_ok, "compact scan ok");
    require(out_kept[0] == acc, "compact kept count exact");
    require(offsets == expected_offsets, "compact offsets exact");
    q_out.resize(out_kept[0]);
    require(q_out == expected, "compact gathered lanes exact");
}

void test_compact_queue()
{
    for (const auto& s : build_s4_schedules()) {
        run_compact_with_schedule(1000U, s);
    }
    for (const auto& s : build_grid6_schedules()) {
        run_compact_with_schedule(1500U, s);
    }

    const std::vector<uint8_t> bad_keep{1U, 2U, 0U};
    std::vector<uint32_t>      local_off(3U, 0U);
    std::vector<uint32_t>      blk_tot(1U, 0U);
    std::vector<uint32_t>      status(3U, 0U);
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        compact_queue_block_scan(bad_keep.data(),
                                 local_off.data(),
                                 blk_tot.data(),
                                 status.data(),
                                 3U);
    });
    require(status[1] == atome_mc::k_err_bad_flag,
            "compact bad flag fail-closed");
}


// - reduce_tallies tests section                                          - //

std::vector<double> make_non_associative_lanes(const unsigned n_lanes,
                                               const unsigned tally)
{
    std::vector<double> v(n_lanes);
    for (unsigned i = 0U; i < n_lanes; ++i) {
        if (i == 0U) {
            v[i] = 1.0e16 + static_cast<double>(tally) * 1.0e15;
        } else if (i == 256U) {
            v[i] = -1.0e16 - static_cast<double>(tally) * 1.0e15;
        } else {
            const double sign = ((i % 3U) == 0U) ? -1.0 : 1.0;
            v[i] = sign
                   * (0.125
                      + static_cast<double>((i * 17U + tally * 7U) % 97U)
                            * 1.0e-4);
        }
    }
    return v;
}

void verify_reduce_schedule(const unsigned               n_lanes,
                            const unsigned               n_tallies,
                            const std::vector<unsigned>& block_sched,
                            const std::vector<double>&   scratch,
                            const std::vector<double>&   expected)
{
    const unsigned        n_blocks   = ceil_div(n_lanes, 256U);
    const unsigned        total_ctas = n_tallies * n_blocks;
    std::vector<unsigned> cta_sched;
    cta_sched.reserve(total_ctas);
    for (const unsigned b : block_sched) {
        for (unsigned t = 0U; t < n_tallies; ++t) {
            cta_sched.push_back(t * n_blocks + b);
        }
    }

    std::vector<double>   partials(total_ctas, 0.0);
    std::vector<uint32_t> blk_status(total_ctas, 99U);
    std::vector<double>   out(n_tallies, 0.0);
    std::vector<uint32_t> status(n_tallies, 99U);

    atome_mc_shim::launch_permuted_1d(cta_sched, total_ctas, 256U, [&] {
        reduce_tallies_pass1(scratch.data(),
                             partials.data(),
                             blk_status.data(),
                             n_lanes,
                             n_tallies,
                             n_blocks);
    });
    atome_mc_shim::launch_cta_1d(n_tallies, 256U, [&] {
        reduce_tallies(partials.data(),
                       blk_status.data(),
                       out.data(),
                       status.data(),
                       n_lanes,
                       n_tallies,
                       n_blocks);
    });

    for (unsigned t = 0U; t < n_tallies; ++t) {
        require(status[t] == atome_mc::k_ok, "reduce tally ok");
        require_bits_eq(out[t], expected[t], "reduce tally bit-exact");
    }
}

void test_reduce_tallies()
{
    const unsigned      n_tallies = 3U;
    std::vector<double> scratch4;
    std::vector<double> exp4;
    for (unsigned t = 0U; t < n_tallies; ++t) {
        const auto lanes = make_non_associative_lanes(1000U, t);
        exp4.push_back(scalar_canonical_reduce(lanes));
        scratch4.insert(scratch4.end(), lanes.begin(), lanes.end());
    }

    {
        const auto lanes0 = make_non_associative_lanes(1000U, 0U);
        double     p[4]   = {0.0, 0.0, 0.0, 0.0};
        for (unsigned b = 0U; b < 4U; ++b) {
            const unsigned end = std::min((b + 1U) * 256U, 1000U);
            for (unsigned i = b * 256U; i < end; ++i) {
                p[b] = p[b] + lanes0[i];
            }
        }
        const double fwd = (((0.0 + p[0]) + p[1]) + p[2]) + p[3];
        const double rev = (((0.0 + p[3]) + p[2]) + p[1]) + p[0];
        require(f64_bits(fwd) != f64_bits(rev),
                "reduce fixture is genuinely non-associative in fp64");
    }

    for (const auto& s : build_s4_schedules()) {
        verify_reduce_schedule(1000U, n_tallies, s, scratch4, exp4);
    }

    std::vector<double> scratch6;
    std::vector<double> exp6;
    for (unsigned t = 0U; t < n_tallies; ++t) {
        const auto lanes = make_non_associative_lanes(1500U, t);
        exp6.push_back(scalar_canonical_reduce(lanes));
        scratch6.insert(scratch6.end(), lanes.begin(), lanes.end());
    }
    for (const auto& s : build_grid6_schedules()) {
        verify_reduce_schedule(1500U, n_tallies, s, scratch6, exp6);
    }

    std::vector<double>   nan_scratch{1.0,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      2.0};
    std::vector<double>   partials(1U, 0.0);
    std::vector<uint32_t> blk_st(1U, 0U);
    std::vector<double>   out(1U, -1.0);
    std::vector<uint32_t> st(1U, 0U);
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies_pass1(
            nan_scratch.data(), partials.data(), blk_st.data(), 3U, 1U, 1U);
    });
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies(
            partials.data(), blk_st.data(), out.data(), st.data(), 3U, 1U, 1U);
    });
    require(st[0] == atome_mc::k_err_nonfinite_input,
            "reduce NaN input fail-closed");

    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies(
            partials.data(), blk_st.data(), out.data(), st.data(), 0U, 1U, 0U);
    });
    require(st[0] == atome_mc::k_err_empty_reduction,
            "reduce empty fail-closed");

    {
        constexpr unsigned  kBigLanes  = 66000U;
        constexpr unsigned  kBigBlocks = ceil_div(kBigLanes, 256U);
        const auto          big0 = make_non_associative_lanes(kBigLanes, 0U);
        const auto          big1 = make_non_associative_lanes(kBigLanes, 1U);
        std::vector<double> big_scratch;
        big_scratch.reserve(2U * kBigLanes);
        big_scratch.insert(big_scratch.end(), big0.begin(), big0.end());
        big_scratch.insert(big_scratch.end(), big1.begin(), big1.end());
        std::vector<double>   big_partials(2U * kBigBlocks, 0.0);
        std::vector<uint32_t> big_bst(2U * kBigBlocks, 99U);
        std::vector<double>   big_out(2U, 0.0);
        std::vector<uint32_t> big_st(2U, 99U);
        atome_mc_shim::launch_cta_1d(2U * kBigBlocks, 256U, [&] {
            reduce_tallies_pass1(big_scratch.data(),
                                 big_partials.data(),
                                 big_bst.data(),
                                 kBigLanes,
                                 2U,
                                 kBigBlocks);
        });
        atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
            reduce_tallies(big_partials.data(),
                           big_bst.data(),
                           big_out.data(),
                           big_st.data(),
                           kBigLanes,
                           2U,
                           kBigBlocks);
        });
        require(big_st[0] == atome_mc::k_ok && big_st[1] == atome_mc::k_ok,
                "reduce multi-chunk pass2 ok");
        require_bits_eq(big_out[0],
                        scalar_canonical_reduce(big0),
                        "reduce multi-chunk t0 bit-exact");
        require_bits_eq(big_out[1],
                        scalar_canonical_reduce(big1),
                        "reduce multi-chunk t1 bit-exact");
    }

    std::cout << "GOLDEN_REDUCE_1000_T0=0x" << std::hex << std::setw(16)
              << std::setfill('0') << f64_bits(exp4[0]) << std::dec << "\n";
}

}  // namespace


// - main section                                                          - //

int main()
{
    test_compact_queue();
    test_reduce_tallies();

    std::cout << "mc_cuda_emulation_test: " << g_checks << " checks, "
              << g_failed << " failed (2/2 core kernels, 40+40 CTA schedules)\n";
    return (g_failed == 0) ? 0 : 1;
}
