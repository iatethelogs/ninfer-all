#include "models/mistral5/attention_placement.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using namespace ninfer::models::mistral5;
    constexpr std::uint64_t GiB     = 1ULL << 30;
    constexpr std::uint64_t context = 524288, slots = 2, fp8 = 656, bf16 = 1280;
    const std::uint64_t payload = context * slots * fp8 + (64ULL << 20);
    std::array<std::uint64_t, 5> room{10 * GiB, 10 * GiB, 10 * GiB, 10 * GiB, 10 * GiB};
    std::array<std::uint64_t, 8> payloads;
    payloads.fill(payload);
    const auto plan = distribute_attention(payloads, room, 8 * payload, 4 * GiB, 768ULL << 20);
    if (plan.moved != 8 * payload || room[0] != 10 * GiB ||
        std::ranges::count(plan.ranks, 0) != 0) {
        return 1;
    }
    for (int r = 1; r < 5; ++r) {
        if (std::ranges::count(plan.ranks, r) != 2 || room[r] < 4 * GiB) { return 2; }
    }

    // MTP's BF16 plane stays on the root. The eight target FP8 planes keep every byte.
    std::vector<std::size_t> ranks(plan.ranks.begin(), plan.ranks.end());
    ranks.push_back(0);
    std::vector<std::size_t> rows(8, fp8);
    rows.push_back(bf16);
    const auto layout = attention_cache_layout(ranks, rows, room.size());
    if (layout.rank_row_bytes[0] != bf16 ||
        std::accumulate(layout.rank_row_bytes.begin(), layout.rank_row_bytes.end(), 0ULL) !=
            8 * fp8 + bf16) {
        return 3;
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto first = layout.offsets[i] * context;
        const auto last  = first + rows[i] * context;
        if (last > layout.rank_row_bytes[ranks[i]] * context) { return 4; }
        for (std::size_t j = i + 1; j < rows.size(); ++j) {
            if (ranks[i] != ranks[j]) { continue; }
            const auto next = layout.offsets[j] * context;
            if (last > next) { return 5; }
        }
    }

    // Insufficient peers cannot pretend to hold a layer; explicit mode moves at least one
    // when feasible even if rank zero could have fit everything.
    std::array<std::uint64_t, 2> too_small{10 * GiB, 4 * GiB};
    if (distribute_attention(payloads, too_small, payload, 4 * GiB, GiB).moved) { return 6; }
    std::array<std::uint64_t, 2> enough{10 * GiB, 10 * GiB};
    const auto opt_in = distribute_attention(payloads, enough, 0, 4 * GiB, GiB);
    if (opt_in.moved != payload || opt_in.ranks.front() != 1) { return 7; }
    std::cout << "PASS Mistral 5 whole attention placement and 2 x 524288 FP8 layout\n";
    return 0;
}
