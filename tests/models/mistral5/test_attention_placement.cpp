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
    // Balanced mode: 32 GDP layers as in Nano. Each local GDP state contains its own
    // recurrent matrix and three-token convolution history, and every trail row has its
    // local stride rather than a global stride. Reuse the peer room after the FP8 placement.
    constexpr std::size_t state_stride =
        24 * 128 * 64 * 4 + 3 * (24 * 128 + 3 * 24 * (128 + 64)) * 2;
    constexpr std::uint64_t state_copies = 20;
    std::array<std::uint64_t, 32> gdps;
    gdps.fill((64ULL << 20) + state_copies * state_stride);
    const auto balanced =
        distribute_attention(gdps, room, balanced_target(gdps, room.size(), 0), 4 * GiB, GiB);
    if (std::ranges::count(balanced.ranks, 0) > 7 ||
        balanced.moved < balanced_target(gdps, room.size(), 0)) {
        return 8;
    }
    for (int r = 1; r < 5; ++r) {
        if (std::ranges::count(balanced.ranks, r) == 0 || room[r] < 4 * GiB) { return 9; }
    }
    std::vector<std::size_t> state_ranks(balanced.ranks.begin(), balanced.ranks.end());
    const auto state =
        attention_cache_layout(state_ranks, std::vector<std::size_t>(32, state_stride), 5);
    // MTP's previous hidden row is appended to the root, never interleaved into the peer state.
    constexpr std::size_t mtp = 3072 * 2;
    auto strides              = state.rank_row_bytes;
    const auto mtp_offset     = strides[0];
    strides[0] += mtp;
    const auto logical = std::accumulate(strides.begin(), strides.end(), 0ULL);
    if (logical != 32 * state_stride + mtp || mtp_offset % state_stride) { return 10; }
    // Model three verification rows and use distinct sentinels per layer/row. Recover the
    // canonical image from local row offsets and assert disjointness and rollback identity.
    constexpr std::size_t marker_stride = 3;
    auto layout_small =
        attention_cache_layout(state_ranks, std::vector<std::size_t>(32, marker_stride), 5);
    std::vector<std::vector<std::uint32_t>> local(5);
    for (std::size_t r = 0; r < local.size(); ++r) {
        local[r].resize(3 * layout_small.rank_row_bytes[r]);
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t layer = 0; layer < state_ranks.size(); ++layer) {
            const auto r      = state_ranks[layer];
            const auto offset = row * layout_small.rank_row_bytes[r] + layout_small.offsets[layer];
            if (offset + marker_stride > local[r].size()) { return 11; }
            for (std::size_t j = 0; j < marker_stride; ++j) {
                if (local[r][offset + j] != 0) { return 12; }
                local[r][offset + j] = std::uint32_t(1 + row * 96 + layer * marker_stride + j);
            }
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t layer = 0; layer < state_ranks.size(); ++layer) {
            const auto r      = state_ranks[layer];
            const auto offset = row * layout_small.rank_row_bytes[r] + layout_small.offsets[layer];
            for (std::size_t j = 0; j < marker_stride; ++j) {
                if (local[r][offset + j] != 1 + row * 96 + layer * marker_stride + j) { return 13; }
            }
        }
    }
    std::cout << "PASS Mistral 5 whole attention placement and 2 x 524288 FP8 layout; balanced GDP "
                 "state/trail layout\n";
    return 0;
}
