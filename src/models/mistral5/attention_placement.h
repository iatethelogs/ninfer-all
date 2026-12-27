#pragma once

// Host-only placement and layout for whole Mistral 5 attention layers.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5 {

struct AttentionPlacement {
    std::vector<int> ranks;
    std::uint64_t moved{};
};

// A nonzero payload is a whole target attention layer's stored weights and all its slots' KV.
// Keep the rank-specific remaining room for the subsequent head/MLP placement.
inline AttentionPlacement distribute_attention(std::span<const std::uint64_t> payloads,
                                               std::span<std::uint64_t> room, std::uint64_t target,
                                               std::uint64_t peer_floor, std::uint64_t workspace) {
    AttentionPlacement out{std::vector<int>(payloads.size(), 0)};
    std::vector<bool> used(room.size(), false);
    for (std::size_t i = 0; i < payloads.size() && (out.moved < target || !out.moved); ++i) {
        if (!payloads[i]) { continue; }
        std::size_t best        = 0;
        std::uint64_t best_left = 0;
        for (std::size_t r = 1; r < room.size(); ++r) {
            const auto cost = payloads[i] + (used[r] ? 0 : workspace);
            if (room[r] >= peer_floor + cost && room[r] - cost > best_left) {
                best      = r;
                best_left = room[r] - cost;
            }
        }
        if (!best) { continue; }
        room[best]   = best_left;
        used[best]   = true;
        out.ranks[i] = int(best);
        out.moved += payloads[i];
    }
    return out;
}

// A root that still owns routing, residuals, MTP and the head should keep no more than its
// equal share of the mixer's payload, subject to each peer's real capacity. Increase
// the target if the root needs more relief; keep the remainder on the root.
inline std::uint64_t balanced_target(std::span<const std::uint64_t> payloads, std::size_t ranks,
                                     std::uint64_t relief) {
    std::uint64_t total = 0;
    for (const auto payload : payloads) { total += payload; }
    if (ranks < 2) { return 0; }
    return std::max(relief, total - total / ranks);
}

struct AttentionCacheLayout {
    // Layer offset in row bytes, multiplied by context_rows to address its start.
    std::vector<std::size_t> offsets, rank_row_bytes;
};

// Each slot owns a different region on each rank; offsets of layers in that region are disjoint.
inline AttentionCacheLayout attention_cache_layout(std::span<const std::size_t> ranks,
                                                   std::span<const std::size_t> rows,
                                                   std::size_t devices) {
    if (ranks.size() != rows.size() || devices == 0) {
        throw std::invalid_argument("Mistral 5: invalid attention cache layout");
    }
    AttentionCacheLayout out{std::vector<std::size_t>(ranks.size()),
                             std::vector<std::size_t>(devices)};
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        auto& next     = out.rank_row_bytes.at(ranks[i]);
        out.offsets[i] = next;
        next += rows[i];
    }
    return out;
}

} // namespace ninfer::models::mistral5
