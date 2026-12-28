#pragma once

// Host-only placement and layout for whole Mistral 5 attention layers.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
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
                                               std::uint64_t peer_floor, std::uint64_t workspace,
                                               std::span<std::uint64_t> reserved = {}) {
    AttentionPlacement out{std::vector<int>(payloads.size(), 0)};
    std::vector<std::uint64_t> local;
    if (reserved.empty()) {
        local.assign(room.size(), 0);
        reserved = local;
    }
    if (reserved.size() != room.size()) {
        throw std::invalid_argument("Mistral 5: invalid per-rank workspace reservation");
    }
    // Place large layers first: a feasible large placement can be lost when small layers
    // have already fragmented the available per-rank budgets. Stable ties keep the result
    // deterministic for identical layers.
    std::vector<std::size_t> order(payloads.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, [&](auto a, auto b) { return payloads[a] > payloads[b]; });
    for (const auto i : order) {
        if (out.moved >= target && out.moved) { break; }
        if (!payloads[i]) { continue; }
        std::size_t best = 0;
        std::uint64_t best_left = 0;
        for (std::size_t r = 1; r < room.size(); ++r) {
            // DSA and GDP reuse the holder's projection scratch. Charge only the incremental
            // budget for a new kind of mixer, not two full allocations on the same rank.
            const auto extra = workspace > reserved[r] ? workspace - reserved[r] : 0;
            if (room[r] < peer_floor || payloads[i] > room[r] - peer_floor ||
                extra > room[r] - peer_floor - payloads[i]) { continue; }
            const auto left = room[r] - payloads[i] - extra;
            if (!best || left > best_left) {
                best = r;
                best_left = left;
            }
        }
        if (!best) { continue; }
        room[best] = best_left;
        reserved[best] = std::max(reserved[best], workspace);
        out.ranks[i] = int(best);
        out.moved += payloads[i];
    }
    return out;
}

struct CompactMixerPlacement {
    AttentionPlacement attention, gdp;
    std::vector<std::uint64_t> room;
};

// One remote mixer always incurs a root -> owner -> root round trip, even if adjacent
// layers share an owner. Move only enough whole mixers to relieve the root instead of
// forcing an equal byte share. Retain at least one of each kind in balanced mode. A
// mixer payload includes the weights and the state of ALL configured slots; a peer
// must additionally retain its shared workspace and expert-memory floor.
//
// Penalties: 0 = bidirectional P2P, 1 = asymmetric direct P2P, 2 = staged host.
// Prefer a wholly direct placement if feasible, then allow host fallback. Within each
// pass put the largest payloads first (most bytes relieved per round trip), and among
// adequate peers prefer the lower transport penalty and then the most remaining room.
// This is a conservative startup heuristic, not a latency or FLOP scheduler.
inline std::optional<CompactMixerPlacement>
compact_mixer_placement(std::span<const std::uint64_t> attention,
                        std::span<const std::uint64_t> gdp,
                        std::span<const std::uint64_t> room, std::uint64_t target,
                        std::uint64_t peer_floor, std::uint64_t attention_workspace,
                        std::uint64_t gdp_workspace, std::span<const std::uint8_t> penalties) {
    if (room.size() < 2 || room.size() != penalties.size() ||
        std::ranges::any_of(penalties, [](std::uint8_t p) { return p > 2; })) {
        throw std::invalid_argument("Mistral 5: invalid compact placement topology");
    }
    struct Candidate {
        std::size_t layer;
        std::uint64_t bytes, workspace;
        bool gdp;
    };
    std::vector<Candidate> order;
    const auto append = [&](std::span<const std::uint64_t> payloads, std::uint64_t workspace,
                            bool is_gdp) {
        for (std::size_t i = 0; i < payloads.size(); ++i) {
            if (payloads[i]) { order.push_back({i, payloads[i], workspace, is_gdp}); }
        }
    };
    append(attention, attention_workspace, false);
    append(gdp, gdp_workspace, true);
    std::ranges::stable_sort(order, [](const auto& a, const auto& b) { return a.bytes > b.bytes; });
    for (const std::uint8_t max_penalty : {std::uint8_t(1), std::uint8_t(2)}) {
        CompactMixerPlacement out{{std::vector<int>(attention.size(), 0)},
                                  {std::vector<int>(gdp.size(), 0)},
                                  {room.begin(), room.end()}};
        std::vector<std::uint64_t> reserved(room.size(), 0);
        const auto place = [&](const Candidate& c) {
            auto& plan = c.gdp ? out.gdp : out.attention;
            if (plan.ranks[c.layer]) { return false; }
            std::size_t best = 0;
            std::uint64_t best_left = 0;
            for (std::size_t r = 1; r < room.size(); ++r) {
                if (penalties[r] > max_penalty) { continue; }
                const auto extra = c.workspace > reserved[r] ? c.workspace - reserved[r] : 0;
                if (out.room[r] < peer_floor || c.bytes > out.room[r] - peer_floor ||
                    extra > out.room[r] - peer_floor - c.bytes) {
                    continue;
                }
                const auto left = out.room[r] - c.bytes - extra;
                if (!best || penalties[r] < penalties[best] ||
                    (penalties[r] == penalties[best] && left > best_left)) {
                    best = r;
                    best_left = left;
                }
            }
            if (!best) { return false; }
            out.room[best] = best_left;
            reserved[best] = std::max(reserved[best], c.workspace);
            plan.ranks[c.layer] = int(best);
            plan.moved += c.bytes;
            return true;
        };
        // Reserve one feasible mixer of each kind before filling the root's byte target.
        // On a fragmented peer layout the greedy heuristic can fail even if another
        // packing exists. No partial reservation escapes a failed attempt.
        for (const bool is_gdp : {false, true}) {
            for (const auto& c : order) {
                if (c.gdp == is_gdp && place(c)) { break; }
            }
        }
        if (!out.attention.moved || !out.gdp.moved) { continue; }
        for (const auto& c : order) {
            if (out.attention.moved + out.gdp.moved >= target) { break; }
            place(c);
        }
        if (out.attention.moved + out.gdp.moved >= target) { return out; }
    }
    return std::nullopt;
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

// Half-open byte ranges, with granule-aligned boundaries. Adjacent logical layers or
// planes may touch the same physical allocation; count/map that allocation only once.
struct CacheRange {
    std::size_t begin, end;
    bool operator==(const CacheRange&) const = default;
};

inline std::vector<CacheRange> cache_granules(std::vector<CacheRange> rows,
                                              std::size_t granule) {
    if (!granule) { throw std::invalid_argument("Mistral 5: zero cache granule"); }
    std::ranges::sort(rows, {}, &CacheRange::begin);
    std::vector<CacheRange> out;
    for (auto r : rows) {
        if (r.begin >= r.end) { continue; }
        r.begin -= r.begin % granule;
        const auto tail = r.end % granule;
        if (tail) { r.end += granule - tail; }
        if (!out.empty() && r.begin <= out.back().end) {
            out.back().end = std::max(out.back().end, r.end);
        } else {
            out.push_back(r);
        }
    }
    return out;
}

// New backing starts outside every already-committed granule. Their difference is also the
// rollback list: no failure on a later GPU may unmap a granule containing the prior history.
inline std::vector<CacheRange> cache_growth(std::span<const CacheRange> want,
                                            std::span<const CacheRange> have) {
    std::vector<CacheRange> out;
    std::size_t j = 0;
    for (auto r : want) {
        while (j < have.size() && have[j].end <= r.begin) { ++j; }
        auto k = j;
        while (k < have.size() && have[k].begin < r.end) {
            if (r.begin < have[k].begin) { out.push_back({r.begin, have[k].begin}); }
            r.begin = std::max(r.begin, have[k].end);
            if (r.begin >= r.end) { break; }
            ++k;
        }
        if (r.begin < r.end) { out.push_back(r); }
    }
    return out;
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
