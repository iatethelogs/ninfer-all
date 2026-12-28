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

// DSA-only placement: do not introduce a GDP hop to satisfy a byte budget. One
// whole target DSA must reside off the root in explicit layers mode (even when
// the estimate needs no relief); its independent full-slot cache follows it.
// For the uniform target layers of Nano/Flash, largest first reaches the lower
// bound ceil(target / payload), if the peer capacities allow it. Non-uniform
// payloads can fragment that greedy packing: try a bounded search at startup,
// keeping the fastest transport class possible before considering host staging.
// A failed search is not a partial reservation; the caller retains its legacy
// allocation fallback, which is independently checked by the executor.
inline std::optional<AttentionPlacement>
compact_attention_placement(std::span<const std::uint64_t> payloads,
                            std::span<std::uint64_t> room, std::uint64_t target,
                            std::uint64_t peer_floor, std::uint64_t workspace,
                            std::span<const std::uint8_t> penalties) {
    if (room.size() < 2 || room.size() != penalties.size() ||
        std::ranges::any_of(penalties, [](std::uint8_t p) { return p > 2; })) {
        throw std::invalid_argument("Mistral 5: invalid compact attention topology");
    }
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < payloads.size(); ++i) {
        if (payloads[i]) { order.push_back(i); }
    }
    if (order.empty()) { return std::nullopt; }
    std::ranges::stable_sort(order, [&](auto a, auto b) { return payloads[a] > payloads[b]; });
    target = std::max<std::uint64_t>(1, target);
    std::size_t minimum = 0;
    for (auto need = target; minimum < order.size();) {
        const auto bytes = payloads[order[minimum++]];
        if (bytes >= need) { break; }
        need -= bytes;
        if (minimum == order.size()) { return std::nullopt; }
    }
    for (const std::uint8_t tier : {std::uint8_t(0), std::uint8_t(1), std::uint8_t(2)}) {
        // Charge workspace once per occupied holder. Preference between eligible
        // peers favors the fastest link and then leaves the expert cache as evenly
        // supplied with remaining VRAM as possible.
        std::vector<std::uint64_t> capacity(room.size());
        for (std::size_t r = 1; r < room.size(); ++r) {
            if (penalties[r] <= tier && room[r] >= peer_floor && room[r] - peer_floor >= workspace) {
                capacity[r] = room[r] - peer_floor - workspace;
            }
        }
        AttentionPlacement greedy{std::vector<int>(payloads.size(), 0)};
        std::size_t used = 0;
        auto left = capacity;
        const auto candidates = [&](auto bytes, const auto& remaining) {
            std::vector<std::size_t> ranks;
            for (std::size_t r = 1; r < remaining.size(); ++r) {
                if (remaining[r] >= bytes) { ranks.push_back(r); }
            }
            std::ranges::stable_sort(ranks, [&](auto a, auto b) {
                return penalties[a] != penalties[b] ? penalties[a] < penalties[b]
                                                     : remaining[a] > remaining[b];
            });
            return ranks;
        };
        for (const auto i : order) {
            const auto ranks = candidates(payloads[i], left);
            if (ranks.empty()) { continue; }
            const auto r = ranks.front();
            left[r] -= payloads[i];
            greedy.ranks[i] = int(r);
            greedy.moved += payloads[i];
            ++used;
            if (greedy.moved >= target) { break; }
        }
        const auto accept = [&](AttentionPlacement plan) {
            std::vector<bool> charged(room.size(), false);
            for (std::size_t i = 0; i < payloads.size(); ++i) {
                const auto r = std::size_t(plan.ranks[i]);
                if (!r) { continue; }
                room[r] -= payloads[i] + (charged[r] ? 0 : workspace);
                charged[r] = true;
            }
            return std::optional<AttentionPlacement>(std::move(plan));
        };
        if (greedy.moved >= target && used == minimum) { return accept(std::move(greedy)); }
        // Every supported geometry has at most twelve DSA layers. Bound recursion
        // and work even on unexpectedly numerous/uneven future artifact payloads.
        // Equal-payload cases above are solved by the greedy lower bound.
        if (order.size() <= 16) {
            std::size_t visits = 0;
            constexpr std::size_t limit = 100000;
            const auto upper = greedy.moved >= target ? used - 1 : order.size();
            for (std::size_t count = minimum; count <= upper && visits < limit; ++count) {
                AttentionPlacement trial{std::vector<int>(payloads.size(), 0)};
                left = capacity;
                const auto search = [&](auto&& self, std::size_t at, std::size_t remaining,
                                        std::uint64_t need) -> bool {
                    if (!need) { return true; }
                    if (++visits > limit || remaining == 0 || at >= order.size()) { return false; }
                    auto possible = need;
                    for (std::size_t j = at; j < std::min(order.size(), at + remaining); ++j) {
                        possible -= std::min(possible, payloads[order[j]]);
                    }
                    if (possible) { return false; }
                    const auto i = order[at];
                    const auto bytes = payloads[i];
                    const auto ranks = candidates(bytes, left);
                    for (std::size_t j = 0; j < ranks.size(); ++j) {
                        const auto r = ranks[j];
                        // Equal remaining capacities at equal link class are interchangeable.
                        bool duplicate = false;
                        for (std::size_t k = 0; k < j; ++k) {
                            duplicate |= penalties[ranks[k]] == penalties[r] && left[ranks[k]] == left[r];
                        }
                        if (duplicate) { continue; }
                        left[r] -= bytes;
                        trial.ranks[i] = int(r);
                        trial.moved += bytes;
                        if (self(self, at + 1, remaining - 1, need - std::min(need, bytes))) {
                            return true;
                        }
                        trial.moved -= bytes;
                        trial.ranks[i] = 0;
                        left[r] += bytes;
                    }
                    return self(self, at + 1, remaining, need);
                };
                if (search(search, 0, count, target)) { return accept(std::move(trial)); }
            }
        }
        if (greedy.moved >= target) { return accept(std::move(greedy)); }
    }
    return std::nullopt;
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

// Preserve chunk boundaries when choosing a memory-limited prefix of a span.
// The final partial chunk and its requested logit rows stay together. The
// caller handles a single chunk whose mandatory workspace cannot be borrowed.
template <class Fits>
std::size_t largest_span_prefix(std::size_t tokens, std::size_t chunk, Fits&& fits) {
    if (!chunk) { throw std::invalid_argument("Mistral 5: zero span chunk"); }
    if (tokens <= chunk || fits(tokens)) { return tokens; }
    for (auto prefix = ((tokens - 1) / chunk) * chunk; prefix > chunk; prefix -= chunk) {
        if (fits(prefix)) { return prefix; }
    }
    return chunk;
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
