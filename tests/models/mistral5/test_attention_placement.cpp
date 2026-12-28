#include "models/mistral5/attention_placement.h"
#include "core/link_transport.h"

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
    // Largest-first avoids stranding a large layer when smaller layers use the only rank
    // that can fit it. The root's logical budget is unchanged by peer reservations.
    std::array<std::uint64_t, 3> tight{10 * GiB, 8 * GiB, 6 * GiB};
    const std::array<std::uint64_t, 3> uneven{2 * GiB, 3 * GiB, GiB};
    if (distribute_attention(uneven, tight, 6 * GiB, 4 * GiB, 0).moved != 6 * GiB) {
        return 14;
    }
    std::array<std::uint64_t, 2> reuse{10 * GiB, 7 * GiB}, reserved{};
    const std::array<std::uint64_t, 1> dsa{GiB}, gdp{3 * GiB / 4};
    if (!distribute_attention(dsa, reuse, GiB, 4 * GiB, 3 * GiB / 4, reserved).moved ||
        !distribute_attention(gdp, reuse, GiB, 4 * GiB, GiB, reserved).moved ||
        reserved[1] != GiB || reuse[1] != 4 * GiB + GiB / 4) {
        return 15;
    }

    // Compact mode keeps mixers on the root unless its full-slot memory estimate needs
    // relief. Compare the number of ordered root/peer round trips to the byte-balanced
    // policy on the same homogeneous geometry and budget.
    constexpr auto MiB = 1ULL << 20;
    const std::array<std::uint64_t, 5> compact_room{10 * GiB, 10 * GiB, 10 * GiB, 10 * GiB, 10 * GiB};
    const std::array<std::uint8_t, 5> direct{0, 0, 0, 0, 0};
    auto baseline_room = compact_room;
    std::array<std::uint64_t, 5> baseline_workspace{};
    const auto full_attention = distribute_attention(payloads, baseline_room,
        balanced_target(payloads, baseline_room.size(), 0), 4 * GiB, 768 * MiB,
        baseline_workspace);
    const auto full_gdp = distribute_attention(gdps, baseline_room,
        balanced_target(gdps, baseline_room.size(), 0), 4 * GiB, GiB, baseline_workspace);
    const auto compact = compact_mixer_placement(payloads, gdps, compact_room, 3 * GiB,
                                                 4 * GiB, 768 * MiB, GiB, direct);
    const auto remote = [](const auto& ranks) {
        return std::ranges::count_if(ranks, [](int r) { return r != 0; });
    };
    if (!compact || compact->attention.moved + compact->gdp.moved < 3 * GiB ||
        !compact->attention.moved || !compact->gdp.moved ||
        compact->room.front() != compact_room.front() ||
        remote(compact->attention.ranks) + remote(compact->gdp.ranks) >=
            remote(full_attention.ranks) + remote(full_gdp.ranks)) { return 21; }

    // The rank with most VRAM is host-only. A sufficient asymmetric direct link is
    // preferred even though its capacity is smaller. A larger relief requirement can
    // use the host fallback, but no partial plan escapes a failed estimate.
    const std::array<std::uint64_t, 3> topology_room{10 * GiB, 10 * GiB, 6 * GiB};
    const std::array<std::uint8_t, 3> topology_penalty{0, 2, 1};
    const std::array<std::uint64_t, 2> a_payload{GiB, GiB}, g_payload{256 * MiB, 256 * MiB};
    const auto preferred = compact_mixer_placement(a_payload, g_payload, topology_room, GiB,
                                                   4 * GiB, 512 * MiB, 512 * MiB, topology_penalty);
    if (!preferred || std::ranges::count(preferred->attention.ranks, 2) != 1 ||
        std::ranges::count(preferred->gdp.ranks, 2) != 1 || preferred->room[1] != topology_room[1]) {
        return 22;
    }
    const auto fallback = compact_mixer_placement(a_payload, g_payload, topology_room, 2 * GiB,
                                                  4 * GiB, 512 * MiB, 512 * MiB, topology_penalty);
    if (!fallback || !std::ranges::count(fallback->attention.ranks, 1) ||
        fallback->attention.moved + fallback->gdp.moved < 2 * GiB) { return 23; }
    if (compact_mixer_placement(a_payload, g_payload, topology_room, 4 * GiB, 4 * GiB,
                                512 * MiB, 512 * MiB, topology_penalty)) { return 24; }

    const auto verify_compact = [&](const auto& c, auto a, auto g, auto initial, auto target,
                                    auto floor, auto a_work, auto g_work) {
        std::vector<std::uint64_t> used(initial.size()), scratch(initial.size());
        const auto charge = [&](const auto& ranked, auto payload, auto workspace) {
            std::uint64_t moved = 0;
            for (std::size_t i = 0; i < payload.size(); ++i) {
                const auto r = ranked.ranks[i];
                if (r < 0 || std::size_t(r) >= initial.size()) { return false; }
                if (!r) { continue; }
                if (!payload[i]) { return false; }
                used[r] += payload[i];
                moved += payload[i];
                scratch[r] = std::max(scratch[r], std::uint64_t(workspace));
            }
            return moved == ranked.moved && moved;
        };
        if (!charge(c.attention, a, a_work) || !charge(c.gdp, g, g_work) ||
            c.attention.moved + c.gdp.moved < target) { return false; }
        for (std::size_t r = 0; r < initial.size(); ++r) {
            if (used[r] + scratch[r] > initial[r] ||
                c.room[r] != initial[r] - used[r] - scratch[r] ||
                (used[r] && c.room[r] < floor)) { return false; }
        }
        return true;
    };
    if (!verify_compact(*compact, payloads, gdps, compact_room, 3 * GiB,
                        4 * GiB, 768 * MiB, GiB) ||
        !verify_compact(*fallback, a_payload, g_payload, topology_room, 2 * GiB,
                        4 * GiB, 512 * MiB, 512 * MiB)) { return 25; }

    // Test unaligned/adjacent cache planes and transactional growth against a naive bitmap.
    // Includes ranges spanning a committed granule plus new granules, which must not be
    // released when a later rank fails. 2,000 deterministic cases with overlapping intervals.
    std::uint32_t random = 17;
    const auto next = [&] { random = random * 1664525u + 1013904223u; return random >> 16; };
    for (unsigned trial = 0; trial < 2000; ++trial) {
        constexpr std::size_t granule = 16, granules = 64;
        std::vector<CacheRange> old_rows, new_rows;
        std::array<bool, granules> old_map{}, new_map{}, seen_old{}, seen_new{}, delta{};
        for (unsigned layer = 0; layer < 10; ++layer) {
            const std::size_t begin = next() % (granule * granules - 64);
            const std::size_t end = begin + next() % 32, extended = end + next() % 32;
            old_rows.push_back({begin, end});
            new_rows.push_back({begin, extended});
            for (std::size_t i = begin; i < end; ++i) { old_map[i / granule] = true; }
            for (std::size_t i = begin; i < extended; ++i) { new_map[i / granule] = true; }
        }
        const auto old_granules = cache_granules(old_rows, granule);
        const auto new_granules = cache_granules(new_rows, granule);
        const auto added = cache_growth(new_granules, old_granules);
        const auto mark = [&](const auto& ranges, auto& bitmap) {
            for (const auto range : ranges) {
                if (range.begin % granule || range.end % granule || range.end <= range.begin) {
                    return false;
                }
                for (std::size_t i = range.begin / granule; i < range.end / granule; ++i) {
                    if (i >= bitmap.size() || bitmap[i]) { return false; }
                    bitmap[i] = true;
                }
            }
            return true;
        };
        if (!mark(old_granules, seen_old) || !mark(new_granules, seen_new) ||
            !mark(added, delta) || seen_old != old_map || seen_new != new_map) { return 16; }
        for (std::size_t i = 0; i < granules; ++i) {
            if (delta[i] != (new_map[i] && !old_map[i])) { return 17; }
        }
    }
    for (unsigned trial = 0; trial < 2000; ++trial) {
        std::array<std::uint64_t, 5> memory;
        std::array<std::uint8_t, 5> link;
        std::array<std::uint64_t, 8> a;
        std::array<std::uint64_t, 32> g;
        for (std::size_t r = 0; r < memory.size(); ++r) {
            memory[r] = (32 + next() % 64) * 128 * MiB;
            link[r] = next() % 3;
        }
        for (auto& bytes : a) { bytes = (next() % 12) * 64 * MiB; }
        for (auto& bytes : g) { bytes = (next() % 8) * 32 * MiB; }
        const auto relief = (next() % 64) * 64 * MiB;
        if (auto c = compact_mixer_placement(a, g, memory, relief, 4 * GiB,
                                             768 * MiB, GiB, link)) {
            if (!verify_compact(*c, a, g, memory, relief, 4 * GiB, 768 * MiB, GiB)) {
                return 26;
            }
            if (auto again = compact_mixer_placement(a, g, memory, relief, 4 * GiB,
                                                     768 * MiB, GiB, link);
                !again || c->attention.ranks != again->attention.ranks ||
                c->gdp.ranks != again->gdp.ranks || c->room != again->room) { return 27; }
        }
    }

    // V5 layers: exactly the minimum number of uniform whole DSA payloads,
    // a full direct link before asymmetric or staged, and no partial charge on
    // infeasible estimates. The root always retains all GDP states in this mode.
    auto layers_room = compact_room;
    if (const auto c = compact_attention_placement(payloads, layers_room, 2 * payload + 1,
                                                     4 * GiB, 768 * MiB, direct);
        !c || c->moved != 3 * payload || remote(c->ranks) != 3 ||
        layers_room[0] != compact_room[0]) { return 28; }
    layers_room = compact_room;
    if (const auto c = compact_attention_placement(payloads, layers_room, 0,
                                                     4 * GiB, 768 * MiB, direct);
        !c || remote(c->ranks) != 1) { return 29; }
    auto link_room = topology_room;
    if (const auto c = compact_attention_placement(a_payload, link_room, GiB,
                                                    4 * GiB, 512 * MiB, topology_penalty);
        !c || c->ranks[0] != 2 || link_room[1] != topology_room[1]) { return 30; }
    link_room = topology_room;
    if (compact_attention_placement(a_payload, link_room, 3 * GiB,
                                      4 * GiB, 512 * MiB, topology_penalty) ||
        link_room != topology_room) { return 31; }
    // Largest-first with most room leaves 1+1 units after four layers here,
    // but exact bounded packing fits all five: 6+4 and 5+3+2.
    std::array<std::uint64_t, 3> fragmentation{20, 13, 13};
    const std::array<std::uint64_t, 5> uneven_payloads{6, 5, 4, 3, 2};
    const std::array<std::uint8_t, 3> same_link{};
    if (const auto c = compact_attention_placement(uneven_payloads, fragmentation, 20, 2, 1, same_link);
        !c || c->moved != 20 || fragmentation[1] != 2 || fragmentation[2] != 2) { return 32; }

    // Independent exhaustive oracle over small nonuniform payloads and topologies.
    // Score is the maximum link class used, then the number of remote layers.
    for (int repeat = 0; repeat < 200; ++repeat) {
        std::array<std::uint64_t, 4> ram{20, 3 + next() % 12, 3 + next() % 12, 3 + next() % 12};
        const auto initial = ram;
        std::array<std::uint8_t, 4> links{0, std::uint8_t(next() % 3),
                                         std::uint8_t(next() % 3), std::uint8_t(next() % 3)};
        std::array<std::uint64_t, 6> a;
        for (auto& bytes : a) { bytes = next() % 7; }
        const auto target = std::uint64_t(1 + next() % 25);
        constexpr auto impossible = std::pair{3, 7};
        auto optimum = impossible;
        for (unsigned assignment = 0; assignment < 4096; ++assignment) {
            unsigned mask = assignment;
            std::array<std::uint64_t, 4> used{};
            std::uint64_t moved = 0;
            int count = 0, tier = 0;
            for (const auto bytes : a) {
                const auto r = mask & 3U;
                mask >>= 2;
                if (!r || !bytes) { continue; }
                if (!used[r]) { used[r] = 3; } // floor 2 + workspace 1
                used[r] += bytes;
                moved += bytes;
                ++count;
                tier = std::max(tier, int(links[r]));
            }
            if (moved >= target && std::ranges::equal(used, initial, std::less_equal<>())) {
                optimum = std::min(optimum, std::pair{tier, count});
            }
        }
        const auto c = compact_attention_placement(a, ram, target, 2, 1, links);
        if (!c) {
            if (optimum != impossible || ram != initial) { return 33; }
            continue;
        }
        int tier = 0;
        std::uint64_t moved = 0;
        std::array<std::uint64_t, 4> used{};
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto r = std::size_t(c->ranks[i]);
            if (!r) { continue; }
            if (!a[i] || r >= ram.size()) { return 34; }
            tier = std::max(tier, int(links[r]));
            if (!used[r]) { used[r] = 1; }
            used[r] += a[i];
            moved += a[i];
        }
        if (std::pair{tier, int(remote(c->ranks))} != optimum || c->moved != moved ||
            moved < target || ram[0] != initial[0]) { return 35; }
        for (std::size_t r = 1; r < ram.size(); ++r) {
            if (used[r] + ram[r] != initial[r] || ram[r] < 2) { return 36; }
        }
    }

    // A partially fitting span should choose its largest complete prefix,
    // not halve repeatedly or split the final chunk's logit rows.
    if (largest_span_prefix(65536, 8192, [](auto n) { return n <= 57344; }) != 57344 ||
        largest_span_prefix(20480, 8192, [](auto n) { return n <= 20479; }) != 16384 ||
        largest_span_prefix(20480, 8192, [](auto n) { return n <= 20480; }) != 20480 ||
        largest_span_prefix(8193, 8192, [](auto) { return false; }) != 8192 ||
        largest_span_prefix(4096, 8192, [](auto) { return false; }) != 4096) { return 37; }

    // Five GPUs: exhaust every combination of directed root/peer links (4 peers, 8 bits).
    // Host fallback is allocated only for peers with neither verified direction; an
    // asymmetric link still uses direct read/write, and force-host remains a control.
    using ninfer::LinkTransport;
    for (unsigned topology = 0; topology < 256; ++topology) {
        for (const bool host : {false, true}) {
            for (const bool pull : {false, true}) {
                std::array<LinkTransport, 4> inputs{}, outputs{};
                std::size_t fallback = 0;
                for (unsigned r = 0; r < 4; ++r) {
                    const bool out = topology & (1U << (2 * r));
                    const bool in  = topology & (1U << (2 * r + 1));
                    inputs[r] = ninfer::ordered_link_transport(false, host, !host, out, in, pull);
                    outputs[r] = ninfer::ordered_link_transport(false, host, !host, in, out, pull);
                    if (host || (!in && !out)) {
                        ++fallback;
                        if (inputs[r] != LinkTransport::StagedHost ||
                            outputs[r] != LinkTransport::StagedHost) { return 18; }
                    } else {
                        const auto expected = [&](bool write, bool read) {
                            return (read && (pull || !write)) ? LinkTransport::PeerRead
                                                              : LinkTransport::PeerWrite;
                        };
                        if (inputs[r] != expected(out, in) || outputs[r] != expected(in, out)) {
                            return 19;
                        }
                    }
                }
                constexpr std::size_t input = 123, part = 567;
                if (ninfer::share_staged_expert_input(inputs) != (fallback > 1) ||
                    ninfer::expert_staging_bytes(inputs, outputs, input, part) !=
                        2 * (std::size_t(fallback != 0) * input + fallback * part)) { return 20; }
            }
        }
    }
    std::cout << "PASS Mistral 5 whole attention placement and 2 x 524288 FP8 layout; balanced GDP "
                 "state/trail layout; compact placement and topology/fallback; DSA minimum-cardinality oracle; shared workspace, exact KV growth/rollback, 1024 MoE transport plans\n";
    return 0;
}
