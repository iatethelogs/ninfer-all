#pragma once

// Capability-only transport planning; no CUDA headers or device access needed.
#include <algorithm>
#include <cstddef>
#include <span>

namespace ninfer {

enum class LinkTransport { StagedHost, Local, PeerWrite, PeerRead };

[[nodiscard]] inline constexpr bool direct_link(LinkTransport transport) noexcept {
    return transport == LinkTransport::PeerWrite || transport == LinkTransport::PeerRead;
}

[[nodiscard]] inline constexpr LinkTransport
ordered_link_transport(bool same_device, bool force_staged, bool prefer_peer, bool can_write,
                       bool can_read, bool prefer_read = false) noexcept {
    if (force_staged) { return LinkTransport::StagedHost; }
    if (same_device) { return LinkTransport::Local; }
    if (prefer_peer && prefer_read && can_read) { return LinkTransport::PeerRead; }
    if (prefer_peer && can_write) { return LinkTransport::PeerWrite; }
    if (prefer_peer && can_read) { return LinkTransport::PeerRead; }
    return LinkTransport::StagedHost;
}

[[nodiscard]] inline constexpr const char* link_transport_name(LinkTransport transport) noexcept {
    switch (transport) {
    case LinkTransport::PeerWrite:
        return "P2P write";
    case LinkTransport::PeerRead:
        return "P2P read";
    case LinkTransport::Local:
        return "local";
    default:
        return "pinned host";
    }
}

// A mixed P2P topology keeps a single shared download only for the ranks that actually
// need host staging. Direct and same-device links never consume the shared host slot.
[[nodiscard]] inline bool share_staged_expert_input(std::span<const LinkTransport> routes) {
    return std::ranges::count(routes, LinkTransport::StagedHost) > 1;
}

// Each staged response has its own two-slot ring; all staged input receivers use a single
// two-slot host download (or one ordinary link for a lone fallback).
[[nodiscard]] inline std::size_t expert_staging_bytes(std::span<const LinkTransport> input,
                                                       std::span<const LinkTransport> output,
                                                       std::size_t input_bytes,
                                                       std::size_t part_bytes) {
    const auto downloads = std::ranges::find(input, LinkTransport::StagedHost) != input.end();
    const auto replies = std::ranges::count(output, LinkTransport::StagedHost);
    return 2 * (std::size_t(downloads) * input_bytes + std::size_t(replies) * part_bytes);
}

} // namespace ninfer
