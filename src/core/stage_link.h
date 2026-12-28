#pragma once

#include "core/device.h"
#include "core/link_transport.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <vector>

namespace ninfer {

// One-way, capture-safe transfer of a payload from a rank to another rank through a small ring of
// slots. It is the boundary primitive of a layer pipeline and the substrate of a tensor-parallel
// exchange.
//
// A transfer has four independent halves, and keeping them apart is the point of the class:
//
//   send_payload / recv_payload   plain memcpy nodes. Legal inside stream capture, so each stage's
//                                 graph can carry its own half and no event ever crosses a graph.
//   mark_* / wait_*               event records and waits. With per-stage graphs they are issued
//                                 between graph launches, never inside a capture. A wait on an
//                                 event whose last record was outside the capture fails with
//                                 cudaErrorStreamCaptureIsolation, which the previous crossing
//                                 protocol had to track capture ids to avoid; see below for how a
//                                 whole-pass capture uses them.
//
// Ordering for one slot is: sender `wait_drained`, `send_payload`, `mark_filled`; receiver
// `wait_filled`, `recv_payload`, `mark_drained`. The eager `send` and `recv` do exactly that (and
// pipeline large payloads in pieces); a graph-based caller issues the halves itself around its
// graph launches. A slot must not be reused until the receiver's `mark_drained` for the previous
// use has been enqueued, which is what `wait_drained` enforces; a ring of two or more slots lets
// one transfer fill while the previous one drains.
//
// Capturing a whole forward pass into one graph is the other way a link is used, and there the rule
// for a wait is set by where the event's most recent record call happened, not by when it took
// effect. Inside a capture a wait may only target an event last recorded in that same capture
// (cudaErrorStreamCaptureIsolation otherwise). Outside one, a wait on an event whose last record
// call was inside a capture fails with cudaErrorInvalidValue, even after that graph has launched;
// an eager record makes the event an ordinary one again. `wait_drained` is the one wait that
// crosses forward passes (the sender reusing a slot), so it tracks the capture of each event's last
// record (0 for an eager one) and skips a wait it could not legally issue. What makes skipping safe
// is the engine's own discipline: a captured pass joins every stage back into its origin stream and
// each round ends in a synchronize, so one pass finishes before the next begins. The waits inside
// one pass (`wait_filled`, and `recv`'s) pair with the send just issued in that same pass, so they
// are always legal.
//
// Transports, chosen once from the verified topology:
//   StagedHost  D2H into a pinned host slot, then H2D on the receiver. Works between any two cards,
//               peer access or not, and is an ordinary graph node on both sides.
//   Local       both ranks are the same physical device: a device-to-device copy through a device
//               slot. Tests set `force_staged` to run the real protocol on one card.
//
//   PeerWrite / PeerRead   ordered round trips can copy directly between the caller's device
//               buffers, on the sender or receiver stream respectively, without a staging slot.
//               Use cudaMemcpyAsync(DeviceToDevice), as the tensor-parallel exchange does,
//               rather than cudaMemcpyPeerAsync. Only the joined direct-copy interfaces may
//               use these transports, whose caller guarantees the buffer lifetimes.
//               DeviceContext has already checked that peer stores, loads and copies work.
struct StageLinkOptions {
    // Largest payload one slot carries.
    std::size_t slot_bytes = 0;
    std::size_t slots      = 2;
    // Use the staged protocol even when both ranks share a physical device.
    bool force_staged = false;
    // Opt in only for joined direct-copy callers (no extra VRAM or pinned host slots).
    bool prefer_peer = false;
    // Prefer a receiver-side direct copy when that endpoint owns virtual-memory buffers,
    // or when qualifying that path. Never bypass topology verification.
    bool prefer_peer_read = false;
};

// How many pieces an eager transfer is split into so the D2H of one piece overlaps the H2D of the
// previous one. A pure byte-level pipeline: same bytes, same order.
inline constexpr std::size_t kLinkPipelineDepth = 4;
// Below this the per-piece fence overhead costs more than the overlap saves.
inline constexpr std::size_t kLinkMinimumPipelinedBytes = 256U << 10;

class StageLink {
public:
    // `from_rank` and `to_rank` index into `context`; they may name the same physical device.
    StageLink(const DeviceContext& context, std::size_t from_rank, std::size_t to_rank,
              StageLinkOptions options);
    ~StageLink();

    StageLink(const StageLink&)            = delete;
    StageLink& operator=(const StageLink&) = delete;
    StageLink(StageLink&& other) noexcept;
    StageLink& operator=(StageLink&& other) noexcept;

    [[nodiscard]] LinkTransport transport() const noexcept { return transport_; }
    [[nodiscard]] std::size_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] std::size_t from_rank() const noexcept { return from_rank_; }
    [[nodiscard]] std::size_t to_rank() const noexcept { return to_rank_; }

    // Payload halves. Both are single copies and safe to capture.
    void send_payload(const void* source, std::size_t bytes, std::size_t slot,
                      cudaStream_t from_stream);
    void recv_payload(void* destination, std::size_t bytes, std::size_t slot,
                      cudaStream_t to_stream);

    // Fence halves, for a caller issuing them between graph launches. Inside a capture use `send`
    // and `recv`, which pair the fences with their copies.
    void wait_drained(std::size_t slot, cudaStream_t from_stream);
    void mark_filled(std::size_t slot, cudaStream_t from_stream);
    void wait_filled(std::size_t slot, cudaStream_t to_stream);
    void mark_drained(std::size_t slot, cudaStream_t to_stream);

    // The halves composed, legal eagerly and inside one capture that spans both ends. A payload of
    // kLinkMinimumPipelinedBytes or more is split into kLinkPipelineDepth pieces with a fence each,
    // so the two copies overlap.
    void send(const void* source, std::size_t bytes, std::size_t slot, cudaStream_t from_stream);
    void recv(void* destination, std::size_t bytes, std::size_t slot, cudaStream_t to_stream);

    // Split direct-copy halves for a joined exchange. The actual buffers must be supplied
    // to both halves. A peer write is queued by the sender, a peer read by the receiver.
    // The sender's fence is recorded even for a peer read, so the receiver joins the capture.
    // Unlike the staged ring, these operations have no independent storage/lifetime guarantee:
    // before scheduling the next use, the enclosing exchange must join every consumer and
    // order both endpoint buffers' reuse. Only valid for direct_link(transport()).
    void direct_send(const void* source, void* destination, std::size_t bytes,
                     std::size_t slot, cudaStream_t from_stream);
    void direct_recv(const void* source, void* destination, std::size_t bytes,
                     std::size_t slot, cudaStream_t to_stream);

    // Direct P2P when the opt-in and verified topology allow it; otherwise send/recv as above.
    // The caller must order all source reads/writes and destination reuse through the enclosing
    // joined exchange, e.g. a root -> holder -> root round trip. A peer read may still read
    // source after this call returns; a peer write may overwrite destination on the sender
    // stream. No storage is owned or kept between transfers. Not suitable for pipelining
    // unrelated consumers or for separate per-rank graphs.
    void ordered_transfer(const void* source, void* destination, std::size_t bytes,
                          std::size_t slot, cudaStream_t from_stream, cudaStream_t to_stream);

    // Two disjoint payloads with the same direct transport and endpoints, joined by one
    // producer/consumer event pair. Used for the DSA activation rows and position cells;
    // a staged caller must keep using its own independent slots.
    void ordered_transfer_pair(const void* source, void* destination, std::size_t bytes,
                               const void* aux_source, void* aux_destination, std::size_t aux_bytes,
                               std::size_t slot, cudaStream_t from_stream, cudaStream_t to_stream);

private:
    struct Slot {
        void* data = nullptr;
        std::array<cudaEvent_t, kLinkPipelineDepth> filled{};
        std::array<cudaEvent_t, kLinkPipelineDepth> drained{};
        // The capture that made each `drained` event's most recent record call, or 0 for an eager
        // record (and for an event never recorded, which is legal to wait on: it is satisfied).
        std::array<unsigned long long, kLinkPipelineDepth> drained_capture{};
        // Pieces the most recent send used. The receiver's `mark_drained` records the same count.
        std::size_t pieces = 1;
    };

    void check_slot(std::size_t slot, std::size_t bytes) const;
    void release() noexcept;

    std::size_t from_rank_       = 0;
    std::size_t to_rank_         = 0;
    int from_device_             = 0;
    int to_device_               = 0;
    LinkTransport transport_     = LinkTransport::StagedHost;
    std::size_t slots_           = 0;
    std::size_t slot_bytes_      = 0;
    std::vector<Slot> ring_;
};

} // namespace ninfer
