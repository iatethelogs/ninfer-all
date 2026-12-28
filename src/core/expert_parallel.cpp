#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/prefill_profile.h"
#include "core/expert_parallel.h"
#include "core/gpu_socket.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer {

std::vector<double> rank_delivery_shares(const DeviceContext& device, std::span<const double> room,
                                         double bytes) {
    return delivery_shares(room, bytes, [&](DeliveryBandwidth kind) {
        return kind == DeliveryBandwidth::Bus ? rank_host_copy_bandwidth(device)
                                               : rank_copy_bandwidth(device);
    });
}

namespace {

void create_fence(cudaEvent_t& event) {
    const auto error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("expert exchange fence: ") +
                                 cudaGetErrorString(error));
    }
}

unsigned long long stream_capture_id(cudaStream_t stream) {
    unsigned long long id          = 0;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id));
    return status == cudaStreamCaptureStatusActive ? id : 0;
}

void destroy_ev(cudaEvent_t& ev) noexcept {
    if (ev != nullptr) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
}

} // namespace

ExpertParallelExchange::ExpertParallelExchange(const DeviceContext& context,
                                               std::size_t input_bytes, std::size_t part_bytes,
                                               bool force_staged, bool graph_waits,
                                               bool prefer_peer, bool prefer_peer_read,
                                               bool prefer_input_read,
                                               std::size_t view_receipt_bytes)
    : root_device_(context.size() > 0 ? context.rank(0).device : 0), input_bytes_(input_bytes),
      part_bytes_(part_bytes), graph_waits_(graph_waits) {
    if (context.size() < 2) {
        throw std::invalid_argument("expert parallelism needs at least two ranks");
    }
    if (input_bytes == 0 || part_bytes == 0) {
        throw std::invalid_argument(
            "an expert-parallel exchange carries a positive input and part");
    }
    std::vector<LinkTransport> down_routes;
    down_routes.reserve(context.size() - 1);
    for (std::size_t r = 1; r < context.size(); ++r) {
        down_routes.push_back(ordered_link_transport(context.same_physical_device(0, r),
            force_staged, prefer_peer, context.peer_access(0, r), context.peer_access(r, 0),
            prefer_peer_read || prefer_input_read));
    }
    shared_ = share_staged_expert_input(down_routes);
    // Rank 0 writes every input and reads every part, so the remaining staging buffers sit beside it.
    const GpuSocketScope beside_root(root_device_);
    peers_.resize(context.size());
    for (std::size_t r = 1; r < context.size(); ++r) {
        Peer& peer  = peers_[r];
        peer.device = context.rank(r).device;
        peer.root_reads_peer = !force_staged && prefer_peer &&
                               !context.same_physical_device(0, r) && context.peer_access(0, r);
        if (!shared_ || down_routes[r - 1] != LinkTransport::StagedHost) {
            peer.down = std::make_unique<StageLink>(
                context, 0, r, StageLinkOptions{.slot_bytes = input_bytes, .slots = 2,
                    .force_staged = force_staged, .prefer_peer = prefer_peer,
                    .prefer_peer_read = prefer_peer_read || prefer_input_read});
        }
        peer.up = std::make_unique<StageLink>(
            context, r, 0, StageLinkOptions{.slot_bytes = part_bytes, .slots = 2,
                .force_staged = force_staged, .prefer_peer = prefer_peer,
                .prefer_peer_read = prefer_peer_read});
        {
            RankBinding bind(context, r);
            peer.input = DeviceBuffer(input_bytes);
            peer.part  = DeviceBuffer(part_bytes);
        }
        RankBinding bind(context, 0);
        const std::size_t receipt_bytes = view_receipt_bytes && can_expose_part(r)
            ? std::min(part_bytes, view_receipt_bytes) : part_bytes;
        peer.received = DeviceBuffer(receipt_bytes);
    }
    try {
        DeviceBinding root(root_device_);
        CUDA_CHECK(cudaStreamCreateWithFlags(&receipt_, cudaStreamNonBlocking));
        create_fence(parts_ready_);
        if (!shared_) { return; }
        for (DownSlot& slot : down_slots_) {
            const auto error = cudaHostAlloc(&slot.host, input_bytes, cudaHostAllocPortable);
            if (error != cudaSuccess) {
                throw std::runtime_error(std::string("expert exchange slot: ") +
                                         cudaGetErrorString(error));
            }
            for (auto& event : slot.filled) { create_fence(event); }
        }
        for (std::size_t r = 1; r < peers_.size(); ++r) {
            if (peers_[r].down) { continue; }
            DeviceBinding bind(peers_[r].device);
            for (auto& slot : peers_[r].drained) {
                for (auto& event : slot) { create_fence(event); }
            }
        }
    } catch (...) {
        release_download();
        release_receipt();
        throw;
    }
}

ExpertParallelExchange::~ExpertParallelExchange() {
    if (shared_) { release_download(); }
    release_receipt();
}

void ExpertParallelExchange::release_receipt() noexcept {
    DeviceBinding bind(root_device_);
    destroy_ev(parts_ready_);
    if (receipt_ != nullptr) {
        (void)cudaStreamDestroy(receipt_);
        receipt_ = nullptr;
    }
}

void ExpertParallelExchange::release_download() noexcept {
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        DeviceBinding bind(peers_[r].device);
        for (std::size_t s = 0; s < 2; ++s) {
            for (cudaEvent_t& ev : peers_[r].drained[s]) { destroy_ev(ev); }
        }
    }
    for (DownSlot& slot : down_slots_) {
        {
            DeviceBinding bind(root_device_);
            for (cudaEvent_t& ev : slot.filled) { destroy_ev(ev); }
        }
        if (slot.host != nullptr) {
            (void)ninfer::free_host_memory(slot.host);
            slot.host = nullptr;
        }
    }
}

std::size_t ExpertParallelExchange::send(const void* source, std::size_t bytes,
                                         cudaStream_t stream) {
    if (bytes > input_bytes_) {
        throw std::invalid_argument("expert-parallel input exceeds its slot");
    }
    const std::size_t slot = next_slot_;
    next_slot_             = (next_slot_ + 1) % 2;
    input_sources_[slot] = source;
    sent_bytes_[slot] = bytes;
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        auto& peer = peers_[r];
        if (!peer.down) { continue; }
        if (direct_link(peer.down->transport())) {
            peer.down->direct_send(source, peer.input.p, bytes, slot, stream);
        } else {
            peer.down->send(source, bytes, slot, stream);
        }
    }
    if (!shared_) { return slot; }
    DownSlot& target = down_slots_[slot];
    DeviceBinding bind(root_device_);
    const unsigned long long capture = stream_capture_id(stream);
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        if (peers_[r].down) { continue; }
        for (std::size_t piece = 0; piece < target.pieces; ++piece) {
            if (peers_[r].drained_capture[slot][piece] != capture) { continue; }
            prefill_profile::Scope wait("shared_input_wait_drained", stream, 0, peers_[r].device, root_device_);
            CUDA_CHECK(cudaStreamWaitEvent(stream, peers_[r].drained[slot][piece], 0));
        }
    }
    const std::size_t pieces      = bytes < kLinkMinimumPipelinedBytes ? 1 : kLinkPipelineDepth;
    target.pieces                 = pieces;
    const std::size_t piece_bytes = (bytes + pieces - 1) / pieces;
    for (std::size_t piece = 0; piece < pieces; ++piece) {
        const std::size_t offset = std::min(piece * piece_bytes, bytes);
        const std::size_t length = std::min(piece_bytes, bytes - offset);
        if (length != 0) {
            prefill_profile::Scope timing("shared_input_d2h", stream, length, root_device_, -1);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(target.host) + offset,
                                       static_cast<const std::byte*>(source) + offset, length,
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(target.filled[piece], stream));
    }
    return slot;
}

void* ExpertParallelExchange::receive(std::size_t rank, std::size_t bytes, std::size_t slot,
                                      cudaStream_t stream) {
    if (rank == 0 || rank >= peers_.size() || bytes > input_bytes_ ||
        slot >= input_sources_.size() || !input_sources_[slot] || bytes != sent_bytes_[slot]) {
        throw std::invalid_argument("invalid expert-parallel receiver or input size");
    }
    Peer& peer = peers_.at(rank);
    if (peer.down) {
        if (direct_link(peer.down->transport())) {
            peer.down->direct_recv(input_sources_[slot], peer.input.p, bytes, slot, stream);
        } else {
            peer.down->recv(peer.input.p, bytes, slot, stream);
        }
        return peer.input.p;
    }
    const DownSlot& source        = down_slots_.at(slot);
    const std::size_t pieces      = source.pieces;
    const std::size_t piece_bytes = (bytes + pieces - 1) / pieces;
    DeviceBinding bind(peer.device);
    for (std::size_t piece = 0; piece < pieces; ++piece) {
        const std::size_t offset = std::min(piece * piece_bytes, bytes);
        const std::size_t length = std::min(piece_bytes, bytes - offset);
        {
            prefill_profile::Scope wait("shared_input_wait_filled", stream, 0, root_device_, peer.device);
            CUDA_CHECK(cudaStreamWaitEvent(stream, source.filled[piece], 0));
        }
        const unsigned long long capture = stream_capture_id(stream);
        if (length != 0) {
            prefill_profile::Scope timing("shared_input_h2d", stream, length, -1, peer.device);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(peer.input.p) + offset,
                                       static_cast<const std::byte*>(source.host) + offset, length,
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(peer.drained[slot][piece], stream));
        peer.drained_capture[slot][piece] = capture;
    }
    return peer.input.p;
}

void* ExpertParallelExchange::part(std::size_t rank) const { return peers_.at(rank).part.p; }

bool ExpertParallelExchange::can_expose_part(std::size_t rank) const {
    const auto& peer = peers_.at(rank);
    return rank != 0 && peer.root_reads_peer && direct_link(peer.up->transport());
}

void ExpertParallelExchange::reply(std::size_t rank, std::size_t bytes, std::size_t slot,
                                   cudaStream_t stream, bool expose_part) {
    if (!rank || rank >= peers_.size() || slot >= input_sources_.size() || bytes > part_bytes_) {
        throw std::invalid_argument("invalid expert-parallel part, slot or rank");
    }
    Peer& peer = peers_.at(rank);
    const bool direct = direct_link(peer.up->transport());
    if (expose_part && !can_expose_part(rank)) {
        throw std::invalid_argument("expert-parallel part view requires verified root peer loads");
    }
    if (!expose_part && bytes > peer.received.bytes) {
        throw std::invalid_argument("expert-parallel reply exceeds the local receipt; expose its peer view");
    }
    peer.expose_part = expose_part;
    // A zero-byte direct transfer records the producer fence without copying its part.
    // The root's gather kernel is the consumer, ordered after collect.
    const std::size_t copy_bytes = expose_part ? 0 : bytes;
    if (direct) {
        peer.up->direct_send(peer.part.p, peer.received.p, copy_bytes, slot, stream);
    } else {
        peer.up->send(peer.part.p, bytes, slot, stream);
    }
    if (graph_waits_) {
        DeviceBinding bind(peer.device);
        peer.reply_waits = stream_capture_id(stream) != 0;
    }
    if (peer.reply_waits) {
        peer.reply_bytes = copy_bytes;
        peer.reply_slot  = slot;
    } else if (direct) {
        peer.up->direct_recv(peer.part.p, peer.received.p, copy_bytes, slot, receipt_);
    } else {
        peer.up->recv(peer.received.p, bytes, slot, receipt_);
    }
}

std::vector<void*> ExpertParallelExchange::collect(cudaStream_t stream) {
    DeviceBinding bind(root_device_);
    // The replies of a call are alike: the ranks' streams share its capture.
    if (peers_[1].reply_waits) {
        for (std::size_t r = 1; r < peers_.size(); ++r) {
            const Peer& peer = peers_[r];
            if (direct_link(peer.up->transport())) {
                peer.up->direct_recv(peer.part.p, peer.received.p, peer.reply_bytes,
                                     peer.reply_slot, stream);
            } else {
                peer.up->recv(peer.received.p, peer.reply_bytes, peer.reply_slot, stream);
            }
        }
    } else {
        CUDA_CHECK(cudaEventRecord(parts_ready_, receipt_));
        prefill_profile::Scope wait("moe_collect_wait", stream);
        CUDA_CHECK(cudaStreamWaitEvent(stream, parts_ready_, 0));
    }
    std::vector<void*> out;
    out.reserve(peers_.size() - 1);
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        const auto& peer = peers_[r];
        out.push_back(peer.expose_part ? peer.part.p : peer.received.p);
    }
    return out;
}

std::size_t ExpertParallelExchange::device_bytes(std::size_t rank) const {
    if (rank == 0) {
        std::size_t bytes = 0;
        for (const auto& peer : peers_) { bytes += peer.received.bytes; }
        return bytes;
    }
    return input_bytes_ + part_bytes_;
}

LinkTransport ExpertParallelExchange::input_transport(std::size_t rank) const {
    const auto& peer = peers_.at(rank);
    if (!rank) { throw std::out_of_range("root has no expert exchange input link"); }
    return peer.down ? peer.down->transport() : LinkTransport::StagedHost;
}

LinkTransport ExpertParallelExchange::output_transport(std::size_t rank) const {
    if (!rank) { throw std::out_of_range("root has no expert exchange output link"); }
    return peers_.at(rank).up->transport();
}

std::size_t ExpertParallelExchange::pinned_staging_bytes() const {
    std::size_t bytes = shared_ ? 2 * input_bytes_ : 0;
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        const auto& p = peers_[r];
        if (p.down && p.down->transport() == LinkTransport::StagedHost) {
            bytes += p.down->slots() * p.down->slot_bytes();
        }
        if (p.up->transport() == LinkTransport::StagedHost) {
            bytes += p.up->slots() * p.up->slot_bytes();
        }
    }
    return bytes;
}

} // namespace ninfer
