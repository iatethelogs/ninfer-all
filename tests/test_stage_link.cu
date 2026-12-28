// Qualification of `StageLink`, the boundary transfer between pipeline stages.
//
// Two physical cards are not needed for the protocol: every hazard here is an ordering question
// between streams, and a stage boundary is a memcpy plus a fence whichever device the two ends live
// on. Three ranks are therefore placed on device 0, with `force_staged` selecting the real pinned
// host path rather than the same-device shortcut. What that cannot show is a wrong-device pointer,
// which shared-device ranks hide; that is checked on real hardware.
//
// The reuse ordering is asserted on the captured graph rather than by racing two streams: a race
// harness has no power on Windows, where holding one stream also stalls the driver's submission of
// another stream's copies whether or not the fence exists. The graph states the dependency outright.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_parallel.h"
#include "core/growable_region.h"
#include "core/prefill_profile.h"
#include "core/stage_link.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

namespace {

using ninfer::test::cuda_unavailable;

int expect(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << "expectation failed: " << label << '\n';
    return 1;
}

template <class Fn>
int expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) {
        return 0;
    }
    std::cerr << "expectation failed: " << label << " (nothing was thrown)\n";
    return 1;
}

std::vector<std::uint8_t> pattern(std::size_t bytes, std::uint32_t seed) {
    std::vector<std::uint8_t> out(bytes);
    for (std::size_t index = 0; index < bytes; ++index) {
        out[index] = static_cast<std::uint8_t>((index * 31U + seed * 97U + 1U) & 0xFFU);
    }
    return out;
}

int expect_payload(const std::vector<std::uint8_t>& actual, const std::vector<std::uint8_t>& want,
                   const char* label) {
    if (actual == want) { return 0; }
    std::size_t first = 0;
    while (first < want.size() && actual[first] == want[first]) { ++first; }
    std::cerr << "expectation failed: " << label << " (first difference at byte " << first
              << ": got " << static_cast<int>(actual[first]) << ", wanted "
              << static_cast<int>(want[first]) << ")\n";
    return 1;
}

class DeviceBytes {
public:
    explicit DeviceBytes(std::size_t bytes) : bytes_(bytes) { CUDA_CHECK(cudaMalloc(&data_, bytes)); }
    ~DeviceBytes() {
        if (data_ != nullptr) { (void)cudaFree(data_); }
    }
    DeviceBytes(const DeviceBytes&)            = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;

    [[nodiscard]] void* get() const noexcept { return data_; }
    void upload(const std::vector<std::uint8_t>& bytes) const {
        CUDA_CHECK(cudaMemcpy(data_, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    // cudaMemset is asynchronous with respect to the host and the rank streams are non-blocking, so
    // settle it before a transfer that would otherwise race the zeroing.
    void clear() const {
        CUDA_CHECK(cudaMemset(data_, 0, bytes_));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    [[nodiscard]] std::vector<std::uint8_t> download() const {
        std::vector<std::uint8_t> out(bytes_);
        CUDA_CHECK(cudaMemcpy(out.data(), data_, bytes_, cudaMemcpyDeviceToHost));
        return out;
    }

private:
    void* data_       = nullptr;
    std::size_t bytes_ = 0;
};

std::vector<cudaGraphNode_t> graph_nodes(cudaGraph_t graph) {
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    if (count != 0) { CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count)); }
    return nodes;
}

// The one memcpy node of `kind` that reads `source` or writes `destination`. Null if none matches
// or the identity is ambiguous.
cudaGraphNode_t find_memcpy(cudaGraph_t graph, cudaMemcpyKind kind, const void* source,
                            const void* destination) {
    cudaGraphNode_t found = nullptr;
    for (const cudaGraphNode_t node : graph_nodes(graph)) {
        cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeMemcpy) { continue; }
        cudaMemcpy3DParms params{};
        CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node, &params));
        if (params.kind != kind) { continue; }
        if (source != nullptr && params.srcPtr.ptr != source) { continue; }
        if (destination != nullptr && params.dstPtr.ptr != destination) { continue; }
        if (found != nullptr) { return nullptr; }
        found = node;
    }
    return found;
}

bool depends_on(cudaGraph_t graph, cudaGraphNode_t from, cudaGraphNode_t to) {
    std::size_t edges = 0;
    // CUDA 13 dropped the four-argument form: the edge-data array is passed explicitly.
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
#else
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, &edges));
#endif
    std::vector<cudaGraphNode_t> sources(edges);
    std::vector<cudaGraphNode_t> destinations(edges);
    if (edges != 0) {
#if CUDART_VERSION >= 13000
        CUDA_CHECK(cudaGraphGetEdges(graph, sources.data(), destinations.data(), nullptr, &edges));
#else
        CUDA_CHECK(cudaGraphGetEdges(graph, sources.data(), destinations.data(), &edges));
#endif
    }
    std::deque<cudaGraphNode_t> pending{from};
    std::vector<cudaGraphNode_t> seen{from};
    while (!pending.empty()) {
        const cudaGraphNode_t node = pending.front();
        pending.pop_front();
        if (node == to) { return true; }
        for (std::size_t edge = 0; edge < edges; ++edge) {
            if (sources[edge] != node) { continue; }
            const cudaGraphNode_t next = destinations[edge];
            if (std::find(seen.begin(), seen.end(), next) != seen.end()) { continue; }
            seen.push_back(next);
            pending.push_back(next);
        }
    }
    return false;
}

// Payloads below, at and above the pipelining threshold, and one that does not divide evenly into
// pieces.
constexpr std::size_t kSizes[] = {4096, 100U << 10, 1U << 20, (3U << 20) + 37};
constexpr std::size_t kSlotBytes = (3U << 20) + 4096;

// Every peer sends its input back and rank 0 keeps the replies side by side. Calls alternate between
// the two slots and between one piece and four, eagerly, inside one capture that is replayed, and
// eagerly again.
int check_expert_exchange(const ninfer::DeviceContext& ctx, bool force_staged,
                          bool graph_waits = false, bool prefer_peer = false,
                          bool prefer_read = false, bool prefer_input_read = false,
                          bool expose_parts = false) {
    int failures = 0;
    constexpr std::size_t large = ninfer::kLinkMinimumPipelinedBytes + 13;
    constexpr std::size_t sizes[] = {large, 4096, 4096, large, large};
    ninfer::ExpertParallelExchange exchange(ctx, large, large, force_staged, graph_waits,
                                             prefer_peer, prefer_read, prefer_input_read,
                                             expose_parts ? 4096U : 0U);
    using ninfer::LinkTransport;
    std::size_t direct_copies = 0, staged_inputs = 0, staged_outputs = 0, exposed = 0;
    std::vector<LinkTransport> down_routes, up_routes;
    for (std::size_t r = 1; r < ctx.size(); ++r) {
        const auto expected = [&](std::size_t from, std::size_t to) {
            return ninfer::ordered_link_transport(ctx.same_physical_device(from, to), force_staged,
                prefer_peer, ctx.peer_access(from, to), ctx.peer_access(to, from),
                prefer_read || (from == 0 && prefer_input_read));
        };
        const auto down = exchange.input_transport(r), up = exchange.output_transport(r);
        failures += expect(down == expected(0, r) && up == expected(r, 0),
                            "expert link selects verified transport in both directions");
        direct_copies += ninfer::direct_link(down) + ninfer::direct_link(up);
        exposed += expose_parts && exchange.can_expose_part(r);
        staged_inputs += down == LinkTransport::StagedHost;
        staged_outputs += up == LinkTransport::StagedHost;
        down_routes.push_back(down);
        up_routes.push_back(up);
    }
    failures += expect(exchange.device_bytes(0) == (ctx.size() - 1 - exposed) * large + exposed * 4096,
                       "only verified peer views shrink the root receipt");
    const auto expected_pinned = 2 * large * (std::size_t(staged_inputs != 0) + staged_outputs);
    failures += expect(exchange.pinned_staging_bytes() == expected_pinned &&
                       ninfer::expert_staging_bytes(down_routes, up_routes, large, large) == expected_pinned,
                       "only host fallback peers allocate pinned slots");
    const auto root = ctx.rank(0).stream;
    bool bad_reply = false, bad_receive = false;
    try { exchange.reply(0, large, 0, root); } catch (const std::invalid_argument&) { bad_reply = true; }
    try { (void)exchange.receive(1, large, 2, root); }
    catch (const std::invalid_argument&) { bad_receive = true; }
    failures += expect(bad_reply && bad_receive, "invalid expert exchange rank/slot is rejected");
    DeviceBytes shared_source(large); // the real Mistral pack is reused every layer
    std::vector<std::unique_ptr<DeviceBytes>> inputs, outputs;
    for (const std::size_t bytes : sizes) {
        inputs.push_back(std::make_unique<DeviceBytes>(bytes));
        outputs.push_back(std::make_unique<DeviceBytes>((ctx.size() - 1) * bytes));
    }
    const auto fill = [&](std::uint32_t seed) {
        for (std::size_t call = 0; call < inputs.size(); ++call) {
            inputs[call]->upload(pattern(sizes[call], seed + std::uint32_t(call)));
            outputs[call]->clear();
        }
        ctx.synchronize();
    };
    const auto queue = [&] {
        for (std::size_t call = 0; call < inputs.size(); ++call) {
            const std::size_t bytes = sizes[call];
            CUDA_CHECK(cudaMemcpyAsync(shared_source.get(), inputs[call]->get(), bytes,
                                       cudaMemcpyDeviceToDevice, root));
            const auto slot = exchange.send(shared_source.get(), bytes, root);
            for (std::size_t rank = 1; rank < ctx.size(); ++rank) {
                ninfer::RankBinding bind(ctx, rank);
                const auto stream    = ctx.rank(rank).stream;
                const auto* received = exchange.receive(rank, bytes, slot, stream);
                CUDA_CHECK(cudaMemcpyAsync(exchange.part(rank), received, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                exchange.reply(rank, bytes, slot, stream,
                               expose_parts && bytes > 4096 && exchange.can_expose_part(rank));
            }
            const auto replies = exchange.collect(root);
            for (std::size_t peer = 0; peer < replies.size(); ++peer) {
                const bool view = expose_parts && bytes > 4096 && exchange.can_expose_part(peer + 1);
                failures += expect(replies[peer] == (view ? exchange.part(peer + 1) :
                                                         exchange.received(peer + 1)),
                                   "collect returns exact current peer view or local receipt");
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(outputs[call]->get()) + peer * bytes,
                    replies[peer], bytes, cudaMemcpyDeviceToDevice, root));
            }
        }
    };
    const auto check_round = [&](std::uint32_t seed, const char* label) {
        ctx.synchronize();
        for (std::size_t call = 0; call < inputs.size(); ++call) {
            const auto sent = pattern(sizes[call], seed + std::uint32_t(call));
            std::vector<std::uint8_t> want;
            for (std::size_t peer = 1; peer < ctx.size(); ++peer) {
                want.insert(want.end(), sent.begin(), sent.end());
            }
            failures += expect_payload(outputs[call]->download(), want, label);
        }
    };
    fill(200);
    {
        ninfer::prefill_profile::Session profile(512, 512);
        {
            ninfer::prefill_profile::Section section("moe_test");
            queue();
        }
        const auto summary = profile.report(root, 0, 0);
        std::size_t direct = 0, d2h = 0, h2d = 0;
        for (const auto& [key, total] : summary.totals) {
            const auto& [dev, group, stage, source, destination] = key;
            if (group != "moe_test") { continue; }
            if (stage == "p2p_read" || stage == "p2p_write") { direct += total.bytes; }
            if (stage == "staged_d2h" || stage == "shared_input_d2h") { d2h += total.bytes; }
            if (stage == "staged_h2d" || stage == "shared_input_h2d") { h2d += total.bytes; }
        }
        std::size_t payload = 0;
        for (const auto size : sizes) { payload += size; }
        failures += expect(summary.dropped == 0, "expert exchange profile reads all events");
        const auto views_payload = sizes[0] + sizes[3] + sizes[4];
        failures += expect(direct == direct_copies * payload - exposed * views_payload,
                           "expert profile omits copies for borrowed peer part views");
        failures += expect(d2h == (std::size_t(staged_inputs != 0) + staged_outputs) * payload,
                           "expert profile counts a shared host download only once");
        failures += expect(h2d == (staged_inputs + staged_outputs) * payload,
                           "expert profile counts every host upload");
    }
    check_round(200, "an eager expert exchange delivers every peer's bytes");

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(root, cudaStreamCaptureModeThreadLocal));
    queue();
    const cudaError_t end = cudaStreamEndCapture(root, &graph);
    failures += expect(end == cudaSuccess && graph != nullptr,
                       "the calls of an expert exchange capture into one graph");
    if (end == cudaSuccess && graph != nullptr) {
        // Every direct link must be exactly one cross-device memcpy per call: verifying the
        // graph nodes catches an accidental host bounce even when values happen to agree.
        std::size_t n = 0, cross = 0, host = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
        std::vector<cudaGraphNode_t> nodes(n);
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
        for (auto node : nodes) {
            cudaGraphNodeType type;
            CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeMemcpy) { continue; }
            cudaMemcpy3DParms params{};
            CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node, &params));
            cudaPointerAttributes src{}, dst{};
            CUDA_CHECK(cudaPointerGetAttributes(&src, params.srcPtr.ptr));
            CUDA_CHECK(cudaPointerGetAttributes(&dst, params.dstPtr.ptr));
            if (src.type == cudaMemoryTypeDevice && dst.type == cudaMemoryTypeDevice &&
                src.device != dst.device) { ++cross; }
            if (src.type == cudaMemoryTypeHost || dst.type == cudaMemoryTypeHost) { ++host; }
        }
        failures += expect(cross == direct_copies * inputs.size(),
                           "expert graphs contain one copy per direct link per call");
        failures += expect(expected_pinned == 0 ? host == 0 : host != 0,
                           "expert graph contains host copies only when fallback is needed");
        cudaGraphExec_t executable = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (const std::uint32_t seed : {300U, 400U}) {
            fill(seed);
            CUDA_CHECK(cudaGraphLaunch(executable, root));
            check_round(seed, "a replayed expert exchange delivers every peer's bytes");
        }
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        (void)cudaGetLastError();
    }
    fill(500);
    queue();
    check_round(500, "an eager expert exchange after a capture delivers every peer's bytes");
    return failures;
}

// The Mistral holder's direct link has no staging buffer. Exercise the exact ordered round
// trip with two physical GPUs, distinct buffers, graph capture and repeated replay. When this
// host has no peer mapping, only the explicitly tested fallback can run.
int check_ordered_holder_link(ninfer::DeviceContext& ctx, bool force_staged, std::size_t bytes,
                              bool prefer_read = false) {
    using ninfer::LinkTransport;
    int failures = 0;
    const ninfer::StageLinkOptions options{.slot_bytes = bytes,
                                          .force_staged = force_staged,
                                          .prefer_peer = true,
                                          .prefer_peer_read = prefer_read};
    ninfer::StageLink down(ctx, 0, 1, options);
    ninfer::StageLink up(ctx, 1, 0, options);
    const auto expected = [&](std::size_t from, std::size_t to) {
        if (force_staged) { return LinkTransport::StagedHost; }
        if (prefer_read && ctx.peer_access(to, from)) { return LinkTransport::PeerRead; }
        if (ctx.peer_access(from, to)) { return LinkTransport::PeerWrite; }
        if (ctx.peer_access(to, from)) { return LinkTransport::PeerRead; }
        return LinkTransport::StagedHost;
    };
    failures += expect(down.transport() == expected(0, 1), "ordered down uses verified P2P");
    failures += expect(up.transport() == expected(1, 0), "ordered up uses verified P2P");

    ninfer::DeviceBinding root(ctx.rank(0).device);
    ninfer::DeviceBuffer source(bytes), destination(bytes), position(sizeof(int)), returned(sizeof(int));
    ninfer::DeviceBuffer middle, peer_position;
    {
        ninfer::DeviceBinding peer(ctx.rank(1).device);
        middle = ninfer::DeviceBuffer(bytes);
        peer_position = ninfer::DeviceBuffer(sizeof(int));
    }
    const auto from  = ctx.rank(0).stream;
    const auto to    = ctx.rank(1).stream;
    const bool paired = ninfer::direct_link(down.transport());
    ninfer::StageLink pos_up(ctx, 1, 0, {.slot_bytes = sizeof(int), .force_staged = force_staged,
                                          .prefer_peer = true, .prefer_peer_read = prefer_read});
    const auto round = [&] {
        if (paired) {
            down.ordered_transfer_pair(source.p, middle.p, bytes, position.p, peer_position.p,
                                       sizeof(int), 0, from, to);
        } else {
            down.ordered_transfer(source.p, middle.p, bytes, 0, from, to);
        }
        up.ordered_transfer(middle.p, destination.p, bytes, 0, to, from);
        if (paired) { pos_up.ordered_transfer(peer_position.p, returned.p, sizeof(int), 0, to, from); }
    };
    const auto fill = [&](unsigned seed) {
        const auto sent = pattern(bytes, seed);
        CUDA_CHECK(cudaMemcpy(source.p, sent.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(destination.p, 0, bytes));
        const int pos = int(seed * 19 + 10);
        CUDA_CHECK(cudaMemcpy(position.p, &pos, sizeof(pos), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(returned.p, 0, sizeof(pos)));
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    const auto verify = [&](unsigned seed) {
        ctx.synchronize();
        std::vector<std::uint8_t> got(bytes);
        CUDA_CHECK(cudaMemcpy(got.data(), destination.p, bytes, cudaMemcpyDeviceToHost));
        failures += expect_payload(got, pattern(bytes, seed), "ordered round trip exact bytes");
        if (paired) {
            int pos = 0;
            CUDA_CHECK(cudaMemcpy(&pos, returned.p, sizeof(pos), cudaMemcpyDeviceToHost));
            failures += expect(pos == int(seed * 19 + 10), "paired position survives graph replay");
        }
    };
    fill(1);
    {
        ninfer::prefill_profile::Session profile(512, 512);
        {
            ninfer::prefill_profile::Section section("holder_test");
            round();
        }
        const auto summary = profile.report(from, 0, 0);
        failures += expect(summary.dropped == 0, "profile reads all cross-device timings");
        const auto check_direction = [&](LinkTransport transport, int source_dev, int dest_dev) {
            if (!ninfer::direct_link(transport)) { return; }
            using Key = ninfer::prefill_profile::Session::Key;
            const bool read = transport == LinkTransport::PeerRead;
            const Key key{read ? dest_dev : source_dev, "holder_test",
                          read ? "p2p_read" : "p2p_write", source_dev, dest_dev};
            const auto it = summary.totals.find(key);
            const auto count = paired ? 2U : 1U;
            const auto payload = bytes + (paired ? sizeof(int) : 0U);
            failures += expect(it != summary.totals.end() && it->second.calls == count &&
                                it->second.bytes == payload,
                                "P2P profile counts copies on their actual issuing device");
        };
        check_direction(down.transport(), ctx.rank(0).device, ctx.rank(1).device);
        check_direction(up.transport(), ctx.rank(1).device, ctx.rank(0).device);
    }
    verify(1);
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal));
    round();
    CUDA_CHECK(cudaStreamEndCapture(from, &graph));
    if (ninfer::direct_link(down.transport()) && ninfer::direct_link(up.transport())) {
        std::size_t n = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
        std::vector<cudaGraphNode_t> nodes(n);
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
        unsigned copies = 0;
        for (auto node : nodes) {
            cudaGraphNodeType type;
            CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeMemcpy) { continue; }
            cudaMemcpy3DParms params{};
            CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node, &params));
            cudaPointerAttributes src{}, dst{};
            CUDA_CHECK(cudaPointerGetAttributes(&src, params.srcPtr.ptr));
            CUDA_CHECK(cudaPointerGetAttributes(&dst, params.dstPtr.ptr));
            failures += expect(src.type == cudaMemoryTypeDevice &&
                                   dst.type == cudaMemoryTypeDevice && src.device != dst.device,
                               "P2P graph copies directly between device buffers");
            ++copies;
        }
        failures += expect(copies == 4, "paired activation and position copies in each direction");
    }
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (unsigned seed : {2U, 3U, 4U}) {
        fill(seed);
        CUDA_CHECK(cudaGraphLaunch(executable, from));
        verify(seed);
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    fill(5);
    round();
    verify(5);
    std::cout << "ordered holder transfer: " << ninfer::link_transport_name(down.transport())
              << " / " << ninfer::link_transport_name(up.transport()) << '\n';
    return failures;
}

// Force the remote endpoint to issue both copies even when peer access is bidirectional.
// Unlike cudaMalloc, the root's GrowableRegion is mapped only on the owning device. The
// CUDA graph must use the root-local cudaMalloc bridge rather than touching that VMM from
// the peer's stream. This is the protocol used by Mistral's asymmetric topology.
int check_owner_only_vmm_bridge(ninfer::DeviceContext& ctx) {
    using ninfer::LinkTransport;
    const auto root_id = ctx.rank(0).device;
    if (!ctx.peer_access(1, 0) || !ninfer::vmm::granularity(root_id)) { return 0; }
    constexpr std::size_t bytes = 4096;
    ninfer::DeviceBinding root(root_id);
    ninfer::GrowableRegion loan(2 * bytes, {.device = root_id});
    if (!loan.map(0, 2 * bytes)) { throw std::runtime_error("VMM bridge test could not map loan"); }
    auto* src = static_cast<std::byte*>(loan.data());
    auto* dst = src + bytes;
    ninfer::DeviceBuffer bridge(bytes), middle;
    {
        ninfer::DeviceBinding bind(ctx.rank(1).device);
        middle = ninfer::DeviceBuffer(bytes);
    }
    ninfer::StageLink down(ctx, 0, 1, {.slot_bytes = bytes, .prefer_peer = true,
                                       .prefer_peer_read = true});
    ninfer::StageLink up(ctx, 1, 0, {.slot_bytes = bytes, .prefer_peer = true});
    int failures = expect(down.transport() == LinkTransport::PeerRead &&
                              up.transport() == LinkTransport::PeerWrite,
                          "asymmetric holder copies use the peer's verified access");
    const auto from = ctx.rank(0).stream, to = ctx.rank(1).stream;
    const auto round = [&] {
        CUDA_CHECK(cudaMemcpyAsync(bridge.p, src, bytes, cudaMemcpyDeviceToDevice, from));
        down.ordered_transfer(bridge.p, middle.p, bytes, 0, from, to);
        up.ordered_transfer(middle.p, bridge.p, bytes, 0, to, from);
        CUDA_CHECK(cudaMemcpyAsync(dst, bridge.p, bytes, cudaMemcpyDeviceToDevice, from));
    };
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal));
    round();
    CUDA_CHECK(cudaStreamEndCapture(from, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (unsigned seed : {9U, 17U, 23U}) {
        const auto sent = pattern(bytes, seed);
        CUDA_CHECK(cudaMemcpy(src, sent.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dst, 0, bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGraphLaunch(executable, from));
        ctx.synchronize();
        std::vector<std::uint8_t> got(bytes);
        CUDA_CHECK(cudaMemcpy(got.data(), dst, bytes, cudaMemcpyDeviceToHost));
        failures += expect_payload(got, sent, "owner-only VMM bridged GPU to GPU through graph");
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return failures;
}

int run() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(count_err);
    CUDA_CHECK(cudaSetDevice(0));

    int failures = 0;

    // The context itself spans more than two ranks now.
    const int device_ids[3] = {0, 0, 0};
    ninfer::DeviceContext ctx(std::span<const int>(device_ids, 3));
    failures += expect(ctx.size() == 3, "a context holds three ranks");
    failures += expect(ctx.model_parallel(), "three ranks are model parallel");
    for (std::size_t rank = 0; rank < ctx.size(); ++rank) {
        failures += expect(ctx.rank(rank).index == rank, "a rank knows its own index");
        failures += expect(ctx.rank(rank).stream != nullptr, "each rank owns a compute stream");
    }
    failures += expect(ctx.rank(0).stream != ctx.rank(1).stream &&
                           ctx.rank(1).stream != ctx.rank(2).stream,
                       "ranks on one card still get distinct streams");
    failures += expect(ctx.same_physical_device(0, 2), "ranks sharing a card are grouped");
    failures += expect_throws([&] { (void)ctx.rank(3); }, "a rank past the end is rejected");

    // Profiling does not alter payloads and counts each physical transfer once, even when a
    // staged payload is pipelined. A session is explicitly armed here independently of its env.
    {
        constexpr std::size_t bytes = 512 * 1024 + 7;
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = bytes, .force_staged = true});
        DeviceBytes source(bytes), destination(bytes);
        const auto sent = pattern(bytes, 314);
        source.upload(sent);
        const auto from = ctx.rank(0).stream, to = ctx.rank(1).stream;
        cudaEvent_t join = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
        {
            ninfer::prefill_profile::Session profile(512, 512);
            {
                ninfer::prefill_profile::Section section("test");
                link.ordered_transfer(source.get(), destination.get(), bytes, 0, from, to);
                CUDA_CHECK(cudaEventRecord(join, to));
                CUDA_CHECK(cudaStreamWaitEvent(from, join, 0));
            }
            const auto summary = profile.report(from, 0, 0);
            using Key = ninfer::prefill_profile::Session::Key;
            const auto d2h = summary.totals.find(Key{0, "test", "staged_d2h", 0, -1});
            const auto h2d = summary.totals.find(Key{0, "test", "staged_h2d", -1, 0});
            failures += expect(summary.dropped == 0, "profile does not drop transfer timings");
            failures += expect(d2h != summary.totals.end() && d2h->second.bytes == bytes &&
                                d2h->second.calls == ninfer::kLinkPipelineDepth,
                                "profile counts exact D2H payload bytes");
            failures += expect(h2d != summary.totals.end() && h2d->second.bytes == bytes &&
                                h2d->second.calls == ninfer::kLinkPipelineDepth,
                                "profile counts exact H2D payload bytes");
            failures += expect_payload(destination.download(), sent, "profiled staged transfer preserves payload");
        }
        failures += expect(ninfer::prefill_profile::active == nullptr, "profiling is scoped");
        CUDA_CHECK(cudaEventDestroy(join));
    }

    // A ring of device slots past the card is refused as DeviceMemoryExhausted, which a load that
    // chose its own drafts takes as the cue to load again without them.
    {
        std::size_t free  = 0;
        std::size_t total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        bool exhausted = false;
        try {
            ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = total + (1ULL << 30)});
        } catch (const ninfer::DeviceMemoryExhausted&) {
            exhausted = true;
        }
        failures += expect(exhausted, "device slots past the card are DeviceMemoryExhausted");
        failures += expect(cudaGetLastError() == cudaSuccess, "the refusal leaves no last error");
    }

    // The expert exchange: three ranks of one card, by links and forced to the shared download, then
    // ranks over the cards of the host, where one on rank 0's card keeps its link beside the others'
    // download.
    failures += check_expert_exchange(ctx, false);
    failures += check_expert_exchange(ctx, true);
    // Captured calls whose replies rank 0's stream receives, as in a graph that waits for a host
    // service.
    failures += check_expert_exchange(ctx, false, true);
    failures += check_expert_exchange(ctx, true, true);
    if (count > 1) {
        const int pair[2] = {0, 1};
        {
            ninfer::DeviceContext cards(std::span<const int>(pair, 2));
            for (const std::size_t bytes : {std::size_t(19), std::size_t((1U << 20) + 37)}) {
                failures += check_ordered_holder_link(cards, false, bytes);
                failures += check_ordered_holder_link(cards, true, bytes);
                if (cards.peer_access(0, 1) || cards.peer_access(1, 0)) {
                    failures += check_ordered_holder_link(cards, false, bytes, true);
                }
            }
            failures += check_owner_only_vmm_bridge(cards);
            if (!cards.peer_access(0, 1) && !cards.peer_access(1, 0)) {
                std::cout << "SKIP: direct P2P path, no verified peer access\n";
            }
        }
        const int spread[4] = {0, 1, 2, 0};
        for (const std::size_t ranks : {2U, 3U, 4U}) {
            if (ranks > 2 && count < 3) { continue; }
            ninfer::DeviceContext cards(std::span<const int>(spread, ranks));
            failures += check_expert_exchange(cards, false);
            failures += check_expert_exchange(cards, false, true);
            failures += check_expert_exchange(cards, false, false, true);
            failures += check_expert_exchange(cards, false, true, true);
            failures += check_expert_exchange(cards, false, true, true, true);
            failures += check_expert_exchange(cards, false, false, true, false, true);
            failures += check_expert_exchange(cards, false, true, true, false, true);
            failures += check_expert_exchange(cards, false, false, true, false, true, true);
            failures += check_expert_exchange(cards, false, true, true, false, true, true);
            failures += check_expert_exchange(cards, true, true, true);
        }
        CUDA_CHECK(cudaSetDevice(ctx.rank(0).device)); // the last context left another card current
    }

    // 1. Byte integrity, every transport and size, ring reused many times over.
    for (const bool force_staged : {true, false}) {
        ninfer::StageLink link(ctx, 0, 1,
                               {.slot_bytes = kSlotBytes, .slots = 2, .force_staged = force_staged});
        failures += expect(link.transport() == (force_staged ? ninfer::LinkTransport::StagedHost
                                                              : ninfer::LinkTransport::Local),
                           "transport follows the topology and the override");
        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;
        for (const std::size_t bytes : kSizes) {
            DeviceBytes source(bytes);
            DeviceBytes destination(bytes);
            for (std::uint32_t round = 0; round < 8; ++round) {
                const auto sent = pattern(bytes, round + 1);
                source.upload(sent);
                destination.clear();
                link.send(source.get(), bytes, round % link.slots(), from);
                link.recv(destination.get(), bytes, round % link.slots(), to);
                ctx.synchronize();
                failures += expect_payload(destination.download(), sent,
                                           force_staged ? "staged transfer delivers its bytes"
                                                        : "local transfer delivers its bytes");
            }
        }
    }

    // 2. Two hops, 0 -> 1 -> 2, which is a three-stage pipeline's boundaries.
    {
        ninfer::StageLink first(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        ninfer::StageLink second(ctx, 1, 2, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes a(bytes), b(bytes), c(bytes);
        const auto sent = pattern(bytes, 77);
        a.upload(sent);
        b.clear();
        c.clear();
        first.send(a.get(), bytes, 0, ctx.rank(0).stream);
        first.recv(b.get(), bytes, 0, ctx.rank(1).stream);
        second.send(b.get(), bytes, 0, ctx.rank(1).stream);
        second.recv(c.get(), bytes, 0, ctx.rank(2).stream);
        ctx.synchronize();
        failures += expect_payload(c.download(), sent, "a payload crosses two stage boundaries");
    }

    // 3. Payload halves captured into separate graphs, fences issued eagerly between launches. This
    //    is the shape of a per-stage graph pipeline: no event ever crosses a graph.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes source(bytes);
        DeviceBytes destination(bytes);
        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;

        cudaGraph_t send_graph = nullptr;
        cudaGraph_t recv_graph = nullptr;
        // One graph per slot: the slot index is baked into the memcpy node.
        cudaGraphExec_t send_exec[2]{};
        cudaGraphExec_t recv_exec[2]{};
        for (std::size_t slot = 0; slot < 2; ++slot) {
            CUDA_CHECK(cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal));
            link.send_payload(source.get(), bytes, slot, from);
            CUDA_CHECK(cudaStreamEndCapture(from, &send_graph));
            CUDA_CHECK(cudaGraphInstantiate(&send_exec[slot], send_graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(send_graph));

            CUDA_CHECK(cudaStreamBeginCapture(to, cudaStreamCaptureModeThreadLocal));
            link.recv_payload(destination.get(), bytes, slot, to);
            CUDA_CHECK(cudaStreamEndCapture(to, &recv_graph));
            CUDA_CHECK(cudaGraphInstantiate(&recv_exec[slot], recv_graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(recv_graph));
        }

        for (std::uint32_t round = 0; round < 8; ++round) {
            const std::size_t slot = round % 2;
            const auto sent        = pattern(bytes, 500 + round);
            source.upload(sent);
            destination.clear();
            link.wait_drained(slot, from);
            CUDA_CHECK(cudaGraphLaunch(send_exec[slot], from));
            link.mark_filled(slot, from);
            link.wait_filled(slot, to);
            CUDA_CHECK(cudaGraphLaunch(recv_exec[slot], to));
            link.mark_drained(slot, to);
            ctx.synchronize();
            failures += expect_payload(destination.download(), sent,
                                       "payload halves delivered through separate graphs");
        }
        for (std::size_t slot = 0; slot < 2; ++slot) {
            CUDA_CHECK(cudaGraphExecDestroy(send_exec[slot]));
            CUDA_CHECK(cudaGraphExecDestroy(recv_exec[slot]));
        }
    }

    // 4. Reuse ordering, read off the graph. Two sends through the same slot with one receive
    //    between them: the second send's D2H must depend on the receive's H2D, or it could overwrite
    //    staging the receiver is still reading.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes first_source(bytes), second_source(bytes), first_destination(bytes),
            second_destination(bytes);
        const auto first  = pattern(bytes, 900);
        const auto second = pattern(bytes, 901);
        first_source.upload(first);
        second_source.upload(second);
        first_destination.clear();
        second_destination.clear();

        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;
        cudaEvent_t join        = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));

        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal));
        link.send(first_source.get(), bytes, 0, from);
        link.recv(first_destination.get(), bytes, 0, to);
        link.send(second_source.get(), bytes, 0, from);
        link.recv(second_destination.get(), bytes, 0, to);
        // The receiving rank forked into the capture through the fence; join it back so the
        // capture can close on its origin stream.
        CUDA_CHECK(cudaEventRecord(join, to));
        CUDA_CHECK(cudaStreamWaitEvent(from, join, 0));
        CUDA_CHECK(cudaStreamEndCapture(from, &graph));
        failures += expect(graph != nullptr, "two eager transfers capture into one graph");

        const cudaGraphNode_t first_upload =
            find_memcpy(graph, cudaMemcpyHostToDevice, nullptr, first_destination.get());
        const cudaGraphNode_t second_download =
            find_memcpy(graph, cudaMemcpyDeviceToHost, second_source.get(), nullptr);
        if (first_upload == nullptr || second_download == nullptr) {
            failures += expect(false, "the graph carries both transfers' first pieces");
        } else {
            failures += expect(depends_on(graph, first_upload, second_download),
                               "reusing a slot waits for the receiver to drain it");
        }

        cudaGraphExec_t executable = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, from));
        ctx.synchronize();
        failures += expect_payload(first_destination.download(), first,
                                   "the first captured transfer delivers its payload");
        failures += expect_payload(second_destination.download(), second,
                                   "the second captured transfer delivers its payload");
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaEventDestroy(join));
    }

    // 6. One slot used eagerly, then inside a capture, then eagerly again: the capture must not wait
    //    on an event that was last recorded outside it (cudaErrorStreamCaptureIsolation), and the
    //    eager use after it must still be ordered.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes source(bytes);
        DeviceBytes destination(bytes);
        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;
        cudaEvent_t join        = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));

        const auto eager_round = [&](std::uint32_t seed, const char* label) {
            const auto sent = pattern(bytes, seed);
            source.upload(sent);
            destination.clear();
            link.send(source.get(), bytes, 0, from);
            link.recv(destination.get(), bytes, 0, to);
            ctx.synchronize();
            failures += expect_payload(destination.download(), sent, label);
        };
        eager_round(700, "eager use before a capture delivers its bytes");

        cudaGraph_t graph = nullptr;
        const cudaError_t begin = cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal);
        failures += expect(begin == cudaSuccess, "capture begins after eager use of the slot");
        link.send(source.get(), bytes, 0, from);
        link.recv(destination.get(), bytes, 0, to);
        CUDA_CHECK(cudaEventRecord(join, to));
        CUDA_CHECK(cudaStreamWaitEvent(from, join, 0));
        const cudaError_t end = cudaStreamEndCapture(from, &graph);
        failures += expect(end == cudaSuccess && graph != nullptr,
                           "a capture over a slot last used eagerly does not wait on the eager fence");
        if (end == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            const auto sent = pattern(bytes, 701);
            source.upload(sent);
            destination.clear();
            CUDA_CHECK(cudaGraphLaunch(exec, from));
            ctx.synchronize();
            failures += expect_payload(destination.download(), sent,
                                       "the captured use delivers its bytes on replay");
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            (void)cudaGetLastError();
        }
        eager_round(702, "eager use after a capture delivers its bytes");
        CUDA_CHECK(cudaEventDestroy(join));
    }

    // 5. Misuse is refused rather than corrupting a neighbouring slot.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = 4096, .slots = 2, .force_staged = true});
        DeviceBytes buffer(8192);
        failures += expect_throws(
            [&] { link.send(buffer.get(), 8192, 0, ctx.rank(0).stream); },
            "a payload larger than the slot is rejected");
        failures += expect_throws([&] { link.send(buffer.get(), 16, 2, ctx.rank(0).stream); },
                                  "a slot past the ring is rejected");
        failures += expect_throws(
            [&] {
                ninfer::StageLink bad(ctx, 0, 5, {.slot_bytes = 16});
            },
            "a rank outside the context is rejected");
        failures += expect_throws(
            [&] {
                ninfer::StageLink bad(ctx, 0, 1, {.slot_bytes = 0});
            },
            "an empty slot is rejected");
        ctx.synchronize();
    }

    if (failures != 0) { return 1; }
    std::cout << "stage link protocol holds\n";
    return 0;
}

} // namespace

int run_stage_link_test() {
    try {
        const auto shares = [](std::initializer_list<int> devices) {
            return ninfer::share_expert_input(std::span<const int>(devices.begin(), devices.size()));
        };
        using ninfer::LinkTransport;
        const auto route = [](auto... args) { return ninfer::ordered_link_transport(args...); };
        int routes       = expect(route(false, false, true, true, true) == LinkTransport::PeerWrite,
                                  "prefer direct write when both directions work");
        routes += expect(route(false, false, true, true, true, true) == LinkTransport::PeerRead,
                         "prefer root-owned receiver copy when both directions work");
        routes += expect(route(false, false, true, true, false, true) == LinkTransport::PeerWrite,
                         "receiver preference falls back only to verified writer");
        routes += expect(route(false, false, true, false, true) == LinkTransport::PeerRead,
                         "use reverse peer access for direct read");
        routes += expect(route(false, false, true, false, false) == LinkTransport::StagedHost,
                         "fall back without verified peer access");
        routes += expect(route(false, true, true, true, true) == LinkTransport::StagedHost,
                         "force staged overrides peer transport");
        routes += expect(route(false, false, false, true, true) == LinkTransport::StagedHost,
                         "legacy callers retain staged protocol");
        routes += expect(route(true, false, true, true, true) == LinkTransport::Local,
                         "same-device link stays local");
        const std::array<LinkTransport, 4> mixed{LinkTransport::PeerWrite, LinkTransport::StagedHost,
                                                 LinkTransport::PeerRead, LinkTransport::StagedHost};
        routes += expect(ninfer::share_staged_expert_input(mixed), "two host fallbacks share a download");
        routes += expect(!ninfer::share_staged_expert_input(std::span(mixed).first(3)),
                         "direct links do not count as host fallbacks");
        int failures = expect(!shares({0, 1}), "one rank on another card has a link of its own");
        failures += expect(shares({0, 1, 2}), "two cards share a download");
        failures += expect(shares({0, 1, 1}), "two ranks of one other card share a download");
        failures += expect(!shares({0, 0, 0}), "ranks of one card have links of their own");
        failures += expect(!shares({0, 0, 1}), "a rank on rank 0's card does not count");
        failures += expect(shares({0, 0, 1, 2}), "two cards share beside a rank on rank 0's card");
        return routes + failures + run();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
}
