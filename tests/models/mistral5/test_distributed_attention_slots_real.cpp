// Exercise the actual executor's two live slots (never let the scheduler retire one early).
#include "core/device.h"
#include "core/pinned_memory.h"
#include "runtime/engine/mistral5_core.h"
#include "../wide_decode_check.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::mistral5;

namespace {

using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

auto logits(Executor& e, unsigned rows) {
    const auto tensor = e.logits(rows);
    std::vector<std::uint16_t> out(std::size_t(tensor.ne[0]) * rows);
    CUDA_CHECK(cudaStreamSynchronize(e.head_stream()));
    CUDA_CHECK(
        cudaMemcpy(out.data(), tensor.data, out.size() * sizeof(out[0]), cudaMemcpyDeviceToHost));
    return out;
}

void fill(Executor& e, unsigned slot, unsigned length, unsigned seed) {
    e.reset(slot);
    const auto tokens = test::wide_tokens(length, seed);
    for (std::size_t at = 0; at < tokens.size();) {
        const auto n = std::min<std::size_t>(e.prompt_step(), tokens.size() - at);
        e.forward(slot, std::span(tokens).subspan(at, n), at + n == tokens.size() ? 1 : 0);
        at += n;
    }
    CUDA_CHECK(cudaStreamSynchronize(e.head_stream()));
    require(e.position(slot) == length, "prefill did not reach target");
}

struct Image {
    PinnedHostBuffer bytes;
    Snapshot snapshot;

    explicit Image(Executor& e, unsigned slot) : bytes(e.image_bytes(e.position(slot))) {
        std::byte* ptr = static_cast<std::byte*>(bytes.data());
        snapshot       = e.save_image(slot, nullptr, {&ptr, 1}, bytes.size());
        CUDA_CHECK(cudaStreamSynchronize(e.head_stream()));
    }

    void restore(Executor& e, unsigned slot) {
        e.reset(slot);
        auto* ptr = static_cast<std::byte*>(bytes.data());
        e.load_image(slot, snapshot, {&ptr, 1}, bytes.size());
        CUDA_CHECK(cudaStreamSynchronize(e.head_stream()));
    }
};

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    const char* list     = std::getenv("NINFER_MISTRAL5_DEVICES");
    if (!artifact || !list) { return 77; }
    try {
        EngineOptions options;
        options.artifact_path = artifact;
        std::stringstream in(list);
        for (std::string value; std::getline(in, value, ',');) {
            options.devices.push_back(std::stoi(value));
        }
        require(options.devices.size() >= 2, "need two or more GPUs");
        options.tensor_parallel  = true;
        options.fast_prefill = std::getenv("NINFER_MISTRAL5_TEST_FAST_PREFILL") != nullptr;
        const bool balanced      = std::getenv("NINFER_MISTRAL5_TEST_BALANCED") != nullptr;
        options.tensor_attention =
            balanced ? TensorAttention::BalancedLayers : TensorAttention::Layers;
        if (const char* route = std::getenv("NINFER_MISTRAL5_TEST_TRANSPORT")) {
            const std::string_view mode(route);
            if (mode == "host") { options.tensor_parallel_transport = TensorParallelTransport::Host; }
            else if (mode == "peer-read") { options.tensor_parallel_transport = TensorParallelTransport::PeerRead; }
            else if (mode == "peer-write") { options.tensor_parallel_transport = TensorParallelTransport::PeerWrite; }
            else { require(mode == "auto", "unknown test transport"); }
        }
        options.tensor_split.assign(options.devices.size(), 1.0);
        options.expert_residency            = ExpertResidency::Host;
        options.hybrid_experts.host_bytes   = 32ULL << 30;
        options.hybrid_experts.locked_bytes = 8ULL << 30;
        if (const char* n = std::getenv("NINFER_MISTRAL5_TEST_EXPERTS_PER_TOKEN")) {
            options.hybrid_experts.experts_per_token = std::uint32_t(std::stoul(n));
        }
        options.embedding_residency         = EmbeddingResidency::Host;
        options.kv_cache                    = KvCacheStorage::Fp8E4M3Row256;
        options.max_concurrency             = 2;
        const bool long_run = std::getenv("NINFER_MISTRAL5_LONG_CONTEXT") != nullptr;
        const bool wide = std::getenv("NINFER_MISTRAL5_TEST_WIDE") != nullptr;
        const bool fixed = std::getenv("NINFER_MISTRAL5_TEST_FIXED_CACHE") != nullptr;
        require(!(wide && fixed), "wide loan and fixed-cache tests require different allocations");
        if (fixed) { options.expert_cache_bytes = 128ULL << 20; }
        options.max_context = long_run ? 524288 : 8192;
        options.prefill_chunk = long_run || wide ? 4096 : 512;
        if (const char* chunk = std::getenv("NINFER_MISTRAL5_TEST_CHUNK")) {
            options.prefill_chunk = std::uint32_t(std::stoul(chunk));
        }
        options.cuda_graph_mode       = CudaGraphMode::On;
        options.context_cache.enabled = true;
        options.structured_output = true; // also exercise banned-word holds with rank-local GDP
        options.context_cache.host_cache_sharing = true;
        options.speculative.automatic            = false;
        options.speculative.lookup_ngram         = 3;
        options.speculative.lookup_draft_tokens  = 1;
        if (std::getenv("NINFER_MISTRAL5_TEST_MTP")) {
            options.speculative.backend      = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = 2;
        }
        DeviceContext device(options.devices);
        device.bind_to_current_thread();
        const unsigned a_len = long_run ? options.max_context - 16 : wide ? 6200 : 2600;
        const unsigned b_len = long_run ? options.max_context - 16 : wide ? 6500 : 2900;
        const std::array<unsigned, 2> slots{0, 1};
        const std::array<int, 2> anchors{2345, 6789};
        std::optional<Image> old_a, old_b;
        std::vector<std::uint16_t> old_logits;
        // An image saved with the previous layout must be readable by the new layout.
        // Destroy the first engine before loading the second; never double the GPU weights.
        if (balanced && !long_run) {
            auto base_options             = options;
            base_options.tensor_attention = TensorAttention::Layers;
            auto base                     = runtime::construct_mistral5(base_options, device);
            auto& e0                      = *base.instance->executor;
            fill(e0, 0, a_len, 13);
            fill(e0, 1, b_len, 29);
            old_a.emplace(e0, 0);
            old_b.emplace(e0, 1);
            e0.decode(slots, anchors);
            old_logits = logits(e0, 2);
        }
        auto built = runtime::construct_mistral5(options, device);
        auto& e    = *built.instance->executor;
        const bool host = options.tensor_parallel_transport == TensorParallelTransport::Host;
        const bool pull = options.tensor_parallel_transport == TensorParallelTransport::PeerRead;
        const char* input_mode = std::getenv("NINFER_MISTRAL5_MOE_INPUT");
        const bool input_read = options.tensor_parallel_transport == TensorParallelTransport::Auto &&
                                input_mode && std::string_view(input_mode) == "read";
        std::size_t staged_in = 0, staged_out = 0;
        for (std::size_t rank = 1; rank < device.size(); ++rank) {
            const auto [in, out] = e.expert_transport(rank);
            require(in == ordered_link_transport(false, host, !host,
                        device.peer_access(0, rank), device.peer_access(rank, 0), pull || input_read) &&
                    out == ordered_link_transport(false, host, !host,
                        device.peer_access(rank, 0), device.peer_access(0, rank), pull),
                    "actual expert exchange transport did not match verified topology");
            staged_in += in == LinkTransport::StagedHost;
            staged_out += out == LinkTransport::StagedHost;
        }
        require((e.expert_exchange_staging_bytes() == 0) == (staged_in + staged_out == 0),
                "all-P2P expert exchange should allocate no pinned activation slots");
        std::cout << "MoE activation pinned staging bytes " << e.expert_exchange_staging_bytes() << '\n';
        require(!e.shared_bytes(), "slots do not have their own full context");
        require(e.options().max_context == options.max_context, "context reduced");
        if (wide) {
            require(e.memory().kv_grows && e.options().prefill_chunk > 2048,
                    "startup did not retain a wide VMM-backed prefill chunk");
        }
        if (std::getenv("NINFER_MISTRAL5_TEST_CHUNK")) {
            require(e.options().prefill_chunk == options.prefill_chunk,
                    "requested qualification chunk was clamped at startup");
        }
        if (std::getenv("NINFER_MISTRAL5_TEST_MTP")) {
            require(e.draft_tokens() > 0 && e.verify_tokens() > 0,
                    "MTP qualification silently disabled drafting");
        }
        if (fixed) { require(!e.memory().kv_grows, "fixed cache unexpectedly grew"); }
        // Identify the actual DSA owner, not a rank that only has local GDP state.
        const auto remote = std::ranges::find_if(built.instance->model->layers, [](const auto& l) {
            return l.kind == '*' && l.q.rank != 0;
        });
        require(remote != built.instance->model->layers.end(), "no remote attention cache");
        const auto peer = std::size_t(remote->q.rank);
        require(e.rank_memory(peer).kv_bytes != 0, "remote attention cache has no bytes");
        const auto initial   = e.rank_memory(peer).kv_backed_bytes;
        if (balanced) {
            bool gdp_peer = false;
            for (std::size_t r = 1; r < device.size(); ++r) {
                gdp_peer |= e.rank_memory(r).trail_bytes != 0;
            }
            require(gdp_peer, "no remote GDP verification state");
        }
        const auto before = Clock::now();
        fill(e, 0, a_len, 13);
        const auto one = e.rank_memory(peer).kv_backed_bytes;
        fill(e, 1, b_len, 29);
        const auto two = e.rank_memory(peer).kv_backed_bytes;
        require(e.position(0) == a_len && e.position(1) == b_len, "both full histories not live");
        if (e.memory().kv_grows) {
            require(two > one && one > initial, "remote KV did not grow per slot");
        }
        std::cout << "prefill seconds "
                  << std::chrono::duration<double>(Clock::now() - before).count()
                  << ", remote backed bytes " << initial << " -> " << one << " -> " << two << '\n';
        if (!long_run) {
            Image a(e, 0), b(e, 1);
            // Validate every token before splitting a prompt, even when CPU miss sharing
            // would turn a 100-token prompt into two calls.
            auto reject_prompt = [&](auto&& fn) {
                bool bad = false;
                try { fn(); } catch (const std::invalid_argument&) { bad = true; }
                require(bad && e.position(0) == a_len && e.position(1) == b_len,
                        "invalid prompt or draft partially advanced a slot");
            };
            std::vector<int> bad_tokens(100, 1);
            bad_tokens.back() = -1;
            reject_prompt([&] { e.forward(0, bad_tokens, 1); });
            // Exercise the long image-split preflight without running an invalid media item.
            // If validation ran after the first chunk, it would touch the synthetic item.
            if (e.prompt_step() > e.options().prefill_chunk &&
                e.options().max_context - a_len > e.options().prefill_chunk) {
                ninfer::models::qwen3_5::PreparedPromptData media;
                media.vision_items.resize(1);
                e.set_media(0, media);
                std::vector<int> malformed(e.options().prefill_chunk + 1, 1);
                malformed.back() = -1;
                reject_prompt([&] { e.forward(0, malformed, 1); });
                e.set_media(0, ninfer::models::qwen3_5::PreparedPromptData{});
            }
            const std::array<int, 1> valid{1}, invalid{-1};
            const std::array<Piece, 2> pieces{{{0, valid, false}, {1, invalid, true}}};
            reject_prompt([&] { e.forward_pieces(pieces); });
            if (e.draft_tokens()) {
                std::array<int, 2> drafts{};
                std::array<float, 2> confidence{};
                reject_prompt([&] { e.draft(slots, anchors, e.draft_tokens() + 1, drafts, confidence); });
                reject_prompt([&] { e.draft(std::array<unsigned, 2>{0, 0}, anchors, 1, drafts, confidence); });
                e.draft(slots, anchors, 1, drafts, confidence);
                require(std::ranges::all_of(drafts, [](int id) { return id >= 0; }) &&
                        std::ranges::all_of(confidence, [](float p) { return p >= 0 && p <= 1; }),
                        "actual MTP draft failed");
                a.restore(e, 0);
                b.restore(e, 1);
            }
            // Reject malformed images before granting or writing any cache pages. An untouched
            // neighbour must still produce the same logits after either rejection.
            auto reject = [&](Snapshot bad, std::size_t bytes) {
                std::byte* ptr = static_cast<std::byte*>(b.bytes.data());
                try {
                    e.load_image(1, bad, {&ptr, 1}, bytes);
                } catch (const std::invalid_argument&) {
                    return;
                }
                throw std::runtime_error("invalid context image was accepted");
            };
            auto bad = b.snapshot;
            bad.position = options.max_context + 1;
            reject(bad, b.bytes.size());
            reject(b.snapshot, b.bytes.size() - 1);
            require(e.position(1) == b_len, "invalid image changed the live slot");
            e.decode(slots, anchors);
            const auto reference = logits(e, 2);
            if (balanced) {
                old_a->restore(e, 0);
                old_b->restore(e, 1);
                e.decode(slots, anchors);
                require(logits(e, 2) == old_logits,
                        "a canonical image changed when GDP ownership changed");
                // Check local snapshots, branch restore and a banned-word hold across owners.
                a.restore(e, 0);
                b.restore(e, 1);
                Snapshot sa{}, sb{};
                e.snapshot(0, sa);
                e.snapshot(1, sb);
                e.decode(slots, anchors);
                (void)logits(e, 2);
                e.restore(0, sa);
                e.restore(1, sb);
                e.hold(0, e.position(0));
                e.decode(slots, anchors);
                require(logits(e, 2) == reference, "rank-local checkpoint changed logits");
                require(e.rewind(0, 1), "rank-local hold failed to rewind");
                b.restore(e, 1);
                e.forward_branches(0, std::array<int, 2>{9191, 9282},
                                   std::array<unsigned, 2>{1, 1});
                e.decode(slots, anchors);
                require(logits(e, 2) == reference,
                        "branch or hold failed to restore rank-local state");
            }
            a.restore(e, 0);
            b.restore(e, 1);
            e.decode(slots, anchors);
            require(logits(e, 2) == reference, "remote context image restore changed graph logits");
            // Restore the reference history before disturbing its neighbour. Never heal
            // slot 1 after resetting/refilling slot 0: doing so could hide cross-slot writes.
            b.restore(e, 1);
            fill(e, 0, a_len, 1987);
            require(e.position(1) == b_len, "neighbour refill changed slot 1 position");
            e.decode(slots, anchors);
            const auto changed = logits(e, 2);
            require(std::equal(reference.begin() + reference.size() / 2, reference.end(),
                               changed.begin() + changed.size() / 2),
                    "slot 1 read slot 0's KV");

            // A rejected draft writes remote KV past the accepted position; the next graph
            // must read only committed positions, and overwrite the rejected rows.
            a.restore(e, 0);
            b.restore(e, 1);
            if (e.verify_tokens()) {
                const std::array<int, 4> proposals{anchors[0], 9021, anchors[1], 9022};
                bool rejected = false;
                try {
                    e.verify(std::array<unsigned, 2>{0, 0}, proposals,
                             std::array<unsigned, 2>{2, 2});
                } catch (const std::invalid_argument&) { rejected = true; }
                require(rejected && e.position(0) == a_len && e.position(1) == b_len,
                        "duplicate verification slot modified its history");
                e.verify(slots, proposals, std::array<unsigned, 2>{2, 2});
                rejected = false;
                try {
                    e.commit(slots, std::array<unsigned, 2>{1, 3});
                } catch (const std::invalid_argument&) { rejected = true; }
                require(rejected && e.position(0) == a_len + 2 && e.position(1) == b_len + 2,
                        "invalid later commit modified the earlier sequence");
                e.commit(slots, std::array<unsigned, 2>{1, 1});
                e.decode(slots, std::array<int, 2>{1234, 5678});
                const auto verified = logits(e, 2);
                a.restore(e, 0);
                b.restore(e, 1);
                e.decode(slots, anchors);
                e.decode(slots, std::array<int, 2>{1234, 5678});
                require(logits(e, 2) == verified, "rejected draft changed subsequent logits");
            }
        } else {
            const auto start = Clock::now();
            for (unsigned i = 0; i < 16; ++i) {
                e.decode(slots, std::array<int, 2>{anchors[0] + int(i), anchors[1] + int(i)});
                (void)logits(e, 2);
            }
            require(e.position(0) == options.max_context && e.position(1) == options.max_context,
                    "two simultaneous full 524288-position contexts did not finish");
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            std::cout << "two-slot decode tokens/sec " << 32 / seconds << '\n';
            const auto full = e.rank_memory(peer).kv_backed_bytes;
            e.reset(0);
            const auto after = e.rank_memory(peer).kv_backed_bytes;
            require(e.position(1) == options.max_context, "reset changed the other slot");
            if (e.memory().kv_grows) {
                require(after < full && after > initial, "remote KV was not reclaimed per slot");
            }
        }
        e.check_experts();
        std::cout << "PASS Mistral 5 distributed slot lifetimes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
