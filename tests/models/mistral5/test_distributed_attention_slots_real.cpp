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
        options.tensor_attention = TensorAttention::Layers;
        options.tensor_split.assign(options.devices.size(), 1.0);
        options.expert_residency            = ExpertResidency::Host;
        options.hybrid_experts.host_bytes   = 32ULL << 30;
        options.hybrid_experts.locked_bytes = 8ULL << 30;
        options.embedding_residency         = EmbeddingResidency::Host;
        options.kv_cache                    = KvCacheStorage::Fp8E4M3Row256;
        options.max_concurrency             = 2;
        const bool long_run           = std::getenv("NINFER_MISTRAL5_LONG_CONTEXT") != nullptr;
        options.max_context           = long_run ? 524288 : 8192;
        options.prefill_chunk         = long_run ? 4096 : 512;
        options.cuda_graph_mode       = CudaGraphMode::On;
        options.context_cache.enabled = true;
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
        auto built = runtime::construct_mistral5(options, device);
        auto& e    = *built.instance->executor;
        require(!e.shared_bytes(), "slots do not have their own full context");
        require(e.options().max_context == options.max_context, "context reduced");
        // Pick a real remote KV owner; the test must not pass on the old placement.
        std::size_t peer = 0;
        for (std::size_t r = 1; r < device.size(); ++r) {
            if (e.rank_memory(r).kv_bytes) {
                peer = r;
                break;
            }
        }
        require(peer != 0, "no remote attention cache");
        const auto initial   = e.rank_memory(peer).kv_backed_bytes;
        const unsigned a_len = long_run ? options.max_context - 16 : 2600;
        const unsigned b_len = long_run ? options.max_context - 16 : 2900;
        const auto before    = Clock::now();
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
        const std::array<unsigned, 2> slots{0, 1};
        const std::array<int, 2> anchors{2345, 6789};
        if (!long_run) {
            Image a(e, 0), b(e, 1);
            e.decode(slots, anchors);
            const auto reference = logits(e, 2);
            a.restore(e, 0);
            b.restore(e, 1);
            e.decode(slots, anchors);
            require(logits(e, 2) == reference, "remote context image restore changed graph logits");
            fill(e, 0, a_len, 1987);
            b.restore(e, 1);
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
                e.verify(slots, proposals, std::array<unsigned, 2>{2, 2});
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
