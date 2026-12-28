// Public Engine regression and matched performance measurements. Opt in to the full 1 Mi-token
// workload separately; the short comparison fits a conventional multi-GPU Nano setup.
#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

using Clock   = std::chrono::steady_clock;
using Tokens  = std::vector<TokenId>;
using Replies = std::vector<Tokens>;

Tokens prompt(std::uint32_t count, std::uint32_t seed) {
    Tokens ids{1};
    while (ids.size() < count) {
        seed = seed * 1664525u + 1013904223u;
        ids.push_back(TokenId(1000 + (seed >> 8) % 60000));
    }
    return ids;
}

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

std::vector<int> devices(const char* list) {
    std::vector<int> out;
    std::stringstream in(list);
    for (std::string value; std::getline(in, value, ',');) { out.push_back(std::stoi(value)); }
    require(out.size() >= 2, "need two or more GPUs");
    return out;
}

EngineOptions options_for(const char* artifact, const std::vector<int>& gpus, TensorAttention mode,
                          bool graphs, std::uint32_t context,
                          TensorParallelTransport transport = TensorParallelTransport::Auto) {
    EngineOptions options;
    options.artifact_path         = artifact;
    options.devices               = gpus;
    options.tensor_parallel       = true;
    options.fast_prefill = std::getenv("NINFER_MISTRAL5_TEST_FAST_PREFILL") != nullptr;
    options.tensor_attention                     = mode;
    options.tensor_parallel_transport            = transport;
    options.max_context           = context;
    options.max_concurrency       = 2;
    options.prefill_chunk         = 512;
    if (const char* chunk = std::getenv("NINFER_MISTRAL5_TEST_CHUNK")) {
        options.prefill_chunk = std::uint32_t(std::stoul(chunk));
    }
    options.kv_cache              = KvCacheStorage::Fp8E4M3Row256;
    options.expert_residency      = ExpertResidency::Host;
    options.context_cache.enabled = false;
    options.context_cache.host_state_slots       = 0;
    options.context_cache.host_kv_capacity_bytes = 0;
    options.hybrid_experts.host_bytes            = 32ULL << 30;
    options.hybrid_experts.locked_bytes          = 8ULL << 30;
    options.cuda_graph_mode                      = graphs ? CudaGraphMode::On : CudaGraphMode::Off;
    options.speculative.automatic                = false;
    // Explicit, identical expert shares for the paired numerical/performance comparisons.
    options.tensor_split.assign(gpus.size(), 1.0);
    if (std::getenv("NINFER_MISTRAL5_TEST_MTP")) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 2;
    }
    return options;
}

// Protocol-neutral stable output commits include tokens whose UTF-8 bytes
// have not yet been published. Unlike SSE deltas these timings are independent
// of text filtering, network buffering and client scheduling.
struct TimingSink : OutputSink {
    std::vector<GenerationTimingObservation> observations;
    void start(GenerationStart) override {}
    void progress(PromptProgress) override {}
    void timing(GenerationTimingObservation t) override { observations.push_back(t); }
    void publish(OutputDelta) override {}

    nlohmann::json statistics(std::uint32_t output, bool mtp) const {
        require(observations.size() >= 2, "too few stable output commits");
        std::vector<double> gaps;
        bool per_token = observations.front().generated_tokens == 1;
        auto a = observations.front();
        for (std::size_t i = 1; i < observations.size(); ++i) {
            const auto& b = observations[i];
            require(b.generated_tokens >= a.generated_tokens &&
                        b.generation_elapsed_ns >= a.generation_elapsed_ns,
                    "live observations not monotonic");
            if (b.generated_tokens == a.generated_tokens) { continue; }
            per_token &= b.generated_tokens == a.generated_tokens + 1;
            gaps.push_back(double(b.generation_elapsed_ns - a.generation_elapsed_ns) / 1e6);
            a = b;
        }
        require(observations.back().generated_tokens == output && !gaps.empty(),
                "output commit coverage incomplete");
        require(mtp || per_token, "plain decode did not observe every token");
        std::ranges::sort(gaps);
        const auto p95 = std::size_t(std::ceil(.95 * gaps.size())) - 1;
        return {{"commit_gap_p95_ms", gaps[p95]}, {"commit_gap_max_ms", gaps.back()},
                {"commit_gap_samples", gaps.size()}, {"every_token_observed", per_token},
                {"first_token_ms", double(observations.front().prompt_elapsed_ns) / 1e6}};
    }
};

Replies group(Engine& engine, const std::string& scenario, const Tokens& a, const Tokens& b,
              std::uint32_t output) {
    RequestOptions req;
    req.execution.requested_output_tokens = output;
    req.execution.sampling.temperature    = 0.0F;
    req.execution.allow_prefix_reuse      = false;
    req.stop.include_model_defaults       = false;
    req.output.raw                        = true;
    const bool latency = std::getenv("NINFER_MISTRAL5_TEST_LATENCY") != nullptr;
    std::vector<GenerationSubmission> jobs;
    for (const Tokens* tokens : {&a, &b}) {
        jobs.push_back({.prompt = engine.prepare_tokens(*tokens, false), .options = req,
                        .consumer_mode = latency ? OutputConsumerMode::Streaming
                                                 : OutputConsumerMode::Aggregate,
                        .observation = {.phase_timings = latency, .live_timings = latency}});
    }
    const auto before = Clock::now();
    auto handles      = engine.submit_group(std::move(jobs));
    Replies replies;
    for (auto& h : handles) {
        TimingSink sink;
        auto result = h.wait(latency ? &sink : nullptr);
        require(result.generated_token_ids.size() == output &&
                    result.finish_reason == FinishReason::OutputLimit,
                "output did not reach requested length");
        const auto expected = replies.empty() ? a.size() : b.size();
        require(result.prompt.prompt_tokens == expected, "input was truncated");
        if (std::getenv("NINFER_MISTRAL5_TEST_MTP")) {
            require(result.speculative.rounds > 0, "MTP qualification did not execute a round");
        }
        const auto& t = result.timings;
        auto report = nlohmann::json{{"scenario", scenario},
                                    {"slot", replies.size()},
                                    {"prefill_seconds", t.prefill_seconds},
                                    {"first_token_seconds", t.first_token_seconds},
                                    {"decode_seconds", t.decode_seconds},
                                    {"total_seconds", t.total_seconds},
                                    {"generated", output},
                                    {"mtp_rounds", result.speculative.rounds}};
        if (latency) {
            report.update(sink.statistics(output, result.speculative.rounds > 0));
        }
        std::cout << report.dump() << '\n';
        replies.push_back(std::move(result.generated_token_ids));
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - before).count();
    std::cout << nlohmann::json{{"scenario", scenario},
                                {"prompt_tokens", a.size() + b.size()},
                                {"total_generated", 2 * output},
                                {"wall_seconds", elapsed},
                                {"aggregate_generated_per_second_with_prefill",
                                 2 * output / elapsed}}
                     .dump()
              << '\n';
    return replies;
}

void confirm_capacity(Engine& engine, std::uint32_t context, bool distributed) {
    const auto memory = engine.memory_summary();
    require(memory.kv_cache == KvCacheStorage::Fp8E4M3Row256, "KV format changed");
    require(memory.max_context == context, "per-slot context was reduced");
    require(memory.kv_capacity == 2 * context, "two full contexts do not fit");
    if (distributed) {
        require(memory.devices.size() >= 2, "no peer devices");
        require(std::any_of(memory.devices.begin() + 1, memory.devices.end(),
                            [](const auto& d) { return d.sequence.capacity_bytes != 0; }),
                "test did not exercise a remote KV allocation");
    }
    for (const auto& d : memory.devices) {
        std::cout << nlohmann::json{{"device", d.device},
                                    {"state_capacity", d.sequence.capacity_bytes},
                                    {"state_backed", d.sequence.used_bytes},
                                    {"weights", d.weights.capacity_bytes},
                                    {"expert_cache", d.expert_cache_bytes}}
                         .dump()
                  << '\n';
    }
}

Replies compare_run(const char* artifact, const std::vector<int>& gpus, TensorAttention mode,
                    bool graphs, const Tokens& a, const Tokens& b,
                    TensorParallelTransport transport = TensorParallelTransport::Auto) {
    Engine engine(options_for(artifact, gpus, mode, graphs, 8192, transport));
    confirm_capacity(engine, 8192, mode != TensorAttention::Heads);
    const auto name      = std::string(mode == TensorAttention::BalancedLayers ? "balanced"
                                       : mode == TensorAttention::Layers       ? "layers"
                                                                               : "heads") +
                           (graphs ? "-graph" : "-eager") +
                           (transport == TensorParallelTransport::Host ? "-host"
                            : transport == TensorParallelTransport::PeerRead ? "-peer-read"
                            : transport == TensorParallelTransport::PeerWrite ? "-peer-write"
                            : "-auto");
    const auto reference = group(engine, name, a, b, 32);
    // Different history on slot 1, identical length, same batch shape for slot 0. Both
    // histories exceed DSA's 2048-position selection threshold.
    const auto other =
        group(engine, name + "-isolation", a, prompt(std::uint32_t(b.size()), 987), 32);
    require(reference[0] == other[0], "slot 0 changed when only slot 1's history changed");
    require(group(engine, name + "-repeat", a, b, 32) == reference,
            "slot reset or graph reuse changed greedy output");
    require(!engine.has_failed(), "engine failed");
    return reference;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    const char* list     = std::getenv("NINFER_MISTRAL5_DEVICES");
    if (!artifact || !list) {
        std::cout << "SKIP: set NINFER_MISTRAL5_ARTIFACT and NINFER_MISTRAL5_DEVICES\n";
        return 77;
    }
    try {
        const auto gpus = devices(list);
        const bool balanced = std::getenv("NINFER_MISTRAL5_TEST_BALANCED");
        if (std::getenv("NINFER_MISTRAL5_TEST_LATENCY")) {
            const char* mode_env = std::getenv("NINFER_MISTRAL5_TEST_LATENCY_MODE");
            const std::string mode = mode_env ? mode_env : "layers";
            require(mode == "heads" || mode == "layers" || mode == "balanced",
                    "unknown latency test mode");
            const auto attention = mode == "heads" ? TensorAttention::Heads
                : mode == "layers" ? TensorAttention::Layers : TensorAttention::BalancedLayers;
            std::uint32_t context = mode == "heads" ? 262144 : 524288, output = 512;
            if (const char* n = std::getenv("NINFER_MISTRAL5_TEST_LATENCY_CONTEXT")) {
                context = std::uint32_t(std::stoul(n));
            }
            if (const char* n = std::getenv("NINFER_MISTRAL5_TEST_LATENCY_OUTPUT")) {
                output = std::uint32_t(std::stoul(n));
            }
            auto options = options_for(artifact, gpus, attention, true, context);
            if (!std::getenv("NINFER_MISTRAL5_TEST_CHUNK")) { options.prefill_chunk = 8192; }
            if (const char* budget = std::getenv("NINFER_MISTRAL5_TEST_STALL_BUDGET_MS")) {
                const std::string value(budget);
                options.prefill_stall_budget_ms = value == "round" ? 0 : std::uint32_t(std::stoul(value));
                options.prefill_stall_round_budget = value == "round";
            }
            std::vector<std::uint32_t> lengths{20480, 65536, 204800};
            if (const char* sizes = std::getenv("NINFER_MISTRAL5_TEST_LATENCY_SIZES")) {
                lengths.clear();
                std::stringstream in(sizes);
                for (std::string value; std::getline(in, value, ',');) {
                    lengths.push_back(std::uint32_t(std::stoul(value)));
                }
            }
            require(output >= 2 && output < context && !lengths.empty(), "invalid latency geometry");
            Engine engine(options);
            confirm_capacity(engine, context, attention != TensorAttention::Heads);
            for (const auto size : lengths) {
                require(size > 0 && size <= context - output, "latency prompt outside context");
                group(engine, "latency-" + mode + "-" + std::to_string(size),
                      prompt(size, 17), prompt(size, 91), output);
            }
            require(!engine.has_failed(), "latency engine failed");
        } else if (std::getenv("NINFER_MISTRAL5_LONG_CONTEXT")) {
            constexpr std::uint32_t context = 524288, output = 32;
            Engine engine(
                options_for(artifact, gpus,
                            balanced ? TensorAttention::BalancedLayers : TensorAttention::Layers,
                            true, context));
            confirm_capacity(engine, context, true);
            // Both slots must reach the requested capacity, including actual decode, not
            // merely expose the advertised context in /v1/models.
            group(engine, "two-full-contexts", prompt(context - output, 112),
                  prompt(context - output, 321), output);
            require(!engine.has_failed(), "long-context execution failed");
        } else {
            const auto a = prompt(2600, 7), b = prompt(2900, 11);
            const auto reference = compare_run(artifact, gpus, TensorAttention::Heads, true, a, b);
            require(compare_run(artifact, gpus, TensorAttention::Layers, true, a, b) == reference,
                    "distributed graph output differs from baseline");
            if (balanced) {
                require(compare_run(artifact, gpus, TensorAttention::BalancedLayers, true, a, b) ==
                            reference,
                        "balanced graph output differs from the original and layers baselines");
                require(compare_run(artifact, gpus, TensorAttention::BalancedLayers, false, a, b) ==
                            reference,
                        "balanced eager output differs from the baseline");
            } else {
                require(compare_run(artifact, gpus, TensorAttention::Layers, false, a, b) ==
                            reference,
                        "distributed eager output differs from baseline");
            }
            const auto mode = balanced ? TensorAttention::BalancedLayers : TensorAttention::Layers;
            if (std::getenv("NINFER_MISTRAL5_TEST_EXPERT_P2P")) {
                require(compare_run(artifact, gpus, mode, true, a, b,
                                    TensorParallelTransport::Host) == reference,
                        "forced host and automatic P2P graph outputs differ");
            }
            if (std::getenv("NINFER_MISTRAL5_TEST_FORCE_PEER")) {
                for (auto transport : {TensorParallelTransport::PeerRead,
                                       TensorParallelTransport::PeerWrite}) {
                    require(compare_run(artifact, gpus, mode, true, a, b, transport) == reference,
                            "forced P2P graph output differs from baseline");
                }
            }
        }
        std::cout << "PASS Mistral 5 distributed attention\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
