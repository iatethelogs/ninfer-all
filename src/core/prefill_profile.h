#pragma once

#include "core/device.h"
#include "core/device_wait.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace ninfer::prefill_profile {

// Diagnostic timings only. Sessions are armed on an engine's eager prefill thread. StageLink
// and ExpertParallelExchange also use these hooks but do nothing outside that session (including
// graph capture/replay). Event pairs are measured on their owning GPU/stream, never across GPUs.
// A single root-stream wait at the end of a profiled span suffices because every measured remote
// operation rejoins this stream. No GPU-wide synchronizations and no waits per stage.
inline bool enabled() noexcept {
    static const bool enabled = [] {
        const auto* env = std::getenv("NINFER_MISTRAL5_PROFILE");
        return env && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}

class Session;
inline thread_local Session* active = nullptr;
inline thread_local const char* section = "other";

class Section {
public:
    explicit Section(const char* label) noexcept : previous_(active ? section : nullptr) {
        if (previous_) { section = label; }
    }
    Section(const Section&) = delete;
    Section& operator=(const Section&) = delete;
    ~Section() { if (previous_) { section = previous_; } }
private:
    const char* previous_;
};

struct Sample {
    const char* stage;
    const char* section;
    int device, source, destination;
    std::size_t bytes;
    cudaEvent_t begin = nullptr, end = nullptr;
    bool complete = false;
};

// Use numerical indices, not Sample pointers, since nested scopes can grow the vector. All events
// are created only in the opt-in diagnostic route and are destroyed even on exceptions.
class Session {
public:
    explicit Session(std::size_t tokens, int chunk)
        : previous_(std::exchange(active, this)), tokens_(tokens), chunk_(chunk),
          start_(std::chrono::steady_clock::now()) {}
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() noexcept {
        active = previous_;
        for (const auto& s : samples_) {
            try {
                DeviceBinding bind(s.device);
                if (s.begin) { (void)cudaEventDestroy(s.begin); }
                if (s.end) { (void)cudaEventDestroy(s.end); }
            } catch (...) {}
        }
    }

    static constexpr std::size_t invalid = static_cast<std::size_t>(-1);
    // Bound instrumentation memory even for unusually long spans or many expert ranks.
    static constexpr std::size_t limit = 32768;
    std::size_t begin(const char* stage, cudaStream_t stream, std::size_t bytes,
                      int source, int destination) {
        if (samples_.size() == limit) { ++dropped_; return invalid; }
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) { ++dropped_; return invalid; }
        samples_.push_back({stage, section, device, source, destination, bytes});
        auto& sample = samples_.back();
        if (cudaEventCreate(&sample.begin) != cudaSuccess ||
            cudaEventCreate(&sample.end) != cudaSuccess ||
            cudaEventRecord(sample.begin, stream) != cudaSuccess) {
            ++dropped_;
            return invalid;
        }
        return samples_.size() - 1;
    }
    void end(std::size_t index, cudaStream_t stream) noexcept {
        if (index == invalid) { return; }
        auto& sample = samples_[index];
        try {
            DeviceBinding bind(sample.device);
            sample.complete = cudaEventRecord(sample.end, stream) == cudaSuccess;
        } catch (...) {}
        if (!sample.complete) { ++dropped_; }
    }
    using Key = std::tuple<int, std::string_view, std::string_view, int, int>;
    struct Total { std::size_t calls = 0, bytes = 0; double ms = 0; };
    struct Summary {
        std::map<Key, Total> totals;
        std::size_t dropped = 0;
    };
    Summary report(cudaStream_t root, std::size_t slot, std::size_t start_position) {
        // No per-event blocking calls: joined stream completion covers all measured work.
        const auto begin_wait = std::chrono::steady_clock::now();
        CUDA_CHECK(ninfer::wait_for_stream(root));
        const auto done = std::chrono::steady_clock::now();
        Summary summary;
        for (const auto& sample : samples_) {
            if (!sample.complete) { continue; }
            DeviceBinding bind(sample.device);
            float ms = 0;
            if (cudaEventElapsedTime(&ms, sample.begin, sample.end) != cudaSuccess) {
                ++dropped_;
                continue;
            }
            auto& t = summary.totals[{sample.device, sample.section, sample.stage, sample.source, sample.destination}];
            ++t.calls;
            t.bytes += sample.bytes;
            t.ms += ms;
        }
        const double wall = std::chrono::duration<double, std::milli>(done - start_).count();
        const double wait = std::chrono::duration<double, std::milli>(done - begin_wait).count();
        std::fprintf(stderr, "mistral5-profile span slot=%zu position=%zu tokens=%zu chunk=%d "
                             "wall_ms=%.3f join_wait_ms=%.3f dropped=%zu\n",
                     slot, start_position, tokens_, chunk_, wall, wait, dropped_);
        for (const auto& [key, t] : summary.totals) {
            const auto& [device, group, stage, source, destination] = key;
            std::fprintf(stderr, "mistral5-profile device=%d group=%.*s stage=%.*s source=%d destination=%d "
                                 "calls=%zu bytes=%zu stream_ms=%.3f\n", device, int(group.size()), group.data(), int(stage.size()),
                         stage.data(), source, destination, t.calls, t.bytes, t.ms);
        }
        summary.dropped = dropped_;
        return summary;
    }

private:
    Session* previous_;
    std::size_t tokens_;
    int chunk_;
    std::chrono::steady_clock::time_point start_;
    std::vector<Sample> samples_;
    std::size_t dropped_ = 0;
};

class Scope {
public:
    // source/destination: CUDA device ordinals; -1 is host, -2 is not a transfer endpoint.
    Scope(const char* stage, cudaStream_t stream, std::size_t bytes = 0,
          int source = -2, int destination = -2)
        : session_(active), stream_(stream),
          index_(session_ ? session_->begin(stage, stream, bytes, source, destination)
                          : Session::invalid) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() noexcept { if (session_) { session_->end(index_, stream_); } }
private:
    Session* session_;
    cudaStream_t stream_;
    std::size_t index_;
};

} // namespace ninfer::prefill_profile
