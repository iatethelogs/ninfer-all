#pragma once

#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/context_cost.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ninfer::runtime {

// How long a prefill step may hold the GPU while another lane generates
// (EngineOptions::prefill_stall_budget_ms, prefill_stall_round_budget).
//
// The Engine runs a whole prefill step between two decode rounds, so a stream decoding next to a
// long prompt waits one step for each token: about a second per 2048-token chunk of a 27B on an
// RTX 3090. With a budget the step is cut to the largest multiple of 128 tokens, at least 512, that
// the prefill cost model predicts to fit it. The model's static costs are scaled by the ratio of
// observed to predicted step times, so the cap follows the card and model it runs on; a deeper
// prefix, with more attention per token, is cut harder. The round budget is the decode rounds'
// measured time instead, and its steps go down to 256 tokens. Each cut step adds a decode round
// that reads the weights for the few requests then generating: with steps down to 128 tokens,
// Ternary Bonsai 2 at 64 requests and Qwen3.8-27B at 32 delivered 10.7% and 12.5% fewer tokens
// than with 256 on an RTX 3090 while new prompts arrived, and 384 gained under 3% more for a longer
// pause. Nothing here touches the GPU.
inline constexpr std::uint32_t kPacedPrefillAlignment     = 128;
inline constexpr std::uint32_t kMinimumPacedPrefillTokens = 512;
inline constexpr std::uint32_t kMinimumRoundPacedPrefillTokens = 256;
inline constexpr std::uint32_t kMaximumPrefillStallBudgetMs = 60'000;

// Predicted time of one prefill step of `tokens` after `prefix` tokens.
[[nodiscard]] inline std::uint64_t predicted_prefill_step_ns(const ContextMachineCostModel& costs,
                                                             std::uint64_t prefix,
                                                             std::uint64_t tokens) noexcept {
    if (tokens == 0) { return 0; }
    const auto chunk = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(tokens, std::numeric_limits<std::uint32_t>::max()));
    return costs.prefill_ns(make_prefill_work(prefix, tokens, 0, 0, chunk));
}

// The service quanta one prefill step charges against its request's projection, which counts one
// per planned step of `chunk` tokens in each segment of the prompt (a capture frontier ends one).
// `chunk` must be the step the Program runs. A step cut under the budget adds its `tokens` to
// `carried` and charges one for each whole `chunk` they then hold. A planned step (a whole chunk,
// or one that ends at a capture frontier or the prompt) charges one and drops the carry: a short
// planned step already charges a whole chunk for its segment's tail. So a prompt's steps never
// charge more than its planned steps, however cut and planned steps alternate as other lanes start
// and stop generating; the step that ends a prompt is never cut.
[[nodiscard]] inline std::uint64_t prefill_step_quanta(bool cut, std::uint32_t tokens,
                                                       std::uint32_t chunk,
                                                       std::uint32_t& carried) noexcept {
    if (!cut || chunk == 0) {
        carried = 0;
        return 1;
    }
    const std::uint64_t held = std::uint64_t{carried} + tokens;
    carried                  = static_cast<std::uint32_t>(held % chunk);
    return held / chunk;
}

// The service quanta of a step that ran chunk after chunk (PrefillProgress::chunks above one): one
// for each whole `chunk` its tokens and the carry hold, and one for the rest where the step ends
// its segment of the prompt, as the projection counts it.
[[nodiscard]] inline std::uint64_t prefill_run_quanta(bool ends_segment, std::uint32_t tokens,
                                                      std::uint32_t chunk,
                                                      std::uint32_t& carried) noexcept {
    if (chunk == 0) { return 1; }
    const std::uint64_t held = std::uint64_t{carried} + tokens;
    carried                  = ends_segment ? 0 : static_cast<std::uint32_t>(held % chunk);
    return held / chunk + (ends_segment && held % chunk != 0 ? 1U : 0U);
}

class PrefillPacing {
public:
    PrefillPacing() = default;
    PrefillPacing(std::uint32_t stall_budget_ms, bool round_budget,
                  ContextMachineCostModel costs) noexcept
        : budget_ns_(static_cast<double>(stall_budget_ms) * 1e6),
          round_budget_(stall_budget_ms == 0 && round_budget), costs_(costs) {}

    // SequenceCore's layer-major, host-expert spans have no calibrated context cost.
    // Reuse the same step_cap/step_done/round_done contract, learning cost from
    // synchronized mixed operations rather than extrapolating the Qwen cost model.
    static constexpr std::uint32_t kObservedDefaultBudgetMs = 250;

    [[nodiscard]] static PrefillPacing observed_spans(std::uint32_t stall_budget_ms,
                                                       bool round_budget) noexcept {
        PrefillPacing pacing(stall_budget_ms, round_budget, {});
        pacing.observed_spans_ = true;
        return pacing;
    }

    [[nodiscard]] bool enabled() const noexcept { return budget() > 0.0; }
    [[nodiscard]] bool round_budget() const noexcept { return round_budget_; }
    [[nodiscard]] double target_ns() const noexcept { return budget(); }

    // The tokens the next step may take, or 0 for the planned step. `planned` is the step the plan
    // would run (already clipped to the rest of the prompt) after `prefix` tokens.
    [[nodiscard]] std::uint32_t step_cap(std::uint64_t prefix, std::uint32_t planned) const noexcept {
        if (observed_spans_) { return observed_step_cap(prefix, planned); }
        const std::uint32_t minimum =
            round_budget_ ? kMinimumRoundPacedPrefillTokens : kMinimumPacedPrefillTokens;
        if (!enabled() || planned <= minimum) { return 0; }
        const double budget = this->budget();
        const auto fits     = [&](std::uint64_t tokens) {
            return static_cast<double>(predicted_prefill_step_ns(costs_, prefix, tokens)) *
                       correction_ <=
                   budget;
        };
        if (fits(planned)) { return 0; }
        // The prediction grows with the step: the largest affordable multiple of the alignment,
        // by bisection over multiples, and never below the minimum step.
        std::uint32_t low  = minimum / kPacedPrefillAlignment;
        std::uint32_t high = (planned - 1U) / kPacedPrefillAlignment;
        if (high < low) { return 0; }
        while (low < high) {
            const std::uint32_t middle = low + (high - low + 1U) / 2U;
            if (fits(std::uint64_t{middle} * kPacedPrefillAlignment)) {
                low = middle;
            } else {
                high = middle - 1U;
            }
        }
        return low * kPacedPrefillAlignment;
    }

    // Folds in one finished step of `tokens` after `prefix` that took `elapsed_ns`.
    // In calibrated mode every step counts, a lone prompt's too, so the correction
    // is warm when a neighbour starts generating. Observed mode is fed only
    // synchronized mixed operations, whose host-miss costs differ from solo spans.
    void step_done(std::uint64_t prefix, std::uint64_t tokens, std::uint64_t elapsed_ns) noexcept {
        if (observed_spans_) {
            observed_step_done(prefix, tokens, elapsed_ns);
            return;
        }
        const std::uint64_t predicted = predicted_prefill_step_ns(costs_, prefix, tokens);
        if (!enabled() || predicted == 0 || elapsed_ns == 0 ||
            predicted == std::numeric_limits<std::uint64_t>::max()) {
            return;
        }
        // A geometric moving average: one odd step (a page-in, a media item's encode) moves the
        // ratio a quarter of the way in log space.
        const double ratio =
            std::clamp(static_cast<double>(elapsed_ns) / static_cast<double>(predicted), 1.0 / 64,
                       64.0);
        correction_ = std::exp(0.75 * std::log(correction_) + 0.25 * std::log(ratio));
    }

    // Folds in one decode round that took `elapsed_ns`, which the round budget follows as a
    // geometric moving average like the correction's. The optional mixed flag
    // accumulates actual decode service only in observed-span scheduling.
    void round_done(std::uint64_t elapsed_ns, bool mixed = false) noexcept {
        if (observed_spans_ && mixed && elapsed_ns != 0) {
            decode_credit_ns_ += static_cast<double>(elapsed_ns);
        }
        if (!round_budget_ || elapsed_ns == 0) { return; }
        const double elapsed = static_cast<double>(elapsed_ns);
        round_ns_ = round_ns_ == 0.0 ? elapsed
                                     : std::exp(0.75 * std::log(round_ns_) + 0.25 * std::log(elapsed));
    }

    [[nodiscard]] double correction() const noexcept { return correction_; }

    // Observed-span scheduling: approximately equal wall time for mixed
    // prompt/decode work, bounded even when a prior prompt overshot its budget.
    // The caller honors an explicit decode-rounds-per-prefill override.
    [[nodiscard]] bool prefill_due(std::uint32_t decode_rounds) const noexcept {
        const double limit = std::max(2 * budget(), double(kObservedDefaultBudgetMs) * 1e6);
        const double goal = last_prefill_ns_ > 0 ? last_prefill_ns_ : budget();
        return decode_rounds >= 1 && decode_credit_ns_ >= std::min(goal, limit);
    }

    void reset_credit() noexcept { decode_credit_ns_ = 0; }

private:
    static constexpr std::uint32_t kObservedMinimumTokens = 16;
    static constexpr std::uint32_t kObservedInitialTokens = 128;

    struct ObservedCost {
        // Rate at the last measured prefix; each width band has independent
        // host-miss/launch overhead and arithmetic routes. The model/device/
        // attention mode has its own PrefillPacing instance, never pooled.
        double ns_per_token = 0;
        std::uint64_t prefix = 0;
        std::uint64_t serial = 0;
    };

    // Narrow staged misses, shared misses, wide copied result and wide direct
    // result (if eligible) have different costs. This is a conservative
    // grouping of widths, not a requirement that every model uses these paths.
    [[nodiscard]] static std::size_t width_band(std::uint64_t tokens) noexcept {
        return tokens <= 64 ? 0 : tokens <= 128 ? 1 : tokens < 256 ? 2 : 3;
    }

    [[nodiscard]] static double depth_factor(std::uint64_t prefix, std::uint64_t measured) noexcept {
        // Deeper attention can cost more; use a bounded conservative factor
        // until observations at that prefix correct it.
        return std::clamp((double(prefix) + 8192) / (double(measured) + 8192), 1.0, 4.0);
    }

    [[nodiscard]] static std::size_t depth_band(std::uint64_t prefix) noexcept {
        return prefix < 8192 ? 0 : prefix < 65536 ? 1 : prefix < 262144 ? 2 : 3;
    }

    [[nodiscard]] bool fresh(const ObservedCost& cost) const noexcept {
        // A transient slow width band must not permanently trap the controller
        // below it. Reconsider only after 64 other mixed samples, with the
        // same bounded growth; a new overshoot immediately renews the limit.
        return cost.ns_per_token > 0 && observed_serial_ - cost.serial <= 64;
    }

    [[nodiscard]] double observed_rate(std::uint64_t prefix, std::size_t band) const noexcept {
        const auto& costs = observed_costs_[band];
        const auto depth = depth_band(prefix);
        // Prefer a history in this depth band, else extrapolate from the
        // nearest shallower sample or (conservatively) a deeper one. This
        // retains separate estimates for new short chats and long cache hits.
        for (std::size_t d = depth + 1; d != 0; --d) {
            const auto& cost = costs[d - 1];
            if (fresh(cost)) {
                return cost.ns_per_token * depth_factor(prefix, cost.prefix);
            }
        }
        for (std::size_t d = depth + 1; d < costs.size(); ++d) {
            const auto& cost = costs[d];
            if (fresh(cost)) { return cost.ns_per_token; }
        }
        return 0;
    }

    [[nodiscard]] std::uint32_t observed_step_cap(std::uint64_t prefix,
                                                  std::uint32_t planned) const noexcept {
        if (!enabled() || planned <= kObservedMinimumTokens) { return 0; }
        if (last_width_ == 0) {
            const double depth = depth_factor(prefix, 0);
            const auto initial = static_cast<std::uint32_t>(std::clamp(
                double(kObservedInitialTokens) * budget() /
                    (kObservedDefaultBudgetMs * 1e6 * depth),
                double(kObservedMinimumTokens), double(kObservedInitialTokens)));
            const auto cap = initial / kObservedMinimumTokens * kObservedMinimumTokens;
            return cap < planned ? cap : 0;
        }
        const auto affordable = [&](double ns_per_token) {
            return std::clamp(0.85 * budget() / ns_per_token,
                              double(kObservedMinimumTokens), double(planned));
        };
        // At most twice the last measured width. A slow sample shrinks the
        // immediately following step, even if the historical EMA was faster.
        const auto aligned = [&](double width) {
            if (width >= planned) { return planned; }
            const std::uint32_t alignment =
                width >= kObservedInitialTokens ? 64 : kObservedMinimumTokens;
            return std::max(kObservedMinimumTokens,
                            static_cast<std::uint32_t>(width) / alignment * alignment);
        };
        const double rate = observed_rate(prefix, width_band(last_width_));
        std::uint32_t width = aligned(std::min(affordable(rate), double(last_width_) * 2));
        // A known slower width band also constrains extrapolation. Use the
        // rounded, executable width to select its band, not the raw estimate.
        // Iterate monotonically; unknown bands are explored only through
        // bounded growth from the latest observation.
        for (std::size_t i = 0; i < observed_costs_.size(); ++i) {
            const double candidate_rate = observed_rate(prefix, width_band(width));
            if (candidate_rate == 0) { break; }
            const auto next = aligned(std::min(double(width), affordable(candidate_rate)));
            if (next >= width) { break; }
            width = next;
        }
        return width < planned ? width : 0;
    }

    void observed_step_done(std::uint64_t prefix, std::uint64_t tokens,
                            std::uint64_t elapsed_ns) noexcept {
        if (!enabled() || tokens == 0 || elapsed_ns == 0) { return; }
        auto& estimate = observed_costs_[width_band(tokens)][depth_band(prefix)];
        const double previous = fresh(estimate)
                                    ? estimate.ns_per_token * depth_factor(prefix, estimate.prefix)
                                    : 0;
        const double measured = static_cast<double>(elapsed_ns) / static_cast<double>(tokens);
        // Immediate downside (a larger cost), slow recovery. Unlike a solo-span
        // calibration, every sample describes the real mixed forward and fence.
        const double rate = previous == 0 || measured >= previous
                                ? measured : 0.75 * previous + 0.25 * measured;
        estimate = {rate, prefix, ++observed_serial_};
        last_width_ = tokens;
        last_prefill_ns_ = static_cast<double>(elapsed_ns);
    }

    [[nodiscard]] double budget() const noexcept {
        // Observed mode can probe before the first decode round is timed.
        return round_budget_ ? (observed_spans_ && round_ns_ == 0 ? 50e6 : round_ns_)
                             : budget_ns_;
    }

    double budget_ns_    = 0.0;
    bool round_budget_   = false;
    double round_ns_     = 0.0;
    ContextMachineCostModel costs_;
    double correction_ = 1.0;
    bool observed_spans_ = false;
    std::array<std::array<ObservedCost, 4>, 4> observed_costs_{};
    std::uint64_t last_width_ = 0;
    std::uint64_t observed_serial_ = 0;
    double decode_credit_ns_ = 0;
    double last_prefill_ns_ = 0;
};

// How many pieces of a wide prompt chunk the next step takes while no other request generates. A
// Program whose layers take a chunk in pieces (Program::prefill_batch_capacity below its chunk)
// computes the same bits however many pieces a step holds: a wide step brings the experts of host
// memory or files in once for all of them, a short one returns sooner to the boundary where a
// cancellation or a new request is seen. A step's time is that of the experts, F, and of its n
// pieces, n P; the last two steps of different widths give both. The next step holds as many pieces
// as fit kStepTimeNs, or, where the experts alone take most of that, as many as at most double the
// time of the experts: fewer would bring them in again for little. A short tail behind the last
// whole piece (Program::prefill_short_tail) runs in a step of its own: it routes to few experts,
// which such a step takes as a decode call does, while in a wide step they interrupt the layers'
// deliveries.
class PromptStepPacing {
public:
    static constexpr double kStepTimeNs = 6e9;

    PromptStepPacing() = default;

    PromptStepPacing(std::uint32_t piece, std::uint32_t chunk, std::uint32_t short_tail) noexcept
        : piece_(piece != 0 && piece < chunk ? piece : 0), short_tail_(short_tail) {}

    // The tokens the next step may take, or 0 for the planned step.
    [[nodiscard]] std::uint32_t step_cap(std::uint32_t planned) const noexcept {
        if (piece_ == 0 || planned <= piece_) { return 0; }
        if (planned > pieces_ * piece_) { return pieces_ * piece_; }
        const std::uint32_t tail = planned % piece_;
        return tail != 0 && tail < short_tail_ ? planned - tail : 0;
    }

    // `cap` tokens at most, cut to whole pieces where it holds one: the pieces of the steps behind
    // it then end where they would have.
    [[nodiscard]] std::uint32_t whole_pieces(std::uint32_t cap) const noexcept {
        return piece_ != 0 && cap > piece_ ? cap - cap % piece_ : cap;
    }

    // Folds in one finished step of `tokens`; one that is not whole pieces says little of them.
    void step_done(std::uint64_t tokens, std::uint64_t elapsed_ns) noexcept {
        if (piece_ == 0 || tokens == 0 || tokens % piece_ != 0 || elapsed_ns == 0) { return; }
        const Step step{static_cast<double>(tokens / piece_), static_cast<double>(elapsed_ns)};
        if (step.pieces != last_.pieces) { before_ = last_; }
        last_ = step;
        // F is not negative, so a piece takes the step's share of it at most.
        double piece_ns = step.ns / step.pieces;
        if (before_.pieces != 0.0) {
            piece_ns = std::clamp((step.ns - before_.ns) / (step.pieces - before_.pieces),
                                  piece_ns / 1024.0, piece_ns);
        }
        const double experts_ns = step.ns - step.pieces * piece_ns;
        const double room_ns    = std::max(kStepTimeNs - experts_ns, experts_ns);
        pieces_ = static_cast<std::uint32_t>(std::clamp(room_ns / piece_ns, 1.0, 1024.0));
    }

private:
    struct Step {
        double pieces = 0.0;
        double ns     = 0.0;
    };

    std::uint32_t piece_      = 0;
    std::uint32_t pieces_     = 2;
    std::uint32_t short_tail_ = 0;
    Step last_;   // the latest step
    Step before_; // the latest of another width
};

} // namespace ninfer::runtime
