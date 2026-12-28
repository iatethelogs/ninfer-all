# Compact Mistral 5 mixer placement

With `--tensor-attention layers` (recommended for the five-CMP90HX test setup) or
`--tensor-attention balanced`, each DSA or GDP mixer owned by a peer has an
independent ordered root-to-peer-to-root activation exchange. Placing two consecutive
mixers on the same peer does **not** eliminate those round trips: intervening residual
operations and expert/shared FFN paths still execute through the root. The default
planner in balanced mode balances mixer payload by bytes (roughly an equal share), not time.

## Layers (V5 default)

Layers never relocates GDP. In V4 it already targeted root byte relief, but its
peer selection maximized remaining room without considering link class, and
its fixed span-room estimate was independent of the requested chunk. V5 applies
compact DSA-only placement by default: it budgets full FP8 cache rows for every
configured slot and the root's selected chunk, two expert banks, workspace and
spare. The optional multi-chunk span continues to borrow from the expert cache.
A smaller chunk can need fewer remote DSA layers; a larger chunk can need more.
The planner chooses the minimum number of whole DSA layers for uniform payloads
(at least one, since this is explicitly distributed KV). It first tries fully
bidirectional P2P, then asymmetric direct links, then staged host fallback. Unequal
payloads are handled with a bounded startup packing search; if no compact plan is
found, the legacy planner receives the original unmodified memory budgets.
Per-rank workspace and expert-memory floors still apply. V4's layers placement
is selectable with `NINFER_MISTRAL5_MIXER_PLACEMENT=balanced` as an A/B control;
this name does not enable GDP distribution in layers mode.

Startup logs report accepted/fallback compact layers placement, the root's GDP
and DSA count, and each peer's DSA count. A successful estimate does not prove a
full-context request or a throughput gain; the real executor repeats exact memory
checks, including full-slot capacity and the configured prompt workspace. After
normal chunk retries, if actual compact-layers allocation still exhausts memory,
startup destroys that attempt and retries the legacy layers placement without
changing either context limit or precision. This is a startup fallback, not
migration of a live request. For comparison, keep the same exact prefill precision, concurrency, context, chunk,
and model residency. V4 measured 859.1 prefill and 67.8 decode tokens/s on
20,480 input tokens with layers/direct-gather; V5 needs the same hardware retest.

## Balanced (experimental)

Set `NINFER_MISTRAL5_MIXER_PLACEMENT=compact` alongside `--tensor-attention balanced`
to compare a lower-communication placement. The default is `balanced` (unset or
`NINFER_MISTRAL5_MIXER_PLACEMENT=balanced`).

Compact placement attempts to move only enough whole mixers to satisfy the estimated
root memory requirement. It moves at least one target DSA and one GDP mixer, then
places the largest feasible mixer payloads first: every remote mixer carries roughly
the same activation exchange, so larger payloads free more estimated memory per
round trip. Peers must retain the existing expert-memory floor and incremental
workspace charge. The root goal includes weights, state for **all** configured
context slots, workspace, a second expert transfer bank, a prompt span and spare.
The heuristic first attempts a plan using only verified direct links (both
directions preferred over asymmetric direct links), then allows host fallback.
A failed estimate discards the entire compact plan and uses the existing balanced
planner. Startup reports whether the compact estimate was accepted or fell back.

The placement policy itself does not change state representation, kernels, routing,
request scheduling, context capacity or peer-transfer protocol. Changing per-rank
memory budgets can change the automatically selected expert split. The existing
exact post-allocation, per-device checks remain in force. A successful estimate
does not guarantee startup at a particular prompt chunk on real hardware. If
actual startup rejects the estimate after its usual chunk retries, rerun with
the default balanced policy, not fewer context slots.

Compact placement may **increase** root contention and expert cache misses in exchange
for fewer serialized remote mixer transfers. It uses transport topology classes,
not measured PCIe peer bandwidth or FLOP/s; no speedup is implied. Compare with
the default and `--tensor-attention layers` and `heads` at a mutually supported
context, identical precision, prompt chunk size, residency, and prompt token count.

A memory-limited distributed span now estimates its root KV granule growth
and the available expert-cache loan before mapping all requested positions.
It chooses the largest complete chunk prefix that plausibly fits, then processes
the rest independently. Runtime allocations still decide success; the old
recursive halving is retained if estimates are wrong. This avoids backing future
positions prematurely and helps avoid failed allocations and unnecessary tiny
spans. The profile includes `reason=budget` on these split events.

The host-only placement test compares the number of remote mixers in a synthetic
five-device Nano-shaped memory budget, checks asymmetric P2P preference,
host fallback, exact per-rank payload and shared-workspace accounting, inability
to meet an estimated target, and 2,000 deterministic randomized layouts.
V5 also checks minimum DSA cardinality and transport class against an independent
exhaustive oracle on 200 nonuniform synthetic cases, including a fragmented
budget not solvable by the greedy placement alone. A real-artifact server test on
target GPUs is still needed before treating this heuristic as a performance improvement.
