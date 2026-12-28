# Experimental compact Mistral 5 mixer placement

In `--tensor-attention balanced`, each DSA or GDP mixer owned by a peer has an
independent ordered root-to-peer-to-root activation exchange. Placing two consecutive
mixers on the same peer does **not** eliminate those round trips: intervening residual
operations and expert/shared FFN paths still execute through the root. The default
planner balances mixer payload by bytes (roughly an equal share), not time.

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

No state representation, kernels, routing, expert placement, request scheduling,
context capacity or peer-transfer protocol changes in this policy. The existing
exact post-allocation, per-device checks remain in force. A successful estimate
does not guarantee startup at a particular prompt chunk on real hardware. If
actual startup rejects the estimate after its usual chunk retries, rerun with
the default balanced policy, not fewer context slots.

Compact placement may **increase** root contention and expert cache misses in exchange
for fewer serialized remote mixer transfers. It uses transport topology classes,
not measured PCIe peer bandwidth or FLOP/s; no speedup is implied. Compare with
the default and `--tensor-attention layers` and `heads` at a mutually supported
context, identical precision, prompt chunk size, residency, and prompt token count.

The host-only placement test compares the number of remote mixers in a synthetic
five-device Nano-shaped memory budget, checks asymmetric P2P preference,
host fallback, exact per-rank payload and shared-workspace accounting, inability
to meet an estimated target, and 2,000 deterministic randomized layouts.
A real-artifact server test on target GPUs is still needed before treating
this heuristic as a performance improvement.
