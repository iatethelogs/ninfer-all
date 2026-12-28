# Mistral 5 V5: latency and exact prefill

## Evidence and priorities

Reported by the five-CMP90HX (SM86, 10 GiB each) operator on Sol, CUDA 12.9,
62 GiB RAM, 56 GiB container limit, Nano 95B-A7B MXFP4:

| Configuration | 20k prompt tokens/s | Decode tokens/s |
| --- | ---: | ---: |
| V2 balanced exact | 420 | 61.2 |
| V4 balanced exact | 429.5 | 57.4 |
| V4 balanced exact + direct-gather | 604.1 | 57.7 |
| V4 layers exact + direct-gather | 859.1 | 67.8 |
| Original fast-prefill | 1134 | 63.3 |

These are operator measurements, not controlled V5 measurements. V4 layers/direct-gather
allocated two 524288-token FP8 contexts with four verified peer views and 15 MiB of
root receipts. With simultaneous 20480-token prompts, the first client's TTFT/decode was
29.1 s/18.8 t/s, the second 51.5 s/59.5 t/s. The original heads route also exhibited
60 to 16.8 t/s mixed-work degradation. Exact prefill near 1000 t/s was reported on
the original build, independently of fast-prefill. The target is to exceed 1000
exact prompt tokens/s without trading away interactive latency or full history;
2000 t/s is a longer-term objective, not a result.

Layers is the recommended path on this machine, not a forced change to the CLI's
architecture default. Balanced remains a separate experiment. In layers, V5
defaults to compact whole DSA placement, preserving root GDP, with topology-first
minimum estimated root relief and explicit fallback to legacy placement after
an unsuccessful estimate or device allocation. Fewer remote mixers can mean fewer
serialized activation round trips but also a smaller root expert cache; compare
actual placement, cache bytes and workload rates. See
[compact placement](mistral5-compact-placement.md).

## Wide expert path: independent experiments

V4 direct-gather already avoids moving unused peer product rows. V5 adds two
opt-in controls; the unmeasured paths are not made mandatory.

- `NINFER_MISTRAL5_MOE_RESULT=direct-combine` with automatic verified P2P:
  the root combines the same BF16 rows directly from their owned peer or receipt
  buffers rather than first gathering them in root HBM. Nano loads aligned 16-byte
  vectors into per-token shared memory (15 KiB at ten routes, at most 24 KiB);
  Flash's larger latent geometry reads route pointers directly. The original
  route order, component order, FP32 accumulation/RMS and BF16 result cast are
  retained. The kernel launches one block per token instead of a gather block
  per route plus the existing combine. Mixed verified/copied peers work;
  bounded decode/graph verification still uses the original path. It also writes
  the latent projection and router IDs straight into the existing ordinary CUDA
  send allocation for wide calls, removing two root-local packing copies.
  At chunk 8192, latent 768 and ten routes, this removes a 12 MiB latent pack
  and 0.3125 MiB IDs pack per MoE call, plus up to 120 MiB of gather writes and
  the corresponding subsequent root HBM reads for remote rows. PCIe useful
  result payload is unchanged relative to direct-gather; timing is unmeasured.
- `NINFER_MISTRAL5_MOE_DISPATCH=parallel`: the ordinary eager
  `ExpertDelivery::await()` waits for the host service, so earlier code began
  and awaited each peer in sequence before the root mixer/FFN were submitted.
  For wide distributed prompts, V5 publishes all peer deliveries before
  submitting the independent root mixer and shared FFN, then awaits and launches
  each peer's products before the existing join. No new buffer loan or detached
  worker is introduced; existing StageLink fences protect data until consumption.
  If a published delivery is interrupted the executor drains outstanding peers
  before returning loans and fails closed. Narrow, speculative and captured
  decode calls retain the eager/captured paths they already used.
  The benefit depends on host RAM, PCIe and cache contention; test with and
  without receiver-driven input and independent mixer streams.

Before backing a whole span's KV, the elastic distributed path estimates the
largest affordable whole-chunk prefix from current root memory, cache and new
granules. It avoids prematurely backing the full span before splitting, while
preserving the actual allocator's transactional checks and fallback. Existing
rank-local decoded matrix reuse remains; no additional lossy fast-prefill
quantization, KV representation or expert route choice is introduced.

## Interactive scheduling

The mixed-work budget limits the *actual* prompt work submitted in a worker step,
including the combined size of packed pieces and branches, so a 65536-token
layer span cannot hide behind an 8192-token nominal chunk. All Mistral 5 attention
placements use the same policy. One prompt in isolation retains the planned
span. The budget learns from completed GPU work and permits decode rounds
between bounded prompt operations; a fixed CUDA stream priority would not
preempt an already executing kernel. A physical single-call/transfer minimum
can exceed a requested budget; this is a feedback controller, not a hard
real-time guarantee. Compare against `--prefill-stall-budget-ms 0` and check
the worst as well as p95 observed SSE spacing.

A fused prefill + decode batch is not enabled. The existing `forward_pieces`
is intended for prompt pieces and produces logits only for requested endings;
decode has separate accepted-token sampling, holds, speculative verify/rollback,
graph and publication boundaries. Mixing them would need explicit per-row modes
and differential state/stream verification, especially for MTP and prefix captures.
No additional arithmetic route is introduced without that qualification.

## Qualification

Use the [V5 qualification runner](mistral5-qualification.md). It persists calibration
in a host bind mount at /cache, supports isolated configuration tests, and reports
partial CSV/JSON, TTFT, single and concurrent rates, device/host telemetry and
per-request p95/max output pauses at 20480, 65536 and 204800 tokens/client.
Compare the same exact or fast mode, precision, context, effective span and
input. Scheduling changes may alter numerical grouping in floating point,
so compare outputs and run the real native tests; no bit-identical end-to-end
guarantee follows from a source-level arithmetic audit. The two full-context
test exercises the actual histories and decode, not just capacity allocation.

No five-GPU benchmark or full-context execution was performed in the development
environment. The measured V4 figures must not be relabeled as V5 results.
