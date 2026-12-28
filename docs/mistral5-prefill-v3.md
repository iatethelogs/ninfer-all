# Mistral 5 distributed prefill v3

## Observed regression

The target machine is five 10 GiB CMP 90HX GPUs (SM86), dual Xeon E5-2650 v4,
62 GiB available RAM, 56 GiB Docker memory limit, CUDA 12.9 and verified BAR1
P2P. The model is Nano 95B-A7B MXFP4 with FP8 KV, overlay vision and two
524288-token slots.

Reported results, not measurements performed by this patch:

| Configuration | 20k prefill | 65k prefill | Decode | KV positions |
| --- | ---: | ---: | ---: | ---: |
| Original, 8192 chunk, fast-prefill | 1134 | 1212 | 63.3 | 608512 |
| Original exact (additional report) | ~1000 | not reported | not reported | not reported |
| V2 balanced, 4096 chunk, exact | 420 | not reported | 61.2 | 1048576 |

Reported v2 GDP counts were 6/7/7/6/6 and pinned MoE activation staging was
zero. Thus the loss is not explained by fast-prefill alone. No attribution
of the 63% change to a single cause is justified without matched profiling.

## Concrete execution-path differences

* V2 kept root decoded matrices across all chunks of a layer span but forced
  `keeps_decoded=false` on remote holders. Compressed matrices were decoded
  anew on every remote call. The exact prefill path now maintains rank-local
  decoded offsets. The larger per-layer decoded buffer is allocated only after
  charging the complete KV capacity, two expert banks, prompt loan and launch
  headroom, with 512 MiB extra room still available. If this check/allocation
  fails, the original single-matrix buffer remains valid. Disable the optional
  cache with `NINFER_MISTRAL5_HOLDER_WORD_CACHE=off` for a matched control.
  The persistent upgrade can reduce the available elastic expert cache, so
  compare decode too, and inspect startup lines naming actual upgraded ranks.
* Equal-byte placement relocates many mixers even when fewer could satisfy the
  memory target. Each remote mixer requires a BF16 activation round trip and
  joins the root before the dependent residual write. The optional
  `NINFER_MISTRAL5_MIXER_PLACEMENT=compact` minimizes estimated root relief
  rather than trying to make every rank equally full. See
  [compact placement](mistral5-compact-placement.md).
* Previously the DSA position cells had a second complete event handshake.
  V3 sends the rows and position cells under one direct-transfer fence when
  both verified routes agree. It preserves independent staged slots otherwise.
* By default the holder uses the same stream as that GPU's experts, so a
  mixer can be queued behind expert delivery and products even though the
  mixer and routed experts read independent branches. The optional
  `NINFER_MISTRAL5_MIXER_STREAM=separate` gives holders an independent stream
  and retains the root-joined StageLink dependencies. This may overlap work
  but can also contend for GPU resources and must be qualified with graphs.
* In auto mode the v2 MoE exchange broadcasts its input using root-issued
  writes. With `NINFER_MISTRAL5_MOE_INPUT=read`, auto instead prefers each
  receiver's direct read while retaining peer writes for replies, so the root
  need not serialize the input copies on its own stream. Verification,
  ordinary CUDA pack lifetime, collection fences and fallback are unchanged.
  Forced host/peer-read/peer-write still take precedence. There is no claim
  that read bandwidth is better than write bandwidth.
* The original fast-prefill uses Q8_0 dense weights/Q8_1 inputs and the
  existing Ampere int8 expert products. V2 refused it because remote mixers
  had no corresponding workspace. V3 places that workspace, rounded matrix
  offsets and decoded words on the owning rank, uses the root's original
  arithmetic choice for relocated target DSA/GDP, and retains legacy exact
  remote FFN/head and MTP paths. It does not change KV format or expert routing.
  Exact mode remains separate and is the primary target; matching fast with
  fast and exact with exact is mandatory.
* Explicit chunk requests up to 16384 are permitted, leaving the default at
  8192 and the maximum layer span at 65536. The existing startup allocation
  check can narrow the chunk and the runtime can split an unaffordable span.
  This is not a guarantee of a 16384 chunk at full context.

## Measure before choosing

Use the [qualification runner](mistral5-qualification.md) first in exact mode
with matched context, effective chunk/span, expert limits, model, input and
sampling. Compare heads, layers and balanced; compare compact, separate
stream, receiver-driven broadcast and cache-off one at a time, then the
combined candidate. For each configuration monitor per-request prefill,
decode, aggregate two-user goodput and actual VRAM/KV capacity.

`NINFER_MISTRAL5_PROFILE=1` is a separate instrumented diagnostic run with
per-rank CUDA event timings and transfer byte counters. See
[prefill profile](mistral5-prefill-profile.md). Aggregate stage times overlap;
they are not additive GPU utilization or a substitute for wall time. The
`matrix_decode` and `matrix_round_q8` byte counts describe matrix output
processed locally, not PCIe traffic.

A successful 1000 tok/s exact prefill target, 60 tok/s decode, and full two
context operation require actual runs. No measured improvement is claimed
by the source change alone. Real-model GPU tests, numerical equivalence,
and the full Docker build require hardware qualification. The existing
driver, API, artifact, expert routing and default heads execution remain
outside this experimental change.
