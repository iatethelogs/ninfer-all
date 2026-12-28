# Mistral 5 distributed prefill: V4 audit and exact path

Two source review passes of the published V3 tree (07ea0b5) identified the
following issues. No GPU measurements are claimed here.

## Correctness fixes

* Root scratch is sized by the largest DSA, GDP, dense, MTP and routed workspace,
  including the recurrence's actual token count, not by MoE routes alone.
  The previous maximum could underallocate with one or two experts per token.
  Narrow forked work gets a separate safety allowance.
* Warmup respects the resident scratch width (kept tokens) when large prompt
  scratch is elastic. Empty warmup is skipped.
* Decoded weight buffers are checked before writes, cache entries include the
  actual matrix slice, and a MXFP8 encoded head gets the same band budget as
  a coded-BF16 head.
* Validate an entire prompt before any split, and preflight all pieces of a
  multi-piece prompt before advancing any slot. Reject invalid MTP dimensions,
  duplicated slots, anchors and position bounds before accessing draft arrays.
* Expert exchange rejects invalid rank, slot, or mismatched receive payload.
* Span planning now sees the allocated exchange receipts and budgets the
  upcoming decoded workspace and persistent residual storage. A failed runtime
  loan can still require a smaller span; a startup cache estimate is not a
  measurement of actual span sizes.

## Avoid four redundant gathers and full-slab peer copies

In wide distributed prefill the V3 root launches one gather grid of
`n * routes` blocks for each peer, even though each pair belongs to just one
rank. V4 passes a small by-value array of owner boundaries and received
pointers to one equivalent gather kernel. For five GPUs, 4096 input rows and
10 routes, it launches 40960 CTAs per MoE call instead of 163840. The root
keeps its existing rows. Remote rows are copied as the same BF16 bits and the
existing weighted reduction still runs in the original order. Bounded decode
and speculative verification retain their previous path. Root expert
delivery starts before peer dispatch in the wide path; neither branch changes
the other's inputs.

Optionally set `NINFER_MISTRAL5_MOE_RESULT=direct-gather` with
`--tensor-parallel-transport auto`. On peers for which a root-issued load has
passed DeviceContext's BAR1 probe, the peer records the ready fence without
copying its entire product slab. The fused gather reads only that rank's used
rows directly from its ordinary peer CUDA allocation. The next send follows
the root's gather and combine, preventing overwrites before consumption.
Unverified peers keep the original transfer path and full receipt.

For eligible view peers, the fixed root receipt needs only the bounded
decode/verification capacity (256 token rows), rather than the whole configured
prompt chunk. This is safe because larger replies are explicitly required to
be peer views. The peer product allocation itself is unchanged. For five GPUs,
Nano's latent width 768 and ten routes at chunk 8192:

| | Old full copies | Direct gather with all four verified peers |
| --- | ---: | ---: |
| Root receipt capacity | 480 MiB | 15 MiB |
| Logical return bytes per MoE call | 480 MiB | <=120 MiB (about 96 MiB under even routing) |

These are allocation and logical payload calculations, not measured PCIe
traffic or speed. The remote load kernel can be slower than a copy engine on
some topologies. The direct-view path is opt-in. The normal fused gather
still uses the existing copied receipts. Startup diagnostics report the actual
verified view peers and allocation. No additional quantization is introduced.

## Qualification

Use the [V4 CUDA 12.9/SM86 qualification runner](mistral5-qualification.md).
It compares exact to exact, reports missing baseline geometry, checks
candidate parameters in the retained two-slot tests, verifies MTP actually
runs, and checks profiling logs for dropped samples. The profile now times
VMM KV backing, workspace loans, return and actual split steps separately
from CUDA stages. It is intentionally not used for uninstrumented rates.

New tests cover byte-exact fused gathers, alternating exposed/copied peer
views and graph replay, malformed prompt/pieces/draft inputs and low
expert-count allocations. Hardware execution on all five target GPUs and
end-to-end prefill/decode measurements remain required.
