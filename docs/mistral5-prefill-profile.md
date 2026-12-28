# Diagnosing Mistral 5 prefill bottlenecks

Enable `NINFER_MISTRAL5_PROFILE=1` on a **separate test server** (Docker:
`-e NINFER_MISTRAL5_PROFILE=1`). The default is off. No CUDA timing events or additional
waits are submitted in the normal path. Only eager prompt spans are profiled: warm-up,
CUDA graph capture/replay, and ordinary decode do not change. Actual graph correctness
and decode throughput must be tested separately.

Each line begins with `mistral5-profile`, written to stderr. A span line identifies the slot,
starting position, prompt tokens, chunk length, diagnostic wall time, time spent in the
final root-stream join and number of dropped event pairs. CUDA events encapsulate operations
on the stream and the physical CUDA device that executes them. Each aggregate line has
the executing device ordinal, group, stage, transfer source/destination, calls, bytes and
sum of measured stream milliseconds. Source or destination `-1` means host; `-2` means
not a transfer endpoint. On distinct-device deployments, the device ordinal can be mapped to
the startup's rank/device list. There are no per-stage waits on the CPU: the already-joined
root compute stream is waited once per profiled eager span, then all pairs are read. Event
pairs are bounded to 32,768 per span; a nonzero `dropped` means the report is incomplete.

- `gdp_inclusive` and `dsa_inclusive`: complete local mixers, including their projections,
  on the owning device (excluding inter-device transfers).
- `matrix` and `matrix_blocks`: local matrix dispatch including decode/round of weights,
  by group (GDP, DSA, FFN, head, MoE, other). These are nested in the inclusive mixer times.
- `expert_products`: local MoE kernels by device, excluding delivery and the transport.
- `expert_delivery_await`: compute-stream time waiting on the host-service delivery.
- `p2p_read` and `p2p_write`: copies timed on the actual issuing GPU; the endpoints show
  the logical direction regardless of which device issues the copy.
- `staged_d2h`, `staged_h2d`, `shared_input_d2h`, `shared_input_h2d`: actual activation
  copies through RAM. The shared input download is counted once, each upload separately.
- `vmm_bridge`, `moe_pack`, `local_copy`: device-local copies with physical byte counts.
- `link_wait_filled`, `link_wait_drained`, `shared_input_wait_*`, `moe_collect_wait`,
  `expert_side_wait` and `expert_join_wait`: stream time around event dependencies.
- `expert_delivery`: deltas of the existing per-rank host-service counters (expert weight
  read, GPU copied/promoted bytes, service time, routes/hits/misses). These are the service's
  reported work during the sample, not the activation staging. Read-ahead can straddle span
  boundaries. They are separate from the compute-stream's delivery wait.

The event sums are stream durations, not exclusive busy time or PCIe bus measurements.
Timing events can include queue gaps, and operations on several streams/devices overlap.
Never sum the groups to get an end-to-end wall time or treat an inclusive mixer time and
its matrix time as independent. For actual per-GPU utilization/busy time, collect NVML
samples or an Nsight Systems trace alongside an unprofiled benchmark. Event creation itself
adds CPU issue overhead; the reported wall time of the instrumented run must not be used
as a production throughput measurement.

For diagnosis keep the artifact, precision, context, number of slots, input tokens and
expert residency/cache settings fixed. Compare `heads`, `layers`, `balanced` on a common
context size that all modes can allocate, and compare `auto` against `host` transport.
Check exact versus fast-prefill separately at the same chunk length, and then vary the
chunk length with precision and placement fixed. Full two-slot long-context operation is
a separate qualification test. Keep profiling disabled for the final matched throughput run.

V5 also reports `moe_direct_combine` (fused peer-result sum) and marks
fit-aware preflight splits with `reason=budget`. With direct-combine, wide calls
omit `moe_pack`; the input is written directly into the stable send allocation.
Compare parallel dispatch using each rank's delivery statistics and completed
span wall time rather than summing overlapping stream events. See
[V5 performance and scheduling](mistral5-prefill-v5.md).
