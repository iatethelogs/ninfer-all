# Mistral 5: SM86 CUDA 12.9 qualification
Use a separate checkout and image tag. Do not stop or replace a production service from this script.
The benchmark refuses to start while GPU compute processes are visible. Stop any running service
yourself before qualification, and do not start other GPU work until qualification is finished.
The script starts only private loopback HTTP listeners on Docker-assigned ports, imposes a 56 GiB
RAM/swap limit, mounts the model directory read-only, and removes only containers it created. All temporary
containers (serving and native) mount the same writable calibration directory at `/cache`.
Specify `--cache-dir /absolute/path/to/ninfer-qualification-cache` to reuse an existing dedicated
cache across scenarios, runs and output directories. The default is
`~/.cache/ninfer/mistral5-qualification`. It is created automatically and is never deleted by
the script. Device profiles can still require recalibration if missing or incompatible; do not
copy an unverified profile from a different GPU setup.

## Build the serving and optional qualification images

```bash
git clone --branch mistral5-unified-p2p-v5 https://github.com/iatethelogs/ninfer-all.git ninfer-v5
cd ninfer-v5
DOCKER_BUILDKIT=1 docker build --build-arg CUDA_VERSION=12.9.1 \
  --build-arg UBUNTU_VERSION=24.04 --build-arg CUDA_REQUIREMENT=12.9 \
  --build-arg ARCHS=86 --build-arg JOBS=2 \
  -t ninfer:mistral5-v5-sm86-cu129 .
DOCKER_BUILDKIT=1 docker build --target qualification --build-arg CUDA_VERSION=12.9.1 \
  --build-arg UBUNTU_VERSION=24.04 --build-arg ARCHS=86 --build-arg JOBS=2 \
  -t ninfer:mistral5-v5-qualification-sm86-cu129 .
```

The runtime driver compatibility floor is 12.9; the NVIDIA driver comes from the host. The
qualification image is intentionally separate and has the compiled CTest targets and CUDA toolkit.
These are build commands, not a claim that the CUDA 12.9 image has already built or passed on
the five-card server.

## Production-equivalent test launch

With GPUs idle, substitute the actual model directory and file. This starts an isolated test
server on loopback port 8081, not the existing DSH service. Use a unique container name and
different free host port if this test name or port is already in use.

```bash
MODEL_DIR=/absolute/path/to/models
MODEL=NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-r2-ninferall-v4.ninfer
CACHE_DIR="$HOME/.cache/ninfer/mistral5-qualification"
mkdir -p "$CACHE_DIR"
docker run --rm --name ninfer-v5-test --gpus all --memory=56g --memory-swap=56g \
  --ulimit memlock=-1 -p 127.0.0.1:8081:8080 \
  --mount "type=bind,source=$MODEL_DIR,target=/models,readonly" \
  --mount "type=bind,source=$CACHE_DIR,target=/cache" \
  -e NINFER_IMAGE_ARCH=sm86 -e NINFER_MISTRAL5_MOE_RESULT=direct-gather \
  ninfer:mistral5-v5-sm86-cu129 \
  serve "/models/$MODEL" --devices 0,1,2,3,4 --tensor-parallel \
  --tensor-attention layers --tensor-parallel-transport auto \
  --expert-residency host --expert-host-mib 32768 --expert-locked-mib 8192 \
  --host-cache-mib auto --host-cache-reserve-mib 4096 --host-cache-max-mib 8192 \
  --max-context 524288 --max-concurrency 2 --prefill-chunk 4096 --kv-dtype fp8 \
  --spec none --vision --vision-residency overlay --cuda-graph
```

This example uses exact prefill. Append `--fast-prefill` only for a separate, lossy control.
Run the benchmark below only after the standalone test server has been stopped.

## Focused measurements at the real context capacity

Each of the following commands starts only the selected configurations. Use a fresh output
directory on each run; the calibration directory persists independently of it.

Single cold prefill at 20k input, no concurrent, vision, soak or native checks. Change
`--output` to 512 if decode throughput is also needed; 1 output token isolates prefill.

```bash
python3 scripts/mistral5-qualify.py --model "$MODEL_DIR/$MODEL" \
  --cache-dir "$CACHE_DIR" --single-only --common-context 524288 \
  --modes layers --precisions exact --chunks 8192 --sizes 20480 \
  --reps 2 --output 1 --placement compact --moe-result direct-gather \
  --out results-v5-single20k
```

For another **single** setting, change only that option and `--out`. No copy-mode control
is added unless explicitly requested as a separate run. To include a matched prior binary
without running a separate full matrix, add `--baseline-image <v4-image> --baseline-modes layers
--baseline-precisions exact --baseline-moe-result direct-gather`. The baseline uses its old
placement/scheduler policy rather than V5-only options.

To compare simultaneous users at each of 20,480, 65,536 and 204,800 input tokens/client,
run the latency-only suite (512 generated tokens/client and two full-capacity slots by default).
The selected model is warmed once per container; the two clients begin each measured run
together. The **heads** control always uses legacy MoE result copying and no distributed mixer
placement, while layers/balanced use the selected peer result/placement settings. Choose a
common context such as 262144 for the three-mode comparison: heads may not fit two
524288-token contexts on this hardware. Separately repeat layers at the full capacity:

```bash
python3 scripts/mistral5-qualify.py --model "$MODEL_DIR/$MODEL" \
  --cache-dir "$CACHE_DIR" --latency-only --common-context 262144 \
  --modes heads layers balanced --precisions exact --chunks 8192 \
  --sizes 20480 65536 204800 --output 512 --reps 2 \
  --placement compact --moe-result direct-gather --out results-v5-latency
```

For a directed mixed-work regression, add `--staggered` to the latency-only
command: client B starts only after the first visible output of client A. This
avoids a false pass when equal simultaneous prompts finish prefill together.
Each pair must show concurrent prefill and decode-ready work in load telemetry
or a positive paced-prefill counter delta; otherwise the directed test fails
as inconclusive. The same-time test also reports whether this overlap was
observed, without claiming that simultaneous submission necessarily exercised
the mixed scheduler. The CSV includes these observations and paced-prefill
counters when the server provides them.

Select `--modes layers` for one container; use `--focused` for both single and parallel
rows under only your selected settings. Focused defaults are layers, exact, 8192 chunk.
Try `--moe-result direct-combine` separately to test fused peer-result accumulation,
and `--moe-dispatch parallel` to test parallel peer scheduling (wide distributed prompt only).
Use `--prefill-stall-budget-ms 0` for the scheduler's disabled-budget comparison, or a
candidate budget (e.g. 250). `--decode-rounds-per-prefill N` controls the explicit decode
round policy. The baseline image is not given these V5-only flags. The older
`--quick --matrix-only --no-native` recipe remains available and can include both copy
and direct-result cases rather than only the requested result option.

The streaming latency suite records time between successive nonempty SSE output
deltas at the client. It excludes prompt progress, the delay before the first visible
output (reported separately as TTFT), and the terminal accounting event.
The report records the cumulative generated-token number on each chunk. If UTF-8 or
output filtering suppressed/combined tokens or the client received multiple chunks
together, this is **observed output-delta spacing**, not an inferred per-token GPU trace.
Per-request coverage is marked explicitly, and engine cumulative elapsed timing at
visible commits is reported separately when present. No synthetic gap is inserted for
an invisible token. A latency-only run fails if a client emits no measurable gap.
The requested and effective chunk/span are recorded, and a compact placement fallback
is surfaced without relabeling it an accepted compact run. `--placement auto` uses each
image’s default (V5 layers prefers compact); `--placement balanced` forces the legacy placement.

`summary.csv`, per-client `requests.csv` and `report.json` update after every measured single/pair group, including
partial status, and are replaced atomically. The console reports the case counter,
current stage, elapsed time during startup/native/long measurement steps, and
throughput after each group. Nothing in a focused report certifies full-history,
vision or MTP correctness.

Repeat any focused comparison with `--reverse-order` and a new output directory to reduce
load-order bias. If a candidate now fits a different span, report throughput and configured
geometry separately; an unmatched numerical comparison is inconclusive.

## Native commit timing (no SSE text filtering)

For a protocol-neutral token-commit timing check, use the same persistent cache
and qualification image. The test uses `Engine::submit_group` and the existing
`OutputSink::timing` observations. With plain decode it requires every token
commit to have been observed, even when its visible UTF-8 bytes would be
coalesced by the HTTP stream. With MTP enabled, it reports stable commit spacing,
not invented timestamps for the tokens accepted together.

```bash
docker run --rm --gpus all --memory=56g --memory-swap=56g \
  --ulimit memlock=-1 \
  --mount "type=bind,source=$MODEL_DIR,target=/models,readonly" \
  --mount "type=bind,source=$CACHE_DIR,target=/cache" \
  -e NINFER_DEVICE_PROFILES=/cache/device-profiles.json \
  -e NINFER_MISTRAL5_ARTIFACT="/models/$MODEL" -e NINFER_MISTRAL5_DEVICES=0,1,2,3,4 \
  -e NINFER_MISTRAL5_TEST_LATENCY=1 -e NINFER_MISTRAL5_TEST_LATENCY_MODE=layers \
  -e NINFER_MISTRAL5_MOE_RESULT=direct-gather \
  ninfer:mistral5-v5-qualification-sm86-cu129 \
  ctest --test-dir /qualification-build -V -R '^ninfer_mistral5_distributed_attention_real_test$'
```

The test defaults to 20480,65536,204800 tokens per client and 512 output;
`NINFER_MISTRAL5_TEST_LATENCY_SIZES`, `NINFER_MISTRAL5_TEST_LATENCY_OUTPUT`,
`NINFER_MISTRAL5_TEST_CHUNK`, `NINFER_MISTRAL5_TEST_LATENCY_CONTEXT` and
`NINFER_MISTRAL5_TEST_STALL_BUDGET_MS` override defaults. Use context 262144
for a three-mode matched run; heads defaults to that size. The native test uses
its fixed equal expert shares rather than the HTTP server's automatic shares;
compare native to native and HTTP to HTTP.

## Automatic qualification

```bash
python3 scripts/mistral5-qualify.py \
  --model "$MODEL_DIR/$MODEL" --profile \
  --image ninfer:mistral5-v5-sm86-cu129 \
  --test-image ninfer:mistral5-v5-qualification-sm86-cu129 \
  --out results-v5
```

For matched original-vs-new comparisons, optionally include `--baseline-image <original-image-tag>`.
It runs the original heads route by default with the same artifact, memory limits, contexts, chunk requests,
sampling, vision and cache settings. For comparison with v2 balanced exact, specify
`--baseline-modes balanced --baseline-precisions exact`. The default V5 extended matrix has layers/balanced/heads, exact/fast
prefill and requested chunks 4096/8192/16384. Optional experimental placement and separate mixer
stream choices, exact decoded-cache off control, mixed receiver-driven expert input, direct-gather result views and forced
host/peer-write/peer-read controls run with otherwise identical settings for each selected precision.
The script reads **effective** chunk and span from the startup log; a clamped 16384 request is
not evidence that a 16384-token kernel ran. All matrix runs use the same common context (131072)
and two configured slots. The target-capacity run is separate and asserts 1048576 available
positions for each selected precision; it also repeats the short performance measurements at the full capacity.
Use `--precisions exact` to focus on the exact path. The default full-context architecture is
layers; use `--full-mode balanced` to qualify the experimental mixer distribution.
Select a measured candidate for the full check with
`--full-placement compact --full-moe-result direct-gather` or `--full-moe-result direct-combine`
(other full configuration controls remain available). Use `--full-only` to skip the common-context
matrix and run the chosen full qualification, without the expense of the unrelated controls.
For example: `--full-only --full-mode layers --precisions exact --full-chunk 8192
--full-placement compact --full-moe-result direct-combine`. Add `--no-native` for an HTTP-only
full-history test, explicitly not native qualification. Without `--no-native` the native regression
suite still runs all its checks, including the selected full-slot mode and candidate knobs.

The benchmark exercises exact deterministic token-ID prompts of sizes 512, 20480, 65536, two
concurrent requests, repeated isolation checks, a retained prefix continuation, vision overlay
with a generated PNG (or supplied `--vision-image`), and a repeated-request soak. A full-context
run submits two 524272-token prompts plus 16 output tokens per request. The native slots CTest
also retains both full histories through batched decode, tests checkpoint images, VMM ownership,
MTP rejection/rollback, fixed/elastic cache and peer transfers. The native tests require the
qualification image; `--no-native` explicitly omits this part. Full qualification is expensive:
loading the model repeatedly and filling both long contexts can take hours. The full benchmark
does not run until explicitly invoked; a smaller smoke run is:

```bash
python3 scripts/mistral5-qualify.py --model "$MODEL_DIR/$MODEL" \
  --quick --no-native --modes balanced --precisions exact --chunks 4096 8192 \
  --sizes 512 20480 --reps 1 --soak-rounds 2 --out results-smoke
```

The synthetic prompts intentionally follow the existing C++ test's deterministic token-ID
generator. They allow exact token lengths and reproducible comparisons, but are not a
representative natural-text routing workload or quality evaluation.

### Read the results

- `summary.csv`: median per-request prefill/decode, combined engine phase rates from the
  monotonic execution counters, end-to-end goodput for one or two requests, effective
  chunk/span, SSE visible TTFT, pooled p95/max output gaps and worst per-request p95, gap sample
  counts, engine-visible timing gaps and complete token coverage status. Per-request values
  and raw intervals appear in report.json. Do not compare unmatched precision, chunks,
  context or sampling.
- `report.json`: all individual timings, exact generated IDs, cached tokens, input/output
  hashes, capacity, compact/direct result startup evidence, and success/failure of each case.
- `matched-output-mismatches.json`: token mismatches for matched architecture mode, precision, actual chunk/span,
  context and request/batch geometry. Dynamic scheduling can vary actual splits within a startup
  span, so matched greedy output is a regression signal, not complete numerical equivalence.
  Exact and lossy fast-prefill are compared separately; this
  is not a claim of full-logit numerical equivalence.
- `performance-targets.json`: full-capacity single-request target checks at 20k/65k,
  per selected precision, configurable via `--min-prefill` (1000 tok/s) and `--min-decode` (60 tok/s).
- Per-case `server.log`, `startup.log`, `command.json` and `container-state.json` preserve
  diagnostics and configuration; `telemetry.jsonl` contains /metrics, /v1/load and Docker stats.
  `pcie-total-rx-tx.log` is NVIDIA's total PCIe RX/TX sampling, **not** per-peer traffic. If
  unsupported by the device, the raw log may be empty or report an error.
- `--profile` runs separate exact and fast diagnostic cases with `NINFER_MISTRAL5_PROFILE=1`; their timings are
  not used for uninstrumented performance comparisons, and the profiles appear in server.log.
- `native-results.json` and the native test logs distinguish test failure from skipped tests. The full-slot native test receives the selected candidate environment and explicit chunk; it fails rather than claiming qualification if startup clamps it.
  A nonzero script exit reports failed cases, matched greedy mismatches, native test failure
  or missed performance targets, so never interpret an output directory alone as success.

If a requested layer mode, precision, transport or chunk does not start, inspect its startup and
container state logs rather than silently dropping the failed case. A startup capacity check or
GPU utilization sample alone does not establish that both full contexts actually execute.

The vision check is a smoke test: a nonempty answer and extra prompt tokens against a text-only control, not a semantic image-recognition score. The baseline coverage report explicitly labels unmatched startup geometry as inconclusive. The prefill profile reports actual span splits and host VMM timings.
