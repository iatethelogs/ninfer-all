# Mistral 5: SM86 CUDA 12.9 qualification
Use a separate checkout and image tag. Do not stop or replace a production service from this script.
The benchmark refuses to start while GPU compute processes are visible. Stop any running service
yourself before qualification, and do not start other GPU work until qualification is finished.
The script starts only private loopback HTTP listeners on Docker-assigned ports, imposes a 56 GiB
RAM/swap limit, mounts the model directory read-only, and removes only containers it created.

## Build the serving and optional qualification images

```bash
git clone --branch mistral5-unified-p2p-v4 https://github.com/iatethelogs/ninfer-all.git ninfer-v4
cd ninfer-v4
DOCKER_BUILDKIT=1 docker build --build-arg CUDA_VERSION=12.9.1 \
  --build-arg UBUNTU_VERSION=24.04 --build-arg CUDA_REQUIREMENT=12.9 \
  --build-arg ARCHS=86 --build-arg JOBS=2 \
  -t ninfer:mistral5-v4-sm86-cu129 .
DOCKER_BUILDKIT=1 docker build --target qualification --build-arg CUDA_VERSION=12.9.1 \
  --build-arg UBUNTU_VERSION=24.04 --build-arg ARCHS=86 --build-arg JOBS=2 \
  -t ninfer:mistral5-v4-qualification-sm86-cu129 .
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
docker run --rm --name ninfer-v4-test --gpus all --memory=56g --memory-swap=56g \
  --ulimit memlock=-1 -p 127.0.0.1:8081:8080 \
  --mount "type=bind,source=$MODEL_DIR,target=/models,readonly" \
  -e NINFER_IMAGE_ARCH=sm86 ninfer:mistral5-v4-sm86-cu129 \
  serve "/models/$MODEL" --devices 0,1,2,3,4 --tensor-parallel \
  --tensor-attention balanced --tensor-parallel-transport auto \
  --expert-residency host --expert-host-mib 32768 --expert-locked-mib 8192 \
  --host-cache-mib auto --host-cache-reserve-mib 4096 --host-cache-max-mib 8192 \
  --max-context 524288 --max-concurrency 2 --prefill-chunk 4096 --kv-dtype fp8 \
  --spec none --vision --vision-residency overlay --cuda-graph
```

This example uses exact prefill. Append `--fast-prefill` only for a separate, lossy control.
Run the benchmark below only after the standalone test server has been stopped.

## Fast A/B at the real context capacity

With an idle GPU host, run the exact path and direct-gather experiment without
repeated long-context qualification (this does not certify both full histories):

```bash
python3 scripts/mistral5-qualify.py --model "$MODEL_DIR/$MODEL" \
  --common-context 524288 --modes balanced --precisions exact \
  --chunks 4096 --sizes 20480 --reps 2 --output 128 \
  --quick --matrix-only --no-native --full-moe-result direct-gather \
  --out results-exact20k
```

Repeat with `--reverse-order` and a new output directory to reduce load-order
bias. Add `--baseline-image <v2-or-v3-image> --baseline-modes balanced
--baseline-precisions exact` for the older exact binary. If a candidate now fits
a different span, report throughput and configured geometry separately; a
numerical comparison is inconclusive unless the geometry matches.

## Automatic qualification

```bash
python3 scripts/mistral5-qualify.py \
  --model "$MODEL_DIR/$MODEL" --profile \
  --image ninfer:mistral5-v4-sm86-cu129 \
  --test-image ninfer:mistral5-v4-qualification-sm86-cu129 \
  --out results-v4
```

For matched original-vs-new comparisons, optionally include `--baseline-image <original-image-tag>`.
It runs the original heads route by default with the same artifact, memory limits, contexts, chunk requests,
sampling, vision and cache settings. For comparison with v2 balanced exact, specify
`--baseline-modes balanced --baseline-precisions exact`. The default v4 matrix has heads/layers/balanced, exact/fast
prefill and requested chunks 4096/8192/16384. Optional experimental placement and separate mixer
stream choices, exact decoded-cache off control, mixed receiver-driven expert input, direct-gather result views and forced
host/peer-write/peer-read controls run with otherwise identical settings for each selected precision.
The script reads **effective** chunk and span from the startup log; a clamped 16384 request is
not evidence that a 16384-token kernel ran. All matrix runs use the same common context (131072)
and two configured slots. The target-capacity run is separate and asserts 1048576 available
positions for each selected precision; it also repeats the short performance measurements at the full capacity.
Use `--precisions exact` to focus on the exact path; select a measured candidate for the full check
with `--full-placement compact --full-mixer-stream separate --full-moe-input read --full-moe-result direct-gather` (or omit to keep default controls).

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
  monotonic execution counters, end-to-end goodput for one or two requests, and effective
  chunk/span. Do not compare unmatched precision, chunks, context or sampling.
- `report.json`: all individual timings, exact generated IDs, cached tokens, input/output
  hashes, capacity, and success/failure of each case.
- `matched-output-mismatches.json`: token mismatches for matched precision, actual chunk/span,
  context and request/batch geometry. Exact and lossy fast-prefill are compared separately; this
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
