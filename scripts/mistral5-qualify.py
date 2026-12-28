#!/usr/bin/env python3
"""Isolated CUDA-server regression/throughput matrix for Mistral 5.

No external Python dependencies. Never reuses or stops an existing container. Run only on idle
GPUs. The output directory contains machine-readable per-request timings, telemetry and raw logs.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import struct
import zlib
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid


MODES = ("heads", "layers", "balanced")
SIZES = (512, 20480, 65536)
CHUNKS = (4096, 8192, 16384)
TOKEN_CONTEXT = 524288
MEMORY_LIMIT = "56g"
CHUNK_LOG = re.compile(r"Mistral 5, (\d+) sequences, (\d+) prompt rows(?: layer by layer in spans of (\d+))?")
NATIVE_TEST = "ninfer_mistral5_distributed_attention_real_test"
SLOTS_TEST = "ninfer_mistral5_distributed_attention_slots_real_test"


@dataclass(frozen=True)
class Case:
    image: str
    label: str
    mode: str
    fast: bool
    chunk: int
    context: int
    transport: str = "auto"
    profile: bool = False
    placement: str = 'balanced'
    mixer_stream: str = 'default'
    holder_cache: str = 'auto'
    moe_input: str = 'write'
    moe_result: str = 'copy'

    @property
    def key(self):
        return f"{self.label}-{self.mode}-{'fast' if self.fast else 'exact'}-{self.chunk}-{self.context}-{self.transport}" + ("-profile" if self.profile else "") + ("-compact" if self.placement == "compact" else "") + ("-separate" if self.mixer_stream == "separate" else "") + ("-no-word-cache" if self.holder_cache == "off" else "") + ("-moe-pull" if self.moe_input == "read" else "") + ("-direct-gather" if self.moe_result == "direct-gather" else "")


def prompt(count, seed):
    # Same deterministic valid vocabulary range as test_distributed_attention_real.cpp.
    # This is a synthetic routing workload, not a representative natural text quality evaluation.
    out = [1]
    while len(out) < count:
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append(1000 + ((seed >> 8) % 60000))
    return out


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def command(argv, *, check=True):
    result = subprocess.run(argv, check=False, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60)
    if check and result.returncode:
        raise RuntimeError(f"{argv[0]} exited {result.returncode}: {result.stdout[-3000:]}")
    return result.stdout


def api(url, route, body=None, raw=False, timeout=14400):
    data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
    req = urllib.request.Request(url + route, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            result = response.read().decode()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} {route}: {error.read().decode()[:2000]}") from error
    return result if raw else json.loads(result)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def completion(url, ids, output=32, cache=False):
    started = time.monotonic()
    response = api(url, "/completion", {
        "prompt": ids, "temperature": 0, "seed": 1, "n_predict": output,
        "ignore_eos": True, "cache_prompt": cache, "return_tokens": True,
        "stream": False,
        "response_fields": ["tokens", "tokens_predicted", "tokens_evaluated", "tokens_cached",
                            "truncated", "stop_type", "timings", "id_slot", "session_digest"],
    })
    wall = time.monotonic() - started
    require(response["tokens_evaluated"] == len(ids),
            f"prompt length changed: expected {len(ids)}, got {response['tokens_evaluated']}")
    require(response["tokens_predicted"] == output and len(response["tokens"]) == output,
            f"generation stopped early: {response['tokens_predicted']}/{output}")
    require(not response["truncated"], "request truncated")
    require(cache or response["tokens_cached"] == 0, "cold benchmark unexpectedly reused a prefix")
    require(response["stop_type"] == "limit", f"unexpected stop reason: {response['stop_type']}")
    return {
        "tokens": response["tokens"], "prompt_tokens": len(ids), "prompt_digest": digest(ids),
        "output_tokens": output, "output_digest": digest(response["tokens"]),
        "tokens_cached": response["tokens_cached"], "wall_seconds": wall,
        "timings": response["timings"], "slot": response.get("id_slot"),
        "session_digest": response.get("session_digest"),
    }


def concurrent(url, prompts, output, cache=False):
    gate = threading.Barrier(len(prompts))

    def run(ids):
        gate.wait()
        return completion(url, ids, output, cache)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        jobs = [pool.submit(run, ids) for ids in prompts]
        rows = [job.result() for job in jobs]
    return rows, time.monotonic() - start


def effective_chunk(log):
    matches = CHUNK_LOG.findall(log)
    if not matches:
        raise RuntimeError("actual Mistral 5 prompt chunk missing from startup log")
    _, chunk, span = matches[-1]
    return int(chunk), int(span or chunk)


def docker_options(args, case_dir):
    model = args.model
    return ["docker", "run", "--pull=never", "--cidfile", str(case_dir / "container-id"),
            "--gpus", "all", "--memory=" + args.memory_limit, "--memory-swap=" + args.memory_limit,
            "--ulimit", "memlock=-1", "--mount",
            f"type=bind,source={model.parent},target=/models,readonly"]


def server_args(args, case):
    model = "/models/" + args.model.name
    flags = ["serve", model, "--devices", args.devices, "--tensor-parallel", "--tensor-attention",
             case.mode, "--tensor-parallel-transport", case.transport, "--expert-residency", "host",
             "--expert-host-mib", "32768", "--expert-locked-mib", "8192",
             "--host-cache-mib", "auto", "--host-cache-reserve-mib", "4096",
             "--host-cache-max-mib", "8192", "--max-context", str(case.context),
             "--max-concurrency", "2", "--prefill-chunk", str(case.chunk), "--kv-dtype", "fp8",
             "--spec", "none", "--vision", "--vision-residency", "overlay", "--cuda-graph"]
    if case.fast:
        flags.append("--fast-prefill")
    # Original upstream may only support heads, not the new transport flag. The base already
    # accepts --tensor-parallel-transport, so an optional original image is a matched heads control.
    return flags


def confirm_idle(args):
    # Refuse to compete with a production inference server. Never kill its processes or containers.
    inventory = command(["nvidia-smi", "--query-gpu=index,uuid,compute_cap,memory.total",
                         "--format=csv,noheader,nounits"])
    detected = [line.strip() for line in inventory.splitlines() if line.strip()]
    require(len(detected) == len(args.devices.split(",")) == 5,
            f"expected exactly five visible GPUs, found {len(detected)}")
    require(all(line.split(",")[2].strip() == "8.6" for line in detected),
            f"expected five SM86 devices: {inventory}")
    processes = command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                         "--format=csv,noheader,nounits"])
    require(not processes.strip() or processes.strip() == "No running processes found",
            "GPU compute processes already active. Stop production manually before qualification.")
    return inventory


def logs(cid):
    return command(["docker", "logs", cid], check=False)


def delete_own_container(cidfile):
    # Docker writes the CID itself; never identify a container by a static name or image.
    if cidfile.exists():
        cid = cidfile.read_text().strip()
        if re.fullmatch(r"[a-f0-9]{64}", cid):
            command(["docker", "rm", "-f", "-v", cid], check=False)


@contextmanager
def serve(args, case, case_dir):
    cmd = docker_options(args, case_dir) + ["-d", "-p", "127.0.0.1::8080", "-e", "NINFER_IMAGE_ARCH=sm86"]
    if case.profile:
        cmd += ["-e", "NINFER_MISTRAL5_PROFILE=1"]
    if case.placement == "compact":
        cmd += ["-e", "NINFER_MISTRAL5_MIXER_PLACEMENT=compact"]
    if case.mixer_stream == "separate":
        cmd += ["-e", "NINFER_MISTRAL5_MIXER_STREAM=separate"]
    if case.holder_cache == "off":
        cmd += ["-e", "NINFER_MISTRAL5_HOLDER_WORD_CACHE=off"]
    if case.moe_input == "read":
        cmd += ["-e", "NINFER_MISTRAL5_MOE_INPUT=read"]
    if case.moe_result == "direct-gather":
        cmd += ["-e", "NINFER_MISTRAL5_MOE_RESULT=direct-gather"]
    cmd += [case.image] + server_args(args, case)
    (case_dir / "command.json").write_text(json.dumps(cmd, indent=2))
    cidfile = case_dir / "container-id"
    cid = None
    try:
        command(cmd)
        cid = cidfile.read_text().strip()
        require(bool(re.fullmatch(r"[a-f0-9]{64}", cid)), "unexpected Docker container id")
        port = command(["docker", "port", cid, "8080/tcp"]).strip()
        match = re.fullmatch(r"127\.0\.0\.1:(\d+)", port)
        require(match, f"server port is not a private loopback binding: {port}")
        url = f"http://127.0.0.1:{match.group(1)}"
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            running = command(["docker", "inspect", "-f", "{{.State.Running}}", cid]).strip()
            require(running == "true", "server stopped during startup")
            try:
                load = api(url, "/v1/load", timeout=5)
                break
            except (OSError, RuntimeError, ValueError):
                time.sleep(2)
        else:
            raise RuntimeError("server not ready before startup deadline")
        initial = logs(cid)
        (case_dir / "startup.log").write_text(initial)
        chunk, span = effective_chunk(initial)
        capacity = load["capacity"]
        require(capacity["max_context"] == case.context, "server reduced requested per-slot context")
        require(capacity["max_concurrency"] == 2, "server changed requested concurrency")
        require(capacity["kv_capacity_tokens"] == 2 * case.context,
                f"server has only {capacity['kv_capacity_tokens']} positions; requested {2 * case.context}")
        if case.mode != "heads" and case.transport != "host":
            require("MoE activation exchange pinned-host staging: 0.00 MiB" in initial,
                    "fully connected topology did not use all-direct MoE transport")
        if case.moe_result == "direct-gather" and case.transport == "auto":
            direct = re.search(r"MoE direct-gather verified peers (\d+)/(\d+)", initial)
            require(direct and int(direct[1]) > 0, "direct-gather case did not verify any peer views")
        yield url, cid, chunk, span, load
    finally:
        try:
            if cid:
                (case_dir / "server.log").write_text(logs(cid))
                (case_dir / "container-state.json").write_text(
                    command(["docker", "inspect", "-f", "{{json .State}}", cid], check=False))
        finally:
            delete_own_container(cidfile)


class Telemetry:
    """Observe engine counters, NVML GPU metrics, PCIe total RX/TX and container memory."""
    def __init__(self, url, cid, directory, interval):
        self.url, self.cid, self.directory, self.interval = url, cid, directory, interval
        self.stop_event = threading.Event()
        self.peak_running = 0
        self.peak_kv = 0
        self.thread = None
        self.dmon = None
        self.pcie_file = None

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        self.pcie_file = (self.directory / "pcie-total-rx-tx.log").open("w")
        try:
            self.dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1"],
                                         stdout=self.pcie_file, stderr=subprocess.STDOUT)
        except OSError as error:
            self.pcie_file.write(str(error))
        return self

    def sample(self):
        with (self.directory / "telemetry.jsonl").open("w") as file:
            while not self.stop_event.is_set():
                row = {"time": time.time()}
                try:
                    row["load"] = api(self.url, "/v1/load", timeout=4)
                    self.peak_running = max(self.peak_running, row["load"]["requests"]["running"])
                    self.peak_kv = max(self.peak_kv, row["load"]["occupancy"]["device_main_kv_tokens"])
                    row["metrics"] = api(self.url, "/metrics", raw=True, timeout=4)
                    row["container_memory"] = command(["docker", "stats", "--no-stream",
                                                        "--format", "{{json .}}", self.cid]).strip()
                except Exception as error:
                    row["sample_error"] = str(error)
                file.write(json.dumps(row) + "\n")
                file.flush()
                self.stop_event.wait(self.interval)

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=15)
        if self.dmon and self.dmon.poll() is None:
            self.dmon.terminate()
            try:
                self.dmon.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.dmon.kill()
                self.dmon.wait()
        self.pcie_file.close()


def fixture_image(path):
    # Small deterministic RGB fixture; no dependencies and no downloaded media.
    width = height = 112
    row = b"\0" + bytes((230, 15, 15)) * (width // 2) + bytes((10, 20, 230)) * (width // 2)
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(
            ">I", zlib.crc32(tag + payload))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                     chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))
    return path


def image_check(url, image):
    # Image must be local. No remote URL or data leaves the test host.
    data = base64.b64encode(image.read_bytes()).decode()
    mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
    models = api(url, "/v1/models")["data"]
    require(models, "model list empty")
    response = api(url, "/v1/chat/completions", {
        "model": models[0]["id"], "temperature": 0, "max_tokens": 64,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
            {"type": "text", "text": "Briefly describe this image."}
        ]}],
    })
    message = response["choices"][0]["message"]
    require(message.get("content") or message.get("reasoning_content") or message.get("reasoning"),
            "vision response is empty")
    # This proves media expands the prompt, not that the vision tower describes it correctly.
    text = api(url, "/v1/chat/completions", {
        "model": models[0]["id"], "temperature": 0, "max_tokens": 1,
        "messages": [{"role": "user", "content": "Briefly describe this image."}]
    })
    require(response["usage"]["prompt_tokens"] > text["usage"]["prompt_tokens"],
            "vision prompt did not contain extra media tokens")
    return {"response": response, "text_only_prompt_tokens": text["usage"]["prompt_tokens"],
            "media_expansion_smoke": "pass"}


PHASE_METRICS = (
    "llamacpp:prompt_tokens_total", "llamacpp:prompt_seconds_total",
    "llamacpp:tokens_predicted_total", "llamacpp:tokens_predicted_seconds_total",
)


def phase_metrics(url):
    values = {}
    for line in api(url, "/metrics", raw=True, timeout=10).splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] in PHASE_METRICS:
            values[fields[0]] = float(fields[1])
    require(all(key in values for key in PHASE_METRICS), "missing phase counters")
    return values


def phase_delta(before, after):
    prefill, prompt_s, decoded, decode_s = (after[key] - before[key] for key in PHASE_METRICS)
    require(min(prefill, prompt_s, decoded, decode_s) >= 0, "phase counter reset")
    require(not prefill or prompt_s > 0, "prefill counter advanced without execution time")
    require(not decoded or decode_s > 0, "decode counter advanced without execution time")
    return {"engine_prefill_tokens": prefill, "engine_prefill_seconds": prompt_s,
            "engine_decode_tokens": decoded, "engine_decode_seconds": decode_s,
            "engine_prefill_tok_s": prefill / prompt_s if prompt_s else 0,
            "engine_decode_tok_s": decoded / decode_s if decode_s else 0}


def wait_phase_metrics(url, before, expected_prefill, output, clients):
    deadline = time.monotonic() + 5.0
    while True:
        after = phase_metrics(url)
        phases = phase_delta(before, after)
        if (phases["engine_prefill_tokens"] == expected_prefill and
                clients * (output - 1) <= phases["engine_decode_tokens"] <= clients * output):
            return after
        if time.monotonic() >= deadline:
            raise RuntimeError(f"unmatched phase counters: expected prefill {expected_prefill}, "
                               f"decode {clients*(output-1)}..{clients*output}, got {phases}")
        time.sleep(0.1)


def rows_for(case, chunk, span, args, url):
    rows = []
    # Matching warmup keeps cold model/kernel loading out of measured samples.
    completion(url, prompt(512, 123), 16)
    for size, repeat in itertools.product(args.sizes, range(args.reps)):
        a, b = prompt(size, 17 + repeat), prompt(size, 91 + repeat)
        before = phase_metrics(url)
        single = completion(url, a, args.output)
        middle = wait_phase_metrics(url, before, size, args.output, 1)
        pair, wall = concurrent(url, (a, b), args.output)
        after = wait_phase_metrics(url, middle, 2 * size, args.output, 2)
        for label, results, total, phases in (
            ("single", [single], single["wall_seconds"], phase_delta(before, middle)),
            ("parallel", pair, wall, phase_delta(middle, after)),
        ):
            for slot, result in enumerate(results):
                rows.append({**asdict(case), "effective_chunk": chunk, "effective_span": span,
                             "scenario": label, "repeat": repeat, "slot": slot,
                             "group_wall_seconds": total, **phases, **result})
    return rows


def safety_checks(args, url, full):
    a, b, other = (prompt(3072, seed) for seed in (17, 91, 912))
    pair, _ = concurrent(url, (a, b), 32)
    changed, _ = concurrent(url, (a, other), 32)
    repeated, _ = concurrent(url, (a, b), 32)
    require(pair[0]["tokens"] == changed[0]["tokens"],
            "sequence A changed after replacing only sequence B")
    require([r["tokens"] for r in pair] == [r["tokens"] for r in repeated],
            "repeated batch changed greedy token IDs")
    cold = completion(url, prompt(4096, 1234), cache=True)
    continuation = prompt(4096, 1234) + cold["tokens"] + prompt(16, 123)[1:]
    warm = completion(url, continuation, cache=True)
    require(warm["tokens_cached"] >= 4095, "retained continuation missed prefix cache")
    checks = {"isolation": "pass", "repeatability": "pass", "prefix_cached": warm["tokens_cached"]}
    if args.vision_image:
        checks["vision"] = image_check(url, args.vision_image)
    for _ in range(args.soak_rounds):
        soak, _ = concurrent(url, (a, b), 32)
        require([r["tokens"] for r in soak] == [r["tokens"] for r in pair],
                "soak run changed greedy token IDs")
    checks["soak_rounds"] = args.soak_rounds
    if full:
        # Use cold requests; do not retain the 1M-token synthetic workload in host cache after it
        # completes. The slots C++ test additionally retains both sequences through batched decode.
        inputs = (prompt(TOKEN_CONTEXT - 16, 81), prompt(TOKEN_CONTEXT - 16, 443))
        started = time.time()
        pair, wall = concurrent(url, inputs, 16)
        checks["full_context"] = {"started": started, "finished": time.time(),
                                  "prompt_lengths": [r["prompt_tokens"] for r in pair],
                                  "output_lengths": [r["output_tokens"] for r in pair],
                                  "wall_seconds": wall}
    return checks


def matrix(args):
    for mode, fast, chunk in itertools.product(args.modes, args.precisions, args.chunks):
        yield Case(args.image, "v4", mode, fast == "fast", chunk, args.common_context)
        if (args.quick and mode == "balanced" and
                getattr(args, "full_moe_result", "copy") == "direct-gather"):
            yield Case(args.image, "v4", mode, fast == "fast", chunk, args.common_context,
                       moe_result="direct-gather")
        if (args.baseline_image and mode in getattr(args, "baseline_modes", ("heads",))
                and fast in getattr(args, "baseline_precisions", ("exact", "fast"))):
            yield Case(args.baseline_image, "original", mode, fast == "fast", chunk, args.common_context)
    # Separate transport controls with otherwise identical settings.
    if not args.quick:
        for precision in args.precisions:
            fast = precision == "fast"
            for route in ("host", "peer-read", "peer-write"):
                yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context, route)
            yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context,
                       placement="compact")
            yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context,
                       mixer_stream="separate")
            yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context,
                       moe_input="read")
            yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context,
                       holder_cache="off")
            yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context,
                       moe_result="direct-gather")
            yield Case(args.image, "v4", "balanced", fast, args.full_chunk, args.common_context,
                       placement="compact", mixer_stream="separate", moe_input="read")


def write_summary(directory, cases):
    (directory / "report.json").write_text(json.dumps(cases, indent=2))
    columns = ["key", "status", "effective_chunk", "effective_span", "scenario", "prompt_tokens",
               "prefill_median_tok_s", "decode_median_tok_s", "engine_prefill_median_tok_s",
               "engine_decode_median_tok_s", "aggregate_median_generated_tok_s",
               "note"]
    with (directory / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            if case["status"] != "pass":
                writer.writerow({"key": case["key"], "status": case["status"],
                                 "note": case.get("error", "")})
                continue
            groups = {}
            for row in case.get("rows", []):
                groups.setdefault((row["scenario"], row["prompt_tokens"]), []).append(row)
            for (scenario, size), rows in groups.items():
                # Aggregate end-to-end goodput uses one denominator per concurrent group;
                # per-slot rates are server-reported active phase rates, not summed.
                group_rates = [
                    sum(r["output_tokens"] for r in rows if r["repeat"] == repeat) /
                    next(r["group_wall_seconds"] for r in rows if r["repeat"] == repeat)
                    for repeat in {r["repeat"] for r in rows}
                ]
                writer.writerow({
                    "key": case["key"], "status": "pass", "scenario": scenario,
                    "prompt_tokens": size, "effective_chunk": rows[0]["effective_chunk"],
                    "effective_span": rows[0]["effective_span"],
                    "prefill_median_tok_s": statistics.median(
                        row["timings"]["prompt_per_second"] for row in rows),
                    "decode_median_tok_s": statistics.median(
                        row["timings"]["predicted_per_second"] for row in rows),
                    "engine_prefill_median_tok_s": statistics.median(
                        row["engine_prefill_tok_s"] for row in rows if row["slot"] == 0),
                    "engine_decode_median_tok_s": statistics.median(
                        row["engine_decode_tok_s"] for row in rows if row["slot"] == 0),
                    "aggregate_median_generated_tok_s": statistics.median(group_rates),
                    "note": ("requested chunk not honored" if rows[0]["chunk"] !=
                             rows[0]["effective_chunk"] else ""),
                })


def match_key(row):
    # Startup span is an upper bound; diagnostic span_split logs show actual fragmentation.
    return (row["fast"], row["context"], row["effective_chunk"], row["effective_span"], row["scenario"],
            row["repeat"], row["slot"], row["prompt_digest"], row["output_tokens"])


def baseline_coverage(results):
    current = {match_key(r) for c in results if c["status"] == "pass" and
               c.get("config", {}).get("label") != "original" for r in c.get("rows", [])}
    coverage = []
    for case in results:
        if case.get("config", {}).get("label") != "original":
            continue
        rows = case.get("rows", []) if case["status"] == "pass" else []
        matched = sum(match_key(r) in current for r in rows)
        coverage.append({"case": case["key"], "rows": len(rows), "matched": matched,
                         "status": "matched" if matched == len(rows) and matched else "inconclusive"})
    return coverage


def compare_outputs(results):
    # Group only matched precision/chunk/span/prompt/batch geometry. Do not equate exact and lossy
    # fast-prefill, or assume different span shapes must produce bit-identical numerical results.
    reference, mismatches = {}, []
    for case in results:
        if case["status"] != "pass":
            continue
        for row in case.get("rows", []):
            key = match_key(row)
            old = reference.setdefault(key, (case["key"], row["output_digest"]))
            if old[1] != row["output_digest"]:
                mismatches.append({"reference": old[0], "case": case["key"],
                                   "prompt_tokens": row["prompt_tokens"], "scenario": row["scenario"],
                                   "repeat": row["repeat"], "slot": row["slot"]})
    return mismatches


def native_checks(args, directory):
    base = {"NINFER_MISTRAL5_ARTIFACT": "/models/" + args.model.name,
            "NINFER_MISTRAL5_DEVICES": args.devices}
    tests = [
        ("host-and-transport", r"ninfer_(cli_options|serve_options|multi_gpu|mistral5_attention_placement|mistral5_kernels)_test", {}),
        ("distributed-exact", NATIVE_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                            "NINFER_MISTRAL5_TEST_EXPERT_P2P": "1",
                                            "NINFER_MISTRAL5_TEST_FORCE_PEER": "1"}),
        ("distributed-fast", NATIVE_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                           "NINFER_MISTRAL5_TEST_FAST_PREFILL": "1",
                                           "NINFER_MISTRAL5_TEST_EXPERT_P2P": "1",
                                           "NINFER_MISTRAL5_TEST_FORCE_PEER": "1"}),
        ("fast-wide-4096", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                      "NINFER_MISTRAL5_TEST_FAST_PREFILL": "1",
                                      "NINFER_MISTRAL5_TEST_CHUNK": "4096",
                                      "NINFER_MISTRAL5_TEST_WIDE": "1",
                                      "NINFER_MISTRAL5_TEST_TRANSPORT": "peer-read"}),
        ("distributed-mtp", NATIVE_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                         "NINFER_MISTRAL5_TEST_MTP": "1"}),
        ("distributed-fast-mtp", NATIVE_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                             "NINFER_MISTRAL5_TEST_MTP": "1",
                                             "NINFER_MISTRAL5_TEST_FAST_PREFILL": "1"}),
        ("low-routes", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                    "NINFER_MISTRAL5_TEST_EXPERTS_PER_TOKEN": "1"}),
        ("direct-gather", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                      "NINFER_MISTRAL5_MOE_RESULT": "direct-gather",
                                      "NINFER_MISTRAL5_TEST_WIDE": "1"}),
        ("direct-gather-engine", NATIVE_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                               "NINFER_MISTRAL5_MOE_RESULT": "direct-gather",
                                               "NINFER_MISTRAL5_TEST_EXPERT_P2P": "1"}),
        ("rollback", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                 "NINFER_MISTRAL5_TEST_MTP": "1"}),
        ("wide-vmm", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                  "NINFER_MISTRAL5_TEST_WIDE": "1",
                                  "NINFER_MISTRAL5_TEST_TRANSPORT": "peer-read"}),
        ("fixed-cache", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                                      "NINFER_MISTRAL5_TEST_FIXED_CACHE": "1"}),
    ]
    tests.append(("separate-mixed-peer", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                        "NINFER_MISTRAL5_MIXER_STREAM": "separate",
                        "NINFER_MISTRAL5_MOE_INPUT": "read",
                        "NINFER_MISTRAL5_TEST_WIDE": "1"}))
    if not args.quick:
        for precision in args.precisions:
            env = {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                   "NINFER_MISTRAL5_LONG_CONTEXT": "1",
                   "NINFER_MISTRAL5_TEST_CHUNK": str(args.full_chunk),
                   "NINFER_MISTRAL5_TEST_TRANSPORT": args.full_transport,
                   "NINFER_MISTRAL5_MIXER_PLACEMENT": args.full_placement,
                   "NINFER_MISTRAL5_MIXER_STREAM": args.full_mixer_stream,
                   "NINFER_MISTRAL5_MOE_INPUT": args.full_moe_input,
                   "NINFER_MISTRAL5_MOE_RESULT": args.full_moe_result,
                   "NINFER_MISTRAL5_HOLDER_WORD_CACHE": args.full_holder_cache}
            if precision == "fast":
                env["NINFER_MISTRAL5_TEST_FAST_PREFILL"] = "1"
            tests.append(("two-live-full-slots-" + precision, SLOTS_TEST, env))
    results = []
    for name, regex, environment in tests:
        confirm_idle(args)
        case_dir = directory / ("native-" + name)
        case_dir.mkdir()
        cmd = docker_options(args, case_dir)
        for key, value in (base | environment).items():
            cmd += ["-e", f"{key}={value}"]
        cmd += [args.test_image, "ctest", "--test-dir", "/qualification-build", "--no-tests=error",
                "-V", "-R", f"^({regex})$"]
        (case_dir / "command.json").write_text(json.dumps(cmd, indent=2))
        try:
            with (case_dir / "ctest.log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            content = (case_dir / "ctest.log").read_text()
            ok = result.returncode == 0 and not re.search(r"\*\*\*Skipped|Not Run|SKIP:", content)
            results.append({"name": name, "pass": ok, "exit": result.returncode})
        finally:
            delete_own_container(case_dir / "container-id")
    return results


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="host path to .ninfer artifact")
    parser.add_argument("--image", default="ninfer:mistral5-v4-sm86-cu129")
    parser.add_argument("--baseline-image", help="optional original or v2 image for matched controls")
    parser.add_argument("--baseline-modes", nargs="+", choices=MODES, default=("heads",))
    parser.add_argument("--baseline-precisions", nargs="+", choices=("exact", "fast"),
                        default=("exact", "fast"))
    parser.add_argument("--test-image", default="ninfer:mistral5-v4-qualification-sm86-cu129")
    parser.add_argument("--out", type=Path, default=Path("mistral5-qualify-" + time.strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--devices", default="0,1,2,3,4")
    parser.add_argument("--memory-limit", default=MEMORY_LIMIT)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--precisions", nargs="+", choices=("exact", "fast"), default=("exact", "fast"))
    parser.add_argument("--chunks", nargs="+", type=int, default=CHUNKS)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--common-context", type=int, default=131072,
                        help="matched context for all performance comparisons")
    parser.add_argument("--full-chunk", type=int, default=4096,
                        help="candidate chunk for full-context and transport comparisons")
    parser.add_argument("--full-placement", choices=("balanced", "compact"), default="balanced")
    parser.add_argument("--full-mixer-stream", choices=("default", "separate"), default="default")
    parser.add_argument("--full-moe-input", choices=("write", "read"), default="write")
    parser.add_argument("--full-moe-result", choices=("copy", "direct-gather"), default="copy")
    parser.add_argument("--full-holder-cache", choices=("auto", "off"), default="auto")
    parser.add_argument("--full-transport", choices=("auto", "host", "peer-read", "peer-write"),
                        default="auto")
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument("--vision-image", type=Path, help="local PNG or JPEG; default: generated two-color PNG")
    parser.add_argument("--soak-rounds", type=int, default=20)
    parser.add_argument("--profile", action="store_true", help="run a separate instrumented prefill")
    parser.add_argument("--min-prefill", type=float, default=1000,
                        help="full-capacity single-request target for 20k/65k prompts")
    parser.add_argument("--min-decode", type=float, default=60)
    parser.add_argument("--quick", action="store_true", help="omit full-context and forced transport controls")
    parser.add_argument("--matrix-only", action="store_true", help="only run matched performance matrix")
    parser.add_argument("--reverse-order", action="store_true", help="reverse matrix launch order")
    parser.add_argument("--no-native", action="store_true", help="HTTP only; report native qualification skipped")
    parser.add_argument("--dry-run", action="store_true", help="print plan without launching Docker")
    args = parser.parse_args()
    require(not args.matrix_only or (args.quick and args.no_native and not args.profile),
            "--matrix-only requires --quick --no-native and no --profile")
    args.model = args.model.resolve()
    require(args.reps > 0 and args.output > 1 and args.soak_rounds >= 0 and args.telemetry_interval > 0,
            "invalid repetition/output/telemetry settings")
    require(all(n > 0 for n in list(args.sizes) + list(args.chunks)), "sizes/chunks must be positive")
    require(max(args.sizes) + args.output <= args.common_context <= TOKEN_CONTEXT,
            "common context does not contain all prompt and output lengths")
    require(args.full_chunk > 0 and args.startup_timeout > 0, "invalid chunk/timeout")
    require(args.min_prefill >= 0 and args.min_decode >= 0, "performance thresholds must be nonnegative")
    require(all(len(set(values)) == len(values) for values in
                (args.sizes, args.chunks, args.modes, args.precisions)), "duplicate matrix entries")
    require(args.devices == "0,1,2,3,4", "this qualification recipe expects five ordered GPUs 0,1,2,3,4")
    return args


def main():
    args = parse()
    candidates = list(matrix(args))
    if args.reverse_order:
        candidates.reverse()
    if args.dry_run:
        print("Performance matrix only (qualification/native/profile calls excluded from dry-run):")
        for case in candidates:
            print(case.key, json.dumps(server_args(args, case)))
        return 0
    require(args.model.is_file(), f"model does not exist: {args.model}")
    require("," not in str(args.model.parent), "model directory contains a comma")
    if args.vision_image:
        args.vision_image = args.vision_image.resolve()
        require(args.vision_image.is_file() and args.vision_image.suffix.lower() in (".png", ".jpg", ".jpeg"),
                "vision image must be a local PNG or JPEG")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.vision_image is None:
        args.vision_image = fixture_image(args.out / "vision-fixture.png")
    (args.out / "gpu-inventory.txt").write_text(confirm_idle(args))
    (args.out / "plan.json").write_text(json.dumps([asdict(case) for case in candidates], indent=2))
    results = []

    def run(case, scenario):
        directory = args.out / case.key
        directory.mkdir()
        result = {"key": case.key, "config": asdict(case), "status": "failed"}
        print("RUN", case.key, flush=True)
        try:
            # Check all GPUs again before every test container. Never compete with a newly
            # launched production service during a long test matrix.
            confirm_idle(args)
            with serve(args, case, directory) as (url, cid, chunk, span, load):
                result.update(effective_chunk=chunk, effective_span=span, initial_load=load)
                startup = (directory / "startup.log").read_text()
                result["actual_compact"] = "compact mixer placement accepted" in startup
                result["decoded_span_cache_ranks"] = len(re.findall(r"rank \d+ decoded span cache", startup))
                with Telemetry(url, cid, directory, args.telemetry_interval) as telemetry:
                    if scenario == "matrix":
                        result["rows"] = rows_for(case, chunk, span, args, url)
                        result["vision"] = image_check(url, args.vision_image)
                    elif scenario == "profile":
                        result["profile_request"] = completion(url, prompt(20480, 17), 32)
                        profile_log = logs(cid)
                        dropped = re.findall(r"mistral5-profile span [^\n]*dropped=(\d+)", profile_log)
                        require(dropped and all(int(n) == 0 for n in dropped),
                                "no complete profiling spans, or CUDA timing samples dropped")
                        result["profile_spans"] = len(dropped)
                        result["profile_actual_splits"] = profile_log.count("mistral5-profile span_split")
                        result["profile_host_steps"] = profile_log.count("mistral5-profile host_step")
                    else:
                        if scenario == "full":
                            result["rows"] = rows_for(case, chunk, span, args, url)
                        result["checks"] = safety_checks(args, url, scenario == "full")
                result["peak_sampled_running"] = telemetry.peak_running
                result["peak_sampled_kv"] = telemetry.peak_kv
                if scenario == "full":
                    # Earlier short request pairs could also produce peak_running=2.
                    # Restrict the evidence to samples taken during the full-length pair.
                    full_window = result["checks"]["full_context"]
                    full_samples = []
                    for line in (directory / "telemetry.jsonl").read_text().splitlines():
                        sample = json.loads(line)
                        if (full_window["started"] <= sample["time"] <= full_window["finished"]
                                and "load" in sample):
                            full_samples.append(sample["load"])
                    running = max((x["requests"]["running"] for x in full_samples), default=0)
                    kv = max((x["occupancy"]["device_main_kv_tokens"] for x in full_samples),
                             default=0)
                    full_window.update(peak_sampled_running=running, peak_sampled_kv=kv)
                    require(running == 2, "did not observe two concurrent running full-length requests")
                result["final_load"] = api(url, "/v1/load")
                result["status"] = "pass"
        except Exception as error:
            result["error"] = str(error)
            print("FAIL", case.key, error, flush=True)
        results.append(result)
        write_summary(args.out, results)

    for case in candidates:
        run(case, "matrix")
    # Full-context capacity is qualified independently of the shorter matched benchmark.
    # With --quick the correctness checks still use a common-context server.
    for precision in (() if args.matrix_only else args.precisions):
        fast = precision == "fast"
        full_config = dict(transport=args.full_transport, placement=args.full_placement,
                           mixer_stream=args.full_mixer_stream, moe_input=args.full_moe_input,
                           moe_result=args.full_moe_result, holder_cache=args.full_holder_cache)
        run(Case(args.image, "qualification", "balanced", fast, args.full_chunk,
                 args.common_context if args.quick else TOKEN_CONTEXT, **full_config),
            "short" if args.quick else "full")
        if args.profile:
            run(Case(args.image, "diagnostic", "balanced", fast, args.full_chunk,
                     args.common_context, profile=True, **full_config), "profile")
    mismatches = compare_outputs(results)
    (args.out / "matched-output-mismatches.json").write_text(json.dumps(mismatches, indent=2))
    coverage = baseline_coverage(results)
    (args.out / "baseline-coverage.json").write_text(json.dumps(coverage, indent=2))
    baseline_inconclusive = bool(args.baseline_image) and (
        not coverage or any(c["status"] == "inconclusive" for c in coverage))
    if baseline_inconclusive:
        print("INCONCLUSIVE: no fully matched baseline geometry for at least one requested case")
    targets = []
    if not args.quick:
        for qualification in (c for c in results if c["config"]["label"] == "qualification"):
            precision = "fast" if qualification["config"]["fast"] else "exact"
            for size in (20480, 65536):
                rows = [r for r in qualification.get("rows", [])
                        if r["scenario"] == "single" and r["prompt_tokens"] == size]
                if not rows:
                    targets.append({"precision": precision, "prompt_tokens": size,
                                    "pass": False, "reason": "not measured"})
                    continue
                prefill = statistics.median(r["timings"]["prompt_per_second"] for r in rows)
                decode = statistics.median(r["timings"]["predicted_per_second"] for r in rows)
                targets.append({"precision": precision, "prompt_tokens": size,
                                "prefill_median_tok_s": prefill, "decode_median_tok_s": decode,
                                "pass": prefill >= args.min_prefill and decode >= args.min_decode})
    (args.out / "performance-targets.json").write_text(json.dumps(targets, indent=2))
    if args.no_native:
        native = [{"status": "skipped by request"}]
    else:
        confirm_idle(args)
        native = native_checks(args, args.out)
    (args.out / "native-results.json").write_text(json.dumps(native, indent=2))
    # Skipped native tests are explicit, never silently reported as qualified.
    print(f"Results: {args.out}")
    print("Vision fixture:", args.vision_image)
    return int(any(case["status"] != "pass" for case in results) or bool(mismatches) or
               baseline_inconclusive or
               any(result.get("pass") is False for result in native) or
               any(not target["pass"] for target in targets))


if __name__ == "__main__":
    raise SystemExit(main())
