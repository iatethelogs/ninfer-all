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
import math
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


MODES = ("layers", "balanced", "heads")
SIZES = (512, 20480, 65536)
CHUNKS = (4096, 8192, 16384)
TOKEN_CONTEXT = 524288
LATENCY_SIZES = (20480, 65536, 204800)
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
    placement: str = 'auto'
    mixer_stream: str = 'default'
    holder_cache: str = 'auto'
    moe_input: str = 'write'
    moe_result: str = 'copy'
    moe_dispatch: str = 'serial'
    prefill_stall_budget_ms: str | None = None
    decode_rounds_per_prefill: int | None = None

    @property
    def key(self):
        key = f"{self.label}-{self.mode}-{'fast' if self.fast else 'exact'}-{self.chunk}-{self.context}-{self.transport}"
        options = [
            "profile" if self.profile else "",
            self.placement + "-placement" if self.placement != "auto" else "",
            "separate" if self.mixer_stream == "separate" else "",
            "no-word-cache" if self.holder_cache == "off" else "",
            "moe-pull" if self.moe_input == "read" else "",
            self.moe_result if self.moe_result != "copy" else "",
            "parallel-dispatch" if self.moe_dispatch == "parallel" else "",
            f"stall{self.prefill_stall_budget_ms}" if self.prefill_stall_budget_ms is not None else "",
            f"decode{self.decode_rounds_per_prefill}" if self.decode_rounds_per_prefill is not None else "",
        ]
        return "-".join([key, *(option for option in options if option)])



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


def completion_body(ids, output, cache, stream):
    return {
        "prompt": ids, "temperature": 0, "seed": 1, "n_predict": output,
        "ignore_eos": True, "cache_prompt": cache, "return_tokens": True,
        "stream": stream,
        "response_fields": ["stop", "tokens", "tokens_predicted", "tokens_evaluated", "tokens_cached",
                            "truncated", "stop_type", "timings", "id_slot", "session_digest"],
        **({"timings_per_token": True} if stream else {}),
    }


def completion_row(response, ids, output, cache, wall):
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
        "timings": response["timings"], "server_slot": response.get("id_slot"),
        "session_digest": response.get("session_digest"),
    }


def completion(url, ids, output=32, cache=False):
    started = time.monotonic()
    response = api(url, "/completion", completion_body(ids, output, cache, False))
    return completion_row(response, ids, output, cache, time.monotonic() - started)


def sse_events(response):
    # Parse complete SSE events (not TCP chunks); HTTP chunk boundaries can be arbitrary.
    # An event timestamp is taken at the client upon reception of its delimiter.
    lines = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line:
            if lines:
                yield time.monotonic(), json.loads(b"\n".join(lines))
                lines.clear()
        elif line.startswith(b"data:"):
            lines.append(line[5:].lstrip(b" "))
    require(not lines, "SSE ended mid-event")


def gap_stats(samples):
    if not samples:
        return {"p95_ms": None, "max_ms": None, "samples": 0}
    ordered = sorted(samples)
    return {"p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "max_ms": ordered[-1], "samples": len(ordered)}


def stream_completion(url, ids, output=32, cache=False, on_first=None):
    body = completion_body(ids, output, cache, True)
    request = urllib.request.Request(url + "/completion",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    started = time.monotonic()
    terminal = None
    visible, token_counts, engine_timestamps = [], [], []
    try:
        with urllib.request.urlopen(request, timeout=14400) as response:
            for now, event in sse_events(response):
                require("error" not in event, f"SSE error: {event.get('error')}")
                require(terminal is None, "SSE contains events after terminal response")
                if event.get("stop"):
                    terminal = event
                    continue
                # Progress, empty content, final accounting and headers are not output.
                if event.get("content"):
                    count = event.get("tokens_predicted")
                    visible.append(now)
                    token_counts.append(count if isinstance(count, int) else 0)
                    engine_timestamps.append(event.get("timings", {}).get("predicted_ms"))
                    if len(visible) == 1 and on_first is not None:
                        on_first()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} /completion: {error.read().decode()[:2000]}") from error
    require(terminal is not None, "SSE missing terminal response")
    finished = time.monotonic()
    result = completion_row(terminal, ids, output, cache, finished - started)
    result.update(stream_started_s=started, stream_finished_s=finished)
    gaps = [(b - a) * 1000 for a, b in zip(visible, visible[1:])]
    # UTF-8/stop filtering may suppress some tokens or merge several into one delta.
    # Never infer invisible inter-token delays or count terminal EOS as an output.
    covered = (token_counts == list(range(1, output + 1)))
    engine_gaps = [b - a for a, b in zip(engine_timestamps, engine_timestamps[1:])
                   if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b >= a]
    result.update(sse_visible_ttft_ms=(visible[0] - started) * 1000 if visible else None,
                  sse_visible_events=len(visible), sse_token_counts=token_counts,
                  sse_per_token_coverage=covered, sse_gap_ms=gaps,
                  sse_gap=gap_stats(gaps),
                  engine_visible_gap_ms=engine_gaps, engine_visible_gap=gap_stats(engine_gaps))
    return result


def concurrent(url, prompts, output, cache=False, stream=False):
    gate = threading.Barrier(len(prompts))

    def run(ids):
        gate.wait()
        request = stream_completion if stream else completion
        return request(url, ids, output, cache)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        jobs = [pool.submit(run, ids) for ids in prompts]
        rows = [job.result() for job in jobs]
    return rows, time.monotonic() - start


def staggered_concurrent(url, prompts, output, cache=False):
    """Submit B only when A actually emits visible text, not at a fixed delay."""
    require(len(prompts) == 2, "staggered scenario needs two clients")
    ready, first_visible = threading.Event(), threading.Event()

    def mark():
        first_visible.set()
        ready.set()

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(stream_completion, url, prompts[0], output, cache, mark)
        first.add_done_callback(lambda _: ready.set())
        require(ready.wait(timeout=14400), "first client emitted no output before deadline")
        if not first_visible.is_set():
            first.result()  # propagate any HTTP or generation failure
            raise RuntimeError("first client finished without visible output")
        second = pool.submit(stream_completion, url, prompts[1], output, cache)
        rows = [first.result(), second.result()]
    require(rows[1]["stream_started_s"] < rows[0]["stream_finished_s"],
            "first client finished before the second began; no staggered overlap")
    return rows, time.monotonic() - start


def annotate_mixed_phase(rows, samples):
    """A same-time submission is not evidence that prefill and decode overlapped."""
    mixed_times = sorted(s["time"] for s in samples if "load" in s and
                         s["load"]["requests"].get("prefilling", 0) > 0 and
                         s["load"]["requests"].get("decode_ready", 0) > 0)
    for row in rows:
        if row["scenario"] not in ("parallel", "staggered"):
            continue
        if "group_started_unix" not in row:
            continue
        start, end = row["group_started_unix"], row["group_finished_unix"]
        observed = sum(start <= timestamp <= end for timestamp in mixed_times)
        row["mixed_phase_samples"] = observed
        row["mixed_phase_proven"] = bool(observed or row.get("paced_prefill_steps", 0) > 0)


def effective_chunk(log):
    matches = CHUNK_LOG.findall(log)
    if not matches:
        raise RuntimeError("actual Mistral 5 prompt chunk missing from startup log")
    _, chunk, span = matches[-1]
    return int(chunk), int(span or chunk)


def docker_options(args, case_dir):
    model = args.model
    options = ["docker", "run", "--pull=never", "--cidfile", str(case_dir / "container-id"),
               "--gpus", "all", "--memory=" + args.memory_limit, "--memory-swap=" + args.memory_limit,
               "--ulimit", "memlock=-1", "--mount",
               f"type=bind,source={model.parent},target=/models,readonly"]
    cache = getattr(args, "cache_dir", None)
    if cache is not None:
        options += ["--mount", f"type=bind,source={cache},target=/cache",
                    "-e", "NINFER_DEVICE_PROFILES=/cache/device-profiles.json"]
    return options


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
    if case.prefill_stall_budget_ms is not None:
        flags += ["--prefill-stall-budget-ms", case.prefill_stall_budget_ms]
    if case.decode_rounds_per_prefill is not None:
        flags += ["--decode-rounds-per-prefill", str(case.decode_rounds_per_prefill)]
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
    if case.placement != "auto":
        cmd += ["-e", f"NINFER_MISTRAL5_MIXER_PLACEMENT={case.placement}"]
    if case.mixer_stream == "separate":
        cmd += ["-e", "NINFER_MISTRAL5_MIXER_STREAM=separate"]
    if case.holder_cache == "off":
        cmd += ["-e", "NINFER_MISTRAL5_HOLDER_WORD_CACHE=off"]
    if case.moe_input == "read":
        cmd += ["-e", "NINFER_MISTRAL5_MOE_INPUT=read"]
    if case.moe_result != "copy":
        cmd += ["-e", f"NINFER_MISTRAL5_MOE_RESULT={case.moe_result}"]
    if case.moe_dispatch == "parallel":
        cmd += ["-e", "NINFER_MISTRAL5_MOE_DISPATCH=parallel"]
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
        started = time.monotonic()
        deadline = started + args.startup_timeout
        next_progress = started
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_progress:
                print(f"  STARTUP {case.key}: {now - started:.0f}s elapsed (loading/calibration)", flush=True)
                next_progress = now + 30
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
        if case.moe_result != "copy" and case.transport == "auto":
            views = re.findall(r"MoE direct-gather verified peers (\d+)/(\d+)", initial)
            direct = views[-1] if views else None
            require(direct and int(direct[0]) > 0, "direct-result case did not verify any peer views")
            if direct[0] != direct[1]:
                print(f"  WARNING: only {direct[0]}/{direct[1]} peer result views verified", flush=True)
            if case.moe_result == "direct-combine":
                require("MoE direct-combine enabled (wide calls)" in initial,
                        "direct-combine was requested but not enabled")
        if case.moe_dispatch == "parallel" and case.mode != "heads":
            require("MoE parallel dispatch enabled (wide eager prompts)" in initial,
                    "parallel dispatch was requested but not enabled")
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
        self.thread.join()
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
PACE_METRICS = {
    "ninfer:paced_prefill_steps_total": "paced_prefill_steps",
    "ninfer:paced_prefill_deferred_tokens_total": "paced_prefill_deferred_tokens",
}


def phase_metrics(url):
    values = {}
    for line in api(url, "/metrics", raw=True, timeout=10).splitlines():
        fields = line.split()
        if len(fields) >= 2 and (fields[0] in PHASE_METRICS or fields[0] in PACE_METRICS):
            values[fields[0]] = float(fields[1])
    require(all(key in values for key in PHASE_METRICS), "missing phase counters")
    return values


def phase_delta(before, after):
    prefill, prompt_s, decoded, decode_s = (after[key] - before[key] for key in PHASE_METRICS)
    require(min(prefill, prompt_s, decoded, decode_s) >= 0, "phase counter reset")
    require(not prefill or prompt_s > 0, "prefill counter advanced without execution time")
    require(not decoded or decode_s > 0, "decode counter advanced without execution time")
    result = {"engine_prefill_tokens": prefill, "engine_prefill_seconds": prompt_s,
              "engine_decode_tokens": decoded, "engine_decode_seconds": decode_s,
              "engine_prefill_tok_s": prefill / prompt_s if prompt_s else 0,
              "engine_decode_tok_s": decoded / decode_s if decode_s else 0}
    for metric, field in PACE_METRICS.items():
        if metric in before and metric in after:
            delta = after[metric] - before[metric]
            require(delta >= 0, "paced-prefill counter reset")
            result[field] = delta
    return result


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


@contextmanager
def stage_progress(name, seconds=30):
    """Report elapsed time for long operations without polling or altering inference."""
    started = time.monotonic()
    stop = threading.Event()
    def report():
        while not stop.wait(seconds):
            print(f"  {name}: {time.monotonic() - started:.0f}s elapsed", flush=True)
    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def rows_for(case, chunk, span, args, url, on_rows=None):
    rows = []
    # Matching warmup keeps cold model/kernel loading out of measured samples.
    print("  WARMUP", flush=True)
    warm_before = phase_metrics(url)
    completion(url, prompt(512, 123), 16)
    # Terminal publication and metric snapshots are distinct. Wait for warmup
    # accounting before taking the first measured baseline.
    wait_phase_metrics(url, warm_before, 512, 16, 1)
    for size, repeat in itertools.product(args.sizes, range(args.reps)):
        a, b = prompt(size, 17 + repeat), prompt(size, 91 + repeat)

        def record(label, results, total, phases):
            batch = []
            for slot, result in enumerate(results):
                batch.append({**asdict(case), "effective_chunk": chunk, "effective_span": span,
                              "scenario": label, "repeat": repeat,
                              "group_wall_seconds": total, **phases, **result, "slot": slot})
            rows.extend(batch)
            if on_rows:
                on_rows(rows)
            print("  RESULT", label, size, "tokens", f"{repeat + 1}/{args.reps}",
                  "prefill/decode tok/s:",
                  ", ".join(f"{r['timings']['prompt_per_second']:.1f}/"
                            f"{r['timings']['predicted_per_second']:.1f}" for r in results),
                  flush=True)
            if label in ("parallel", "staggered"):
                stats = gap_stats([g for r in results for g in r["sse_gap_ms"]])
                print("    SSE output pauses (ms):", stats, flush=True)

        middle = phase_metrics(url)
        if not getattr(args, "latency_only", False):
            print(f"  SINGLE {size} tokens, repetition {repeat + 1}/{args.reps}", flush=True)
            before = middle
            with stage_progress(f"SINGLE {size}"):
                single = completion(url, a, args.output)
            middle = wait_phase_metrics(url, before, size, args.output, 1)
            record("single", [single], single["wall_seconds"], phase_delta(before, middle))
        if not getattr(args, "single_only", False):
            staggered = getattr(args, "staggered", False)
            label = "staggered" if staggered else "parallel"
            print(f"  {label.upper()} {size} tokens/client (streaming), repetition {repeat + 1}/{args.reps}",
                  flush=True)
            started = time.time()
            with stage_progress(f"{label.upper()} {size}"):
                if staggered:
                    pair, wall = staggered_concurrent(url, (a, b), args.output)
                else:
                    pair, wall = concurrent(url, (a, b), args.output, stream=True)
            finished = time.time()
            after = wait_phase_metrics(url, middle, 2 * size, args.output, 2)
            phases = phase_delta(middle, after)
            phases.update(group_started_unix=started, group_finished_unix=finished)
            record(label, pair, wall, phases)
            if getattr(args, "latency_only", False):
                require(all(r["sse_gap"]["samples"] for r in pair),
                        "no visible inter-output pause samples for at least one client")
    return rows


def safety_checks(args, url, full):
    print("  ISOLATION / PREFIX CACHE", flush=True)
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
    for index in range(args.soak_rounds):
        print(f"  SOAK {index+1}/{args.soak_rounds}", flush=True)
        soak, _ = concurrent(url, (a, b), 32)
        require([r["tokens"] for r in soak] == [r["tokens"] for r in pair],
                "soak run changed greedy token IDs")
    checks["soak_rounds"] = args.soak_rounds
    if full:
        # Use cold requests; do not retain the 1M-token synthetic workload in host cache after it
        # completes. The slots C++ test additionally retains both sequences through batched decode.
        print("  FULL CONTEXT: 2 × (524272 prompt + 16 output)", flush=True)
        inputs = (prompt(TOKEN_CONTEXT - 16, 81), prompt(TOKEN_CONTEXT - 16, 443))
        started = time.time()
        with stage_progress("FULL CONTEXT"):
            pair, wall = concurrent(url, inputs, 16)
        checks["full_context"] = {"started": started, "finished": time.time(),
                                  "prompt_lengths": [r["prompt_tokens"] for r in pair],
                                  "output_lengths": [r["output_tokens"] for r in pair],
                                  "wall_seconds": wall}
    return checks


def selected_config(args):
    return dict(transport=getattr(args, "full_transport", "auto"),
                placement=getattr(args, "full_placement", "auto"),
                mixer_stream=getattr(args, "full_mixer_stream", "default"),
                moe_input=getattr(args, "full_moe_input", "write"),
                moe_result=getattr(args, "full_moe_result", "copy"),
                moe_dispatch=getattr(args, "full_moe_dispatch", "serial"),
                holder_cache=getattr(args, "full_holder_cache", "auto"),
                prefill_stall_budget_ms=getattr(args, "prefill_stall_budget_ms", None),
                decode_rounds_per_prefill=getattr(args, "decode_rounds_per_prefill", None))


def matrix(args):
    focused = getattr(args, "focused", False)
    scheduler = dict(prefill_stall_budget_ms=getattr(args, "prefill_stall_budget_ms", None),
                     decode_rounds_per_prefill=getattr(args, "decode_rounds_per_prefill", None))
    for mode, fast, chunk in itertools.product(args.modes, args.precisions, args.chunks):
        config = selected_config(args) if focused else scheduler.copy()
        if focused and mode == "heads":
            # Heads is the legacy sharded-attention control without distributed mixer views.
            config.update(placement="auto", mixer_stream="default", holder_cache="auto",
                          moe_input="write", moe_result="copy", moe_dispatch="serial")
        yield Case(args.image, "v5", mode, fast == "fast", chunk, args.common_context, **config)
        result_mode = getattr(args, "full_moe_result", "copy")
        if not focused and args.quick and mode != "heads" and result_mode != "copy":
            yield Case(args.image, "v5", mode, fast == "fast", chunk, args.common_context,
                       moe_result=result_mode, **scheduler)
        if (args.baseline_image and mode in getattr(args, "baseline_modes", ("heads",))
                and fast in getattr(args, "baseline_precisions", ("exact", "fast"))):
            # Baseline binaries may not understand V5 scheduler or peer-combine options.
            yield Case(args.baseline_image, "original", mode, fast == "fast", chunk, args.common_context,
                       moe_result="copy" if mode == "heads" else getattr(args, "baseline_moe_result", "copy"))
    # Separate transport controls with otherwise identical settings.
    if not args.quick and not focused:
        mode = getattr(args, "full_mode", "layers")
        for precision in args.precisions:
            fast = precision == "fast"
            for route in ("host", "peer-read", "peer-write"):
                yield Case(args.image, "v5", mode, fast, args.full_chunk, args.common_context, route, **scheduler)
            for option in (dict(placement="balanced" if mode == "layers" else "compact"),
                           dict(mixer_stream="separate"),
                           dict(moe_input="read"), dict(holder_cache="off"),
                           dict(moe_result="direct-gather"), dict(moe_result="direct-combine"),
                           dict(moe_dispatch="parallel"),
                           dict(placement="compact", mixer_stream="separate", moe_input="read")):
                yield Case(args.image, "v5", mode, fast, args.full_chunk, args.common_context,
                           **option, **scheduler)


def write_summary(directory, cases):
    tmp = directory / "report.json.tmp"
    tmp.write_text(json.dumps(cases, indent=2))
    tmp.replace(directory / "report.json")
    columns = ["key", "status", "effective_chunk", "effective_span", "scenario", "prompt_tokens",
               "prefill_median_tok_s", "decode_median_tok_s", "engine_prefill_median_tok_s",
               "engine_decode_median_tok_s", "aggregate_median_generated_tok_s",
               "sse_gap_p95_ms", "sse_gap_max_ms", "sse_worst_request_p95_ms", "sse_gap_samples",
               "sse_complete_token_coverage", "engine_visible_gap_p95_ms",
               "engine_visible_gap_max_ms", "sse_ttft_median_ms", "mixed_phase_proven",
               "paced_prefill_steps", "paced_prefill_deferred_tokens", "note"]
    csv_tmp = directory / "summary.csv.tmp"
    with csv_tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            if not case.get("rows"):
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
                gap = gap_stats([g for r in rows for g in r.get("sse_gap_ms", [])])
                engine_gap = gap_stats([g for r in rows for g in r.get("engine_visible_gap_ms", [])])
                ttft = [r["sse_visible_ttft_ms"] for r in rows
                        if r.get("sse_visible_ttft_ms") is not None]
                request_p95 = [r["sse_gap"]["p95_ms"] for r in rows
                               if r.get("sse_gap", {}).get("p95_ms") is not None]
                writer.writerow({
                    "key": case["key"], "status": case["status"], "scenario": scenario,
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
                    "sse_gap_p95_ms": gap["p95_ms"], "sse_gap_max_ms": gap["max_ms"],
                    "sse_worst_request_p95_ms": max(request_p95) if request_p95 else None,
                    "sse_gap_samples": gap["samples"] if scenario in ("parallel", "staggered") else None,
                    "sse_complete_token_coverage": (all(r.get("sse_per_token_coverage", False)
                                                        for r in rows) if scenario in ("parallel", "staggered") else None),
                    "engine_visible_gap_p95_ms": engine_gap["p95_ms"],
                    "engine_visible_gap_max_ms": engine_gap["max_ms"],
                    "sse_ttft_median_ms": statistics.median(ttft) if ttft else None,
                    "mixed_phase_proven": (all(r.get("mixed_phase_proven", False) for r in rows)
                                           if any("mixed_phase_proven" in r for r in rows) else None),
                    "paced_prefill_steps": (sum(r.get("paced_prefill_steps", 0) for r in rows if r["slot"] == 0)
                                             if any("paced_prefill_steps" in r for r in rows) else None),
                    "paced_prefill_deferred_tokens": (sum(r.get("paced_prefill_deferred_tokens", 0) for r in rows if r["slot"] == 0)
                                                        if any("paced_prefill_deferred_tokens" in r for r in rows) else None),
                    "note": "; ".join(x for x in [
                        "requested chunk not honored" if rows[0]["chunk"] != rows[0]["effective_chunk"] else "",
                        "compact placement fallback" if case.get("compact_status") == "fell back"
                            or (case.get("config", {}).get("placement") == "compact"
                                and case.get("actual_compact") is False) else "",
                        case.get("error", "")] if x),
                })

    csv_tmp.replace(directory / "summary.csv")
    # Keep one row per logical client as well as the pooled scenario summary.
    # This makes TTFT and the slower client's tail visible without opening JSON.
    request_fields = ["key", "status", "scenario", "repeat", "client", "server_slot",
                      "prompt_tokens", "output_tokens", "effective_chunk", "effective_span",
                      "prefill_tok_s", "decode_tok_s", "wall_seconds", "engine_ttft_ms", "visible_ttft_ms",
                      "gap_p95_ms", "gap_max_ms", "gap_samples", "every_token_visible",
                      "engine_visible_gap_p95_ms", "engine_visible_gap_max_ms"]
    requests_tmp = directory / "requests.csv.tmp"
    with requests_tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=request_fields)
        writer.writeheader()
        for case in cases:
            for row in case.get("rows", []):
                gap = row.get("sse_gap", {})
                engine_gap = row.get("engine_visible_gap", {})
                writer.writerow(dict(
                    key=case["key"], status=case["status"], scenario=row["scenario"],
                    repeat=row["repeat"], client=row["slot"], server_slot=row.get("server_slot"),
                    prompt_tokens=row["prompt_tokens"], output_tokens=row["output_tokens"],
                    effective_chunk=row["effective_chunk"], effective_span=row["effective_span"],
                    prefill_tok_s=row["timings"]["prompt_per_second"],
                    decode_tok_s=row["timings"]["predicted_per_second"],
                    wall_seconds=row.get("wall_seconds"),
                    engine_ttft_ms=row["timings"].get("prompt_ms"),
                    visible_ttft_ms=row.get("sse_visible_ttft_ms"),
                    gap_p95_ms=gap.get("p95_ms"), gap_max_ms=gap.get("max_ms"),
                    gap_samples=gap.get("samples"), every_token_visible=row.get("sse_per_token_coverage"),
                    engine_visible_gap_p95_ms=engine_gap.get("p95_ms"),
                    engine_visible_gap_max_ms=engine_gap.get("max_ms")))
    requests_tmp.replace(directory / "requests.csv")

def match_key(row):
    # Startup span is an upper bound; diagnostic span_split logs show actual fragmentation.
    return (row.get("mode"), row["fast"], row["context"], row["effective_chunk"], row["effective_span"], row["scenario"],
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
        ("host-and-transport", r"ninfer_(cli_options|serve_options|prefill_pacing|multi_gpu|mistral5_attention_placement|mistral5_kernels)_test", {}),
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
    tests.append(("layers-direct-gather", SLOTS_TEST, {
        "NINFER_MISTRAL5_MOE_RESULT": "direct-gather", "NINFER_MISTRAL5_TEST_WIDE": "1"}))
    tests.append(("layers-direct-combine", SLOTS_TEST, {
        "NINFER_MISTRAL5_MOE_RESULT": "direct-combine", "NINFER_MISTRAL5_TEST_WIDE": "1"}))
    tests.append(("layers-parallel-dispatch", SLOTS_TEST, {
        "NINFER_MISTRAL5_MOE_RESULT": "direct-combine", "NINFER_MISTRAL5_TEST_WIDE": "1",
        "NINFER_MISTRAL5_MOE_DISPATCH": "parallel"}))
    tests.append(("layers-mtp", NATIVE_TEST, {
        "NINFER_MISTRAL5_TEST_MTP": "1", "NINFER_MISTRAL5_MOE_RESULT": "direct-combine"}))
    tests.append(("separate-mixed-peer", SLOTS_TEST, {"NINFER_MISTRAL5_TEST_BALANCED": "1",
                        "NINFER_MISTRAL5_MIXER_STREAM": "separate",
                        "NINFER_MISTRAL5_MOE_INPUT": "read",
                        "NINFER_MISTRAL5_TEST_WIDE": "1"}))
    if not args.quick:
        for precision in args.precisions:
            env = {"NINFER_MISTRAL5_LONG_CONTEXT": "1",
                   "NINFER_MISTRAL5_TEST_CHUNK": str(args.full_chunk),
                   "NINFER_MISTRAL5_TEST_TRANSPORT": args.full_transport,
                   "NINFER_MISTRAL5_MIXER_STREAM": args.full_mixer_stream,
                   "NINFER_MISTRAL5_MOE_INPUT": args.full_moe_input,
                   "NINFER_MISTRAL5_MOE_RESULT": args.full_moe_result,
                   "NINFER_MISTRAL5_MOE_DISPATCH": args.full_moe_dispatch,
                   "NINFER_MISTRAL5_HOLDER_WORD_CACHE": args.full_holder_cache}
            if args.full_placement != "auto":
                env["NINFER_MISTRAL5_MIXER_PLACEMENT"] = args.full_placement
            if args.full_mode == "balanced":
                env["NINFER_MISTRAL5_TEST_BALANCED"] = "1"
            if precision == "fast":
                env["NINFER_MISTRAL5_TEST_FAST_PREFILL"] = "1"
            tests.append(("two-live-full-slots-" + precision, SLOTS_TEST, env))
    results = []
    for index, (name, regex, environment) in enumerate(tests, 1):
        print(f"NATIVE {index}/{len(tests)}: {name}", flush=True)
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
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    started = time.monotonic()
                    while True:
                        try:
                            code = process.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            print(f"  NATIVE {name}: {time.monotonic() - started:.0f}s elapsed", flush=True)
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
            content = (case_dir / "ctest.log").read_text()
            ok = code == 0 and not re.search(r"\*\*\*Skipped|Not Run|SKIP:", content)
            results.append({"name": name, "pass": ok, "exit": code})
            (directory / "native-results.json").write_text(json.dumps(results, indent=2))
            print(f"  NATIVE {'PASS' if ok else 'FAIL'} {name}", flush=True)
        finally:
            delete_own_container(case_dir / "container-id")
    return results


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="host path to .ninfer artifact")
    parser.add_argument("--image", default="ninfer:mistral5-v5-sm86-cu129")
    parser.add_argument("--baseline-image", help="optional original or v2 image for matched controls")
    parser.add_argument("--baseline-modes", nargs="+", choices=MODES, default=("heads",))
    parser.add_argument("--baseline-precisions", nargs="+", choices=("exact", "fast"),
                        default=("exact", "fast"))
    parser.add_argument("--test-image", default="ninfer:mistral5-v5-qualification-sm86-cu129")
    parser.add_argument("--baseline-moe-result", choices=("copy", "direct-gather"), default="copy",
                        help="peer result mode supported by the baseline image")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path.home() / ".cache/ninfer/mistral5-qualification",
                        help="persistent writable host directory mounted at /cache for calibration")
    parser.add_argument("--out", type=Path, default=Path("mistral5-qualify-" + time.strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--devices", default="0,1,2,3,4")
    parser.add_argument("--memory-limit", default=MEMORY_LIMIT)
    parser.add_argument("--modes", nargs="+", choices=MODES, help="focused default: layers")
    parser.add_argument("--precisions", nargs="+", choices=("exact", "fast"), help="focused default: exact")
    parser.add_argument("--chunks", nargs="+", type=int, help="focused default: 8192")
    parser.add_argument("--sizes", nargs="+", type=int, help="input token lengths; latency suite defaults to 20k/65k/200k")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--output", type=int, help="generated token count per request (default 128, latency suite 512)")
    parser.add_argument("--common-context", type=int,
                        help="matched context for all performance comparisons")
    parser.add_argument("--full-chunk", type=int, default=4096,
                        help="candidate chunk for full-context and transport comparisons")
    parser.add_argument("--full-mode", choices=("layers", "balanced"), default="layers")
    parser.add_argument("--full-placement", "--placement", choices=("auto", "balanced", "compact"), default="auto",
                        help="auto follows image default; V5 layers prefers compact, balanced forces legacy")
    parser.add_argument("--full-mixer-stream", "--mixer-stream", choices=("default", "separate"), default="default")
    parser.add_argument("--full-moe-input", "--moe-input", choices=("write", "read"), default="write")
    parser.add_argument("--full-moe-result", "--moe-result", choices=("copy", "direct-gather", "direct-combine"), default="copy")
    parser.add_argument("--full-moe-dispatch", "--moe-dispatch", choices=("serial", "parallel"), default="serial")
    parser.add_argument("--full-holder-cache", "--holder-cache", choices=("auto", "off"), default="auto")
    parser.add_argument("--full-transport", "--transport", choices=("auto", "host", "peer-read", "peer-write"),
                        default="auto")
    parser.add_argument("--prefill-stall-budget-ms", help="V5 candidate's mixed prefill/decode budget (0 disables, or round)")
    parser.add_argument("--decode-rounds-per-prefill", type=int,
                        help="override V5 candidate mixed scheduling rounds")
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
    parser.add_argument("--focused", action="store_true",
                        help="only selected matrix settings; no extra controls, qualification, native or vision tests")
    parser.add_argument("--single-only", action="store_true",
                        help="only single prefill/decode rows; implies --focused")
    parser.add_argument("--latency-only", action="store_true",
                        help="only concurrent SSE latency measurements at 20k/65k/200k; implies --focused")
    parser.add_argument("--staggered", action="store_true",
                        help="with --latency-only, launch client B after client A's first visible output")
    parser.add_argument("--full-only", action="store_true",
                        help="full-capacity qualification without the common-context matrix")
    parser.add_argument("--reverse-order", action="store_true", help="reverse matrix launch order")
    parser.add_argument("--no-native", action="store_true", help="HTTP only; report native qualification skipped")
    parser.add_argument("--dry-run", action="store_true", help="print plan without launching Docker")
    args = parser.parse_args(argv)
    require(not (args.single_only and args.latency_only), "--single-only excludes --latency-only")
    require(not args.staggered or args.latency_only, "--staggered requires --latency-only")
    if args.single_only or args.latency_only:
        args.focused = True
    args.sizes = args.sizes or (LATENCY_SIZES if args.latency_only else SIZES)
    args.output = args.output if args.output is not None else (512 if args.latency_only else 128)
    args.common_context = (args.common_context if args.common_context is not None
                           else (TOKEN_CONTEXT if (args.latency_only or args.full_only) else 131072))
    args.modes = args.modes or (("layers",) if args.focused else MODES)
    args.precisions = args.precisions or (("exact",) if args.focused else ("exact", "fast"))
    args.chunks = args.chunks or ((8192,) if args.focused else CHUNKS)
    if args.focused:
        require(not args.profile and not args.full_only, "--focused excludes --profile and --full-only")
        if "heads" in args.modes:
            print("Heads control uses legacy copy/placement; distributed mixer options apply only to layers/balanced.",
                  flush=True)
        args.quick = args.no_native = args.matrix_only = True
    require(not args.full_only or (not args.quick and not args.matrix_only and not args.baseline_image),
            "--full-only excludes --quick, --matrix-only and --baseline-image")
    require(not args.matrix_only or (args.quick and args.no_native and not args.profile),
            "--matrix-only requires --quick --no-native and no --profile")
    args.model = args.model.expanduser().resolve()
    args.cache_dir = args.cache_dir.expanduser().resolve()
    require("," not in str(args.cache_dir), "cache directory contains a comma")
    require(args.reps > 0 and args.output > 0 and args.soak_rounds >= 0 and args.telemetry_interval > 0,
            "invalid repetition/output/telemetry settings")
    require(not args.latency_only or args.output > 1, "latency measurement needs at least two generated tokens")
    require(all(n > 0 for n in list(args.sizes) + list(args.chunks)), "sizes/chunks must be positive")
    require(max(args.sizes) + args.output <= args.common_context <= TOKEN_CONTEXT,
            "common context does not contain all prompt and output lengths")
    require(args.full_chunk > 0 and args.startup_timeout > 0, "invalid chunk/timeout")
    require(args.full_moe_result == "copy" or args.full_transport == "auto",
            "direct result views require --transport auto")
    require(args.baseline_moe_result == "copy" or any(m != "heads" for m in args.baseline_modes),
            "baseline peer result views require layers or balanced baseline")
    budget = args.prefill_stall_budget_ms
    require(budget is None or budget == "round" or
            (budget.isascii() and budget.isdigit() and int(budget) <= 60000),
            "stall budget must be 0..60000 or round")
    require(args.decode_rounds_per_prefill is None or 0 <= args.decode_rounds_per_prefill <= 4096,
            "decode rounds must be in 0..4096")
    require(args.min_prefill >= 0 and args.min_decode >= 0, "performance thresholds must be nonnegative")
    require(all(len(set(values)) == len(values) for values in
                (args.sizes, args.chunks, args.modes, args.precisions)), "duplicate matrix entries")
    require(args.devices == "0,1,2,3,4", "this qualification recipe expects five ordered GPUs 0,1,2,3,4")
    return args


def main():
    args = parse()
    candidates = [] if args.full_only else list(matrix(args))
    if args.reverse_order:
        candidates.reverse()
    if args.dry_run:
        print("Planned serving containers (individual native CTest calls excluded from dry-run):")
        print("Persistent calibration cache:", args.cache_dir)
        print("Input sizes:", args.sizes, "output:", args.output, "reps:", args.reps,
              "scenarios:", ("staggered" if args.staggered else "parallel" if args.latency_only else
                             "single" if args.single_only else "single+parallel"))
        planned = list(candidates)
        if not args.matrix_only:
            for precision in args.precisions:
                planned.append(Case(args.image, "qualification", args.full_mode, precision == "fast",
                                    args.full_chunk, args.common_context if args.quick else TOKEN_CONTEXT,
                                    **selected_config(args)))
                if args.profile:
                    planned.append(Case(args.image, "diagnostic", args.full_mode, precision == "fast",
                                        args.full_chunk, args.common_context, profile=True,
                                        **selected_config(args)))
        for case in planned:
            print(case.key, json.dumps(asdict(case)), json.dumps(server_args(args, case)))
        return 0
    require(args.model.is_file(), f"model does not exist: {args.model}")
    require("," not in str(args.model.parent), "model directory contains a comma")
    # Keep writable calibration files apart from the read-only model tree.
    require(args.cache_dir != args.model.parent and args.cache_dir not in args.model.parents,
            "calibration cache cannot be a parent of the model file")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    require(args.cache_dir.is_dir(), "calibration cache is not a directory")
    print("Persistent calibration cache:", args.cache_dir, flush=True)
    if args.vision_image:
        args.vision_image = args.vision_image.resolve()
        require(args.vision_image.is_file() and args.vision_image.suffix.lower() in (".png", ".jpg", ".jpeg"),
                "vision image must be a local PNG or JPEG")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.vision_image is None and not args.focused:
        args.vision_image = fixture_image(args.out / "vision-fixture.png")
    (args.out / "gpu-inventory.txt").write_text(confirm_idle(args))
    (args.out / "plan.json").write_text(json.dumps([asdict(case) for case in candidates], indent=2))
    results = []

    run_count = len(candidates) + (0 if args.matrix_only else len(args.precisions) * (1 + args.profile))

    def run(case, scenario):
        directory = args.out / case.key
        directory.mkdir()
        result = {"key": case.key, "config": asdict(case), "status": "in_progress"}
        results.append(result)
        write_summary(args.out, results)
        print(f"RUN {len(results)}/{run_count}", case.key, flush=True)

        def publish(rows):
            result["rows"] = rows
            write_summary(args.out, results)
        try:
            # Check all GPUs again before every test container. Never compete with a newly
            # launched production service during a long test matrix.
            confirm_idle(args)
            with serve(args, case, directory) as (url, cid, chunk, span, load):
                result.update(effective_chunk=chunk, effective_span=span, initial_load=load)
                startup = (directory / "startup.log").read_text()
                statuses = re.findall(r"compact (?:mixer|layers) placement (accepted|fell back)", startup)
                result["compact_status"] = statuses[-1] if statuses else "not attempted"
                result["actual_compact"] = result["compact_status"] == "accepted"
                views = re.findall(r"MoE direct-gather verified peers (\d+)/(\d+)", startup)
                direct = views[-1] if views else None
                result["direct_peer_views"] = [int(n) for n in direct] if direct else None
                result["actual_direct_combine"] = "MoE direct-combine enabled (wide calls)" in startup
                root_mix = re.findall(r"(?:layers|balanced) rank 0 holds (\d+) GDP mixers and (\d+) target DSA layers", startup)
                peer_dsa = re.findall(r"device (\d+) holds (\d+) target attention layers and their FP8 KV", startup)
                peer_gdp = re.findall(r"rank (\d+) holds (\d+) GDP mixers and their recurrent state", startup)
                if root_mix:
                    result["root_mixers"] = {"GDP": int(root_mix[-1][0]), "DSA": int(root_mix[-1][1])}
                result["peer_dsa_layers"] = {rank: int(count) for rank, count in peer_dsa}
                result["peer_gdp_layers"] = {rank: int(count) for rank, count in peer_gdp}
                if result["compact_status"] == "fell back" or (case.placement == "compact" and not result["actual_compact"]):
                    print("  WARNING: requested compact placement was not accepted", flush=True)
                result["decoded_span_cache_ranks"] = len(re.findall(r"rank \d+ decoded span cache", startup))
                with Telemetry(url, cid, directory, args.telemetry_interval) as telemetry:
                    if scenario == "matrix":
                        result["rows"] = rows_for(case, chunk, span, args, url, publish)
                        if not args.focused:
                            print("  VISION", flush=True)
                            result["vision"] = image_check(url, args.vision_image)
                    elif scenario == "profile":
                        print("  PROFILE", flush=True)
                        with stage_progress("PROFILE"):
                            result["profile_request"] = completion(url, prompt(max(args.sizes), 17), args.output)
                        profile_log = logs(cid)
                        dropped = re.findall(r"mistral5-profile span [^\n]*dropped=(\d+)", profile_log)
                        require(dropped and all(int(n) == 0 for n in dropped),
                                "no complete profiling spans, or CUDA timing samples dropped")
                        result["profile_spans"] = len(dropped)
                        result["profile_actual_splits"] = profile_log.count("mistral5-profile span_split")
                        result["profile_host_steps"] = profile_log.count("mistral5-profile host_step")
                        result["profile_direct_combine_mentions"] = profile_log.count("moe_direct_combine")
                    else:
                        if scenario == "full":
                            result["rows"] = rows_for(case, chunk, span, args, url, publish)
                        result["checks"] = safety_checks(args, url, scenario == "full")
                result["peak_sampled_running"] = telemetry.peak_running
                result["peak_sampled_kv"] = telemetry.peak_kv
                if result.get("rows"):
                    samples = [json.loads(line) for line in
                               (directory / "telemetry.jsonl").read_text().splitlines()]
                    annotate_mixed_phase(result["rows"], samples)
                    if args.staggered:
                        require(all(row.get("mixed_phase_proven") for row in result["rows"]
                                    if row["scenario"] == "staggered"),
                                "staggered launches overlapped, but mixed device work was not observed")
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
            result["status"] = "failed"
            result["error"] = str(error)
            print("FAIL", case.key, error, flush=True)
        else:
            print("PASS", case.key, flush=True)
        write_summary(args.out, results)

    for case in candidates:
        run(case, "matrix")
    # Full-context capacity is qualified independently of the shorter matched benchmark.
    # With --quick the correctness checks still use a common-context server.
    for precision in (() if args.matrix_only else args.precisions):
        fast = precision == "fast"
        full_config = selected_config(args)
        run(Case(args.image, "qualification", args.full_mode, fast, args.full_chunk,
                 args.common_context if args.quick else TOKEN_CONTEXT, **full_config),
            "short" if args.quick else "full")
        if args.profile:
            run(Case(args.image, "diagnostic", args.full_mode, fast, args.full_chunk,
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
    print("Vision fixture:", args.vision_image if not args.focused else "skipped")
    if args.focused:
        print("Focused benchmark only: full histories, vision and native qualification not tested.")
    return int(any(case["status"] != "pass" for case in results) or bool(mismatches) or
               baseline_inconclusive or
               any(result.get("pass") is False for result in native) or
               any(not target["pass"] for target in targets))


if __name__ == "__main__":
    raise SystemExit(main())
