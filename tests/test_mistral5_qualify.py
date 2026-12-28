"""Offline regression tests for the five-GPU qualification script."""
import argparse
import contextlib
import csv
import io
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from threading import Lock
import unittest
from unittest.mock import patch
import zlib

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mistral5-qualify.py"
SPEC = importlib.util.spec_from_file_location("mistral5_qualify", SCRIPT)
Q = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = Q
SPEC.loader.exec_module(Q)


class QualificationTest(unittest.TestCase):
    def test_exact_prompt_length_and_digest(self):
        for size in Q.SIZES + (Q.TOKEN_CONTEXT - 16,):
            ids = Q.prompt(size, 17)
            self.assertEqual(len(ids), size)
            self.assertEqual(ids[0], 1)
            self.assertTrue(all(1000 <= token < 61000 for token in ids[1:]))
        self.assertEqual(Q.digest(Q.prompt(512, 17)), Q.digest(Q.prompt(512, 17)))
        self.assertNotEqual(Q.digest(Q.prompt(512, 17)), Q.digest(Q.prompt(512, 18)))

    def test_effective_chunk_uses_actual_log(self):
        self.assertEqual(Q.effective_chunk("INFO Mistral 5, 2 sequences, 4096 prompt rows layer by layer in spans of 65536, 20 MiB"), (4096, 65536))
        self.assertEqual(Q.effective_chunk("Mistral 5, 2 sequences, 8192 prompt rows, 0 MiB"), (8192, 8192))
        with self.assertRaises(RuntimeError):
            Q.effective_chunk("no actual chunk")

    def test_case_matrix_and_docker_flags(self):
        args = argparse.Namespace(model=Path("/models/a.ninfer"), devices="0,1,2,3,4",
                                  modes=Q.MODES, precisions=("exact", "fast"),
                                  chunks=Q.CHUNKS, common_context=131072, image="v3",
                                  baseline_image=None, full_chunk=4096, quick=False,
                                  memory_limit="56g")
        cases = list(Q.matrix(args))
        self.assertEqual(len(cases), 40)
        self.assertEqual(len({case.key for case in cases}), len(cases))
        for case in cases:
            flags = Q.server_args(args, case)
            self.assertEqual("--fast-prefill" in flags, case.fast)
            self.assertEqual(flags[flags.index("--prefill-chunk") + 1], str(case.chunk))
        cmd = Q.docker_options(args, Path("/tmp/result"))
        self.assertIn("--memory=56g", cmd)
        self.assertIn("--memory-swap=56g", cmd)
        self.assertIn("type=bind,source=/models,target=/models,readonly", cmd)

    def test_focused_configuration_is_exactly_one_case_with_cache(self):
        args = Q.parse(["--model", "/models/a.ninfer", "--cache-dir", "/tmp/persistent-cache",
                        "--focused", "--modes", "layers", "--precisions", "exact", "--chunks", "8192",
                        "--common-context", "524288", "--sizes", "20480", "--reps", "1",
                        "--output", "1", "--placement", "compact", "--moe-result", "direct-combine",
                        "--moe-dispatch", "parallel",
                        "--prefill-stall-budget-ms", "250", "--decode-rounds-per-prefill", "2"])
        self.assertTrue(args.matrix_only and args.quick and args.no_native)
        cases = list(Q.matrix(args))
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual((case.mode, case.placement, case.moe_result),
                         ("layers", "compact", "direct-combine"))
        flags = Q.server_args(args, case)
        self.assertEqual(flags[flags.index("--prefill-stall-budget-ms") + 1], "250")
        self.assertEqual(flags[flags.index("--decode-rounds-per-prefill") + 1], "2")
        cmd = Q.docker_options(args, Path("/tmp/result"))
        self.assertIn("type=bind,source=/tmp/persistent-cache,target=/cache", cmd)
        self.assertIn("NINFER_DEVICE_PROFILES=/cache/device-profiles.json", cmd)
        self.assertEqual(args.output, 1)
        self.assertEqual(case.moe_dispatch, "parallel")
        self.assertFalse(case.fast)

    def test_latency_suite_defaults_and_baseline_do_not_mix_options(self):
        args = Q.parse(["--model", "/models/a.ninfer", "--latency-only", "--modes", "layers",
                        "--precisions", "exact", "--chunks", "8192", "--moe-result", "direct-combine",
                        "--prefill-stall-budget-ms", "250", "--baseline-image", "v4",
                        "--baseline-modes", "layers", "--baseline-moe-result", "direct-gather"])
        self.assertEqual(args.sizes, (20480, 65536, 204800))
        self.assertEqual(args.common_context, 524288)
        self.assertEqual(args.output, 512)
        now, old = Q.matrix(args)
        self.assertEqual(now.moe_result, "direct-combine")
        self.assertEqual(old.moe_result, "direct-gather")
        self.assertIsNone(old.prefill_stall_budget_ms)
        self.assertTrue(args.focused)
        for option in ("--single-only", "--full-only", "--profile"):
            with self.assertRaises(RuntimeError):
                Q.parse(["--model", "/models/a.ninfer", "--latency-only", option])

    def test_stream_gap_metrics_respect_visible_events_and_terminal(self):
        ids = Q.prompt(5, 11)
        end = {"stop": True, "tokens": [11, 12, 13, 14], "tokens_evaluated": len(ids),
               "tokens_predicted": 4, "tokens_cached": 0, "truncated": False, "stop_type": "limit",
               "timings": {"prompt_per_second": 1000, "predicted_per_second": 60}}
        events = [
            {"stop": False, "content": "", "prompt_progress": {"processed": 2}},
            {"stop": False, "content": "a", "tokens_predicted": 1, "timings": {"predicted_ms": 0}},
            {"stop": False, "content": "b", "tokens_predicted": 2, "timings": {"predicted_ms": 10}},
            {"stop": False, "content": "cd", "tokens_predicted": 4, "timings": {"predicted_ms": 2010}},
            end,
        ]
        def response(items):
            return io.BytesIO(b": heartbeat\n\n" + b"".join(
                b"data: " + json.dumps(event).encode() + b"\n\n" for event in items))
        with patch.object(Q.urllib.request, "urlopen", return_value=response(events)) as urlopen, \
             patch.object(Q.time, "monotonic", side_effect=[0, .1, 1, 1.01, 3.01, 3.02, 3.03]):
            row = Q.stream_completion("http://127.0.0.1:8081", ids, 4)
            self.assertTrue(json.loads(urlopen.call_args.args[0].data)["stream"])
        self.assertEqual(row["tokens"], end["tokens"])
        self.assertEqual(row["sse_visible_events"], 3)
        self.assertFalse(row["sse_per_token_coverage"])
        self.assertAlmostEqual(row["sse_gap"]["max_ms"], 2000)
        self.assertAlmostEqual(row["sse_gap"]["p95_ms"], 2000)
        self.assertEqual(row["engine_visible_gap"]["max_ms"], 2000)
        self.assertAlmostEqual(row["sse_visible_ttft_ms"], 1000)
        with patch.object(Q.urllib.request, "urlopen", return_value=response(events[:-1])):
            with self.assertRaisesRegex(RuntimeError, "missing terminal"):
                Q.stream_completion("http://127.0.0.1:8081", ids, 4)
        self.assertEqual(Q.gap_stats([])["max_ms"], None)
        self.assertEqual(Q.gap_stats(list(range(1, 21)))["p95_ms"], 19)

    def test_staggered_waits_for_first_visible_output(self):
        from threading import Event
        launched_second = Event()
        first_visible = Event()
        a, b = [1], [2]

        def mock_stream(url, ids, output=32, cache=False, on_first=None):
            if ids == a:
                self.assertFalse(launched_second.is_set())
                first_visible.set()
                on_first()
                self.assertTrue(launched_second.wait(1))
                return {"stream_started_s": 1, "stream_finished_s": 4}
            self.assertTrue(first_visible.is_set())
            launched_second.set()
            return {"stream_started_s": 2, "stream_finished_s": 5}

        with patch.object(Q, "stream_completion", side_effect=mock_stream):
            rows, _ = Q.staggered_concurrent("url", (a, b), 512)
        self.assertEqual(len(rows), 2)
        self.assertLess(rows[1]["stream_started_s"], rows[0]["stream_finished_s"])
        with patch.object(Q, "stream_completion", return_value={"stream_started_s": 1,
                                                                 "stream_finished_s": 2}):
            with self.assertRaisesRegex(RuntimeError, "without visible output"):
                Q.staggered_concurrent("url", (a, b), 512)

    def test_mixed_phase_proof_requires_actual_overlap(self):
        rows = [
            {"scenario": "parallel", "group_started_unix": 1, "group_finished_unix": 2},
            {"scenario": "staggered", "group_started_unix": 3, "group_finished_unix": 4,
             "paced_prefill_steps": 1},
            {"scenario": "staggered", "group_started_unix": 5, "group_finished_unix": 6},
        ]
        samples = [
            {"time": 1.5, "load": {"requests": {"prefilling": 1, "decode_ready": 1}}},
            {"time": 5.5, "load": {"requests": {"prefilling": 2, "decode_ready": 0}}},
        ]
        Q.annotate_mixed_phase(rows, samples)
        self.assertEqual([r["mixed_phase_proven"] for r in rows], [True, True, False])
        self.assertEqual([r["mixed_phase_samples"] for r in rows], [1, 0, 0])
        args = Q.parse(["--model", "/models/a.ninfer", "--latency-only", "--staggered"])
        self.assertTrue(args.staggered and args.latency_only)
        with self.assertRaisesRegex(RuntimeError, "requires --latency-only"):
            Q.parse(["--model", "/models/a.ninfer", "--single-only", "--staggered"])

    def test_single_only_and_latency_only_choose_expected_scenarios(self):
        args = argparse.Namespace(sizes=[6], reps=1, output=2, single_only=True, latency_only=False)
        case = Q.Case("v5", "v5", "layers", False, 8192, 524288)
        fake = {"prompt_tokens": 6, "output_tokens": 2, "wall_seconds": 1, "slot": -1,
                "timings": {"prompt_per_second": 1000, "predicted_per_second": 60}}
        pair = [{**fake, "sse_gap_ms": [40], "sse_gap": {"samples": 1}}] * 2
        before = dict(zip(Q.PHASE_METRICS, [0, 0, 0, 0]))
        after = dict(zip(Q.PHASE_METRICS, [6, 1, 1, 1]))
        with patch.object(Q, "completion", return_value=fake) as single, \
             patch.object(Q, "concurrent", return_value=(pair, 2)) as concurrent, \
             patch.object(Q, "phase_metrics", return_value=before), \
             patch.object(Q, "wait_phase_metrics", return_value=after) as wait_metrics, \
             contextlib.redirect_stdout(io.StringIO()):
            updates = []
            rows = Q.rows_for(case, 8192, 8192, args, "url",
                              lambda r: updates.append(len(r)))
            self.assertEqual([r["scenario"] for r in rows], ["single"])
            self.assertEqual(single.call_count, 2)  # warmup and measured request
            self.assertEqual(wait_metrics.call_args_list[0].args[2:], (512, 16, 1))
            self.assertEqual(wait_metrics.call_args_list[1].args[2:], (6, 2, 1))
            concurrent.assert_not_called()
            self.assertEqual(updates, [1])
            single.reset_mock()
            args.single_only, args.latency_only = False, True
            rows = Q.rows_for(case, 8192, 8192, args, "url")
            self.assertEqual([r["scenario"] for r in rows], ["parallel", "parallel"])
            self.assertEqual([r["slot"] for r in rows], [0, 1])
            self.assertEqual(single.call_count, 1)  # only warmup
            self.assertTrue(concurrent.call_args.kwargs["stream"])

    def test_summary_retains_partial_rows_and_pooled_latency(self):
        row = dict(effective_chunk=8192, effective_span=8192, chunk=8192, scenario="parallel",
                   prompt_tokens=20480, output_tokens=4, group_wall_seconds=2, repeat=0, slot=0,
                   timings={"prompt_per_second": 1000, "predicted_per_second": 60},
                   engine_prefill_tok_s=1000, engine_decode_tok_s=60, sse_gap_ms=[1, 5, 20],
                   sse_gap={"p95_ms": 20}, sse_per_token_coverage=True, sse_visible_ttft_ms=500)
        rows = [row, {**row, "slot": 1, "sse_gap_ms": [100], "sse_gap": {"p95_ms": 100},
                      "sse_per_token_coverage": False}]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            Q.write_summary(directory, [{"key": "v5", "status": "in_progress", "rows": rows}])
            with (directory / "summary.csv").open() as file:
                record, = csv.DictReader(file)
            self.assertEqual(record["status"], "in_progress")
            self.assertEqual(record["sse_gap_max_ms"], "100")
            self.assertEqual(record["sse_worst_request_p95_ms"], "100")
            self.assertEqual(record["sse_complete_token_coverage"], "False")
            self.assertFalse((directory / "summary.csv.tmp").exists())
            with (directory / "requests.csv").open() as file:
                clients = list(csv.DictReader(file))
            self.assertEqual([row["client"] for row in clients], ["0", "1"])
            self.assertEqual(clients[1]["gap_p95_ms"], "100")
            self.assertFalse((directory / "requests.csv.tmp").exists())

    def test_prompt_completion_detects_truncation_and_cache(self):
        ids = Q.prompt(512, 11)
        normal = {"tokens": [11, 12], "tokens_evaluated": len(ids), "tokens_predicted": 2,
                  "tokens_cached": 0, "truncated": False, "stop_type": "limit",
                  "timings": {"prompt_per_second": 1000, "predicted_per_second": 60}}
        with patch.object(Q, "api", return_value=normal) as handler:
            row = Q.completion("http://127.0.0.1:8081", ids, 2)
            self.assertEqual(row["tokens"], [11, 12])
            self.assertEqual(handler.call_args.args[2]["prompt"], ids)
        with patch.object(Q, "api", return_value={**normal, "tokens_evaluated": 511}):
            with self.assertRaises(RuntimeError):
                Q.completion("url", ids, 2)
        with patch.object(Q, "api", return_value={**normal, "tokens_cached": 1}):
            with self.assertRaises(RuntimeError):
                Q.completion("url", ids, 2)
            self.assertEqual(Q.completion("url", ids, 2, cache=True)["tokens_cached"], 1)

    def test_parallel_requests_and_order(self):
        active = []
        lock = Lock()
        def fake(url, ids, output, cache):
            with lock:
                active.append(ids)
            return {"tokens": ids}
        with patch.object(Q, "completion", side_effect=fake):
            rows, wall = Q.concurrent("url", [[1, 2], [1, 3]], 2)
            self.assertEqual([r["tokens"] for r in rows], [[1, 2], [1, 3]])
            self.assertEqual(len(active), 2)
            self.assertGreater(wall, 0)

    def test_counter_deltas(self):
        before = dict(zip(Q.PHASE_METRICS, [0, 0, 0, 0]))
        after = dict(zip(Q.PHASE_METRICS, [20000, 20, 120, 2]))
        rates = Q.phase_delta(before, after)
        self.assertEqual(rates["engine_prefill_tok_s"], 1000)
        self.assertEqual(rates["engine_decode_tok_s"], 60)
        with self.assertRaises(RuntimeError):
            Q.phase_delta(after, before)

    def test_comparison_only_matched_configs(self):
        row = dict(mode="layers", fast=True, context=131072, effective_chunk=4096, effective_span=4096,
                   scenario="single", repeat=0, slot=0, prompt_digest="a", output_tokens=32,
                   output_digest="b", prompt_tokens=512)
        def case(name, r):
            return {"key": name, "status": "pass", "rows": [r]}
        results = [case("baseline", row), case("exact", {**row, "fast": False, "output_digest": "x"}),
                   case("span", {**row, "effective_span": 8192, "output_digest": "x"}),
                   case("full", {**row, "context": 524288, "output_digest": "x"}),
                   case("other-mode", {**row, "mode": "balanced", "output_digest": "x"}),
                   case("same", {**row, "output_digest": "b"}),
                   case("mismatch", {**row, "output_digest": "x"})]
        self.assertEqual([r["case"] for r in Q.compare_outputs(results)], ["mismatch"])

    def test_unmatched_baseline_is_inconclusive(self):
        row = dict(fast=False, context=524288, effective_chunk=4096, effective_span=4096,
                   scenario="single", repeat=0, slot=0, prompt_digest="a", output_tokens=32)
        old = {"key": "old", "config": {"label": "original"}, "status": "pass", "rows": [row]}
        other = {"key": "now", "config": {"label": "v4"}, "status": "pass",
                 "rows": [{**row, "effective_span": 8192}]}
        self.assertEqual(Q.baseline_coverage([old, other])[0]["status"], "inconclusive")
        other["rows"] = [row]
        self.assertEqual(Q.baseline_coverage([old, other])[0]["status"], "matched")

    def test_png_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Q.fixture_image(Path(tmp) / "fixture.png")
            data = image.read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            index = 8
            while index < len(data):
                count = struct.unpack_from(">I", data, index)[0]
                tag = data[index + 4:index + 8]
                payload = data[index + 8:index + 8 + count]
                crc = struct.unpack_from(">I", data, index + 8 + count)[0]
                self.assertEqual(crc, zlib.crc32(tag + payload))
                if tag == b"IDAT":
                    self.assertEqual(len(zlib.decompress(payload)), 112 * (112 * 3 + 1))
                index += count + 12

    def test_cleanup_refuses_untrusted_cid(self):
        with tempfile.TemporaryDirectory() as tmp:
            cid = Path(tmp) / "id"
            cid.write_text("ninfer-sol")
            with patch.object(Q, "command") as command:
                Q.delete_own_container(cid)
                command.assert_not_called()
                cid.write_text("a" * 64)
                Q.delete_own_container(cid)
                command.assert_called_once_with(["docker", "rm", "-f", "-v", "a" * 64], check=False)


if __name__ == "__main__":
    unittest.main()
