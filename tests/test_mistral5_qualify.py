"""Offline regression tests for the five-GPU qualification script."""
import argparse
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
        self.assertEqual(len(cases), 36)
        self.assertEqual(len({case.key for case in cases}), len(cases))
        for case in cases:
            flags = Q.server_args(args, case)
            self.assertEqual("--fast-prefill" in flags, case.fast)
            self.assertEqual(flags[flags.index("--prefill-chunk") + 1], str(case.chunk))
        cmd = Q.docker_options(args, Path("/tmp/result"))
        self.assertIn("--memory=56g", cmd)
        self.assertIn("--memory-swap=56g", cmd)
        self.assertIn("type=bind,source=/models,target=/models,readonly", cmd)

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
        row = dict(fast=True, context=131072, effective_chunk=4096, effective_span=4096,
                   scenario="single", repeat=0, slot=0, prompt_digest="a", output_tokens=32,
                   output_digest="b", prompt_tokens=512)
        def case(name, r):
            return {"key": name, "status": "pass", "rows": [r]}
        results = [case("baseline", row), case("exact", {**row, "fast": False, "output_digest": "x"}),
                   case("span", {**row, "effective_span": 8192, "output_digest": "x"}),
                   case("full", {**row, "context": 524288, "output_digest": "x"}),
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
