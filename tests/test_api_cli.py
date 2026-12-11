"""Unit tests for HTTP API dispatcher, ephemeral HTTP server smoke, and CLI commands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from coffee_roast_invariant.cli import main as cli_main
from coffee_roast_invariant.http_api import RoastApiDispatcher, create_server
from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP routes, conflict handling, ephemeral socket smoke, and CLI output."""

    def _sample_points_payload(self, count: int = 8) -> list[dict[str, object]]:
        stream = RoastParitySuiteService.generate_synthetic_roast_stream(num_items=count, seed=1505)
        return [
            {
                "drum_id": pt.drum_id,
                "lot_code": pt.lot_code,
                "tick_ms": pt.tick_ms,
                "bean_temp_c": pt.bean_temp_c,
                "exhaust_airflow_cfm": pt.exhaust_airflow_cfm,
                "rate_of_rise_cpm": pt.rate_of_rise_cpm,
                "first_crack_offset_s": pt.first_crack_offset_s,
                "batch_weight_kg": pt.batch_weight_kg,
            }
            for pt in stream
        ]

    def test_dispatcher_healthz_and_routes(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            dispatcher = RoastApiDispatcher(pipe)
            status_h, body_h = dispatcher.dispatch("GET", "/healthz")
            self.assertEqual(status_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertEqual(body_h["active_epoch"], 1)

            status_r, body_r = dispatcher.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            self.assertGreaterEqual(len(body_r["routes"]), 6)
        finally:
            pipe.close()

    def test_dispatcher_ingest_checkpoint_rollback_and_conflict(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            dispatcher = RoastApiDispatcher(pipe)
            pts = self._sample_points_payload(8)

            st1, res1 = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/ingest",
                json.dumps({"batch_key": "api-b1", "points": pts[:4], "expected_version": 0}).encode("utf-8"),
            )
            self.assertEqual(st1, 200)
            self.assertEqual(res1["version"], 1)

            st_conf, _ = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/ingest",
                json.dumps({"batch_key": "api-stale", "points": pts[4:], "expected_version": 0}).encode("utf-8"),
            )
            self.assertEqual(st_conf, 409)

            st2, res2 = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/ingest",
                json.dumps({"batch_key": "api-b2", "points": pts[4:], "expected_version": 1}).encode("utf-8"),
            )
            self.assertEqual(st2, 200)
            self.assertEqual(res2["version"], 2)

            st_ckpt, ckpt = dispatcher.dispatch("GET", "/api/v1/roasts/checkpoint?version=1")
            self.assertEqual(st_ckpt, 200)
            self.assertEqual(ckpt["checkpoint"]["batch_key"], "api-b1")

            st_rb, rb = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/rollback",
                json.dumps({"target_version": 1}).encode("utf-8"),
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["new_profile_epoch"], 2)
        finally:
            pipe.close()

    def test_dispatcher_verify_and_error_routes(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            dispatcher = RoastApiDispatcher(pipe)
            st_v, body_v = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/verify",
                json.dumps({"mode": "parity", "items": 16}).encode("utf-8"),
            )
            self.assertEqual(st_v, 200)
            self.assertTrue(body_v["all_matched"])

            st_bad, _ = dispatcher.dispatch("POST", "/api/v1/roasts/ingest", b"not-json")
            self.assertEqual(st_bad, 400)

            st_404, _ = dispatcher.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(st_404, 404)
        finally:
            pipe.close()

    def test_dispatcher_reconcile_route_and_lot_ingest(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            dispatcher = RoastApiDispatcher(pipe)
            pts = self._sample_points_payload(16)

            st_mid, mid = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/ingest",
                json.dumps(
                    {
                        "batch_key": "lot-mid",
                        "points": pts[:8],
                        "expected_version": 0,
                        "lot_key": "LOT-X",
                        "finalize_lot": False,
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_mid, 200)
            self.assertFalse(mid["model_applied"])
            self.assertFalse(mid["finalize_lot"])

            st_fin, fin = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/ingest",
                json.dumps(
                    {
                        "batch_key": "lot-fin",
                        "points": pts[8:],
                        "expected_version": 1,
                        "lot_key": "LOT-X",
                        "finalize_lot": True,
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_fin, 200)
            self.assertTrue(fin["model_applied"])
            self.assertIn("rationale", fin["release_decision"])

            st_rec, rec = dispatcher.dispatch(
                "POST",
                "/api/v1/roasts/reconcile",
                json.dumps({"items": 16, "chunk_size": 4, "baseline_offset": 1e9}).encode("utf-8"),
            )
            self.assertEqual(st_rec, 200)
            self.assertTrue(rec["reconciled"])
            self.assertEqual(rec["whole_digest"], rec["split_digest"])
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, pipe = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipe.close()

    def test_cli_demo_emits_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--items", "24", "--seed", "1505"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertEqual(payload["rollback"]["new_profile_epoch"], 2)

    def test_cli_bench_emits_memory_and_latency(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertEqual(payload["batches_run"], 3)
        self.assertGreater(payload["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_exits_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "fault-replay")
        self.assertTrue(payload["all_passed"])


if __name__ == "__main__":
    unittest.main()
