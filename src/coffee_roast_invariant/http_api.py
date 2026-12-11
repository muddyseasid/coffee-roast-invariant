"""Standard-library ThreadingHTTPServer API for coffee roast batch aggregation."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_ckpt_store import (
    CheckpointNotFoundError,
    IdempotencyConflictError,
    VersionConflictError,
)
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService
from coffee_roast_invariant.roaster_drum_intake import RoastTelemetryPoint


ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active ledger epoch"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/roasts/ingest", "summary": "Ingest a multi-drum roast telemetry batch"},
    {"method": "GET", "path": "/api/v1/roasts/checkpoint", "summary": "Inspect active or historical checkpoint state"},
    {"method": "POST", "path": "/api/v1/roasts/rollback", "summary": "Roll back checkpoint version and advance epoch fence"},
    {"method": "POST", "path": "/api/v1/roasts/verify", "summary": "Run six-mode parity or full fault-replay verification"},
    {"method": "POST", "path": "/api/v1/roasts/reconcile", "summary": "Reconcile split micro-batch commits against one whole-batch commit"},
)


class RoastApiDispatcher:
    """Thread-safe HTTP request dispatcher testable with or without sockets."""

    def __init__(
        self,
        pipeline: RoastBatchPipeline,
        parity_suite: RoastParitySuiteService | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._parity = parity_suite or RoastParitySuiteService()
        self._lock = threading.RLock()

    @staticmethod
    def _parse_json_body(raw_body: bytes) -> dict[str, Any]:
        """Parse UTF-8 JSON object payload or raise ValueError on malformed input."""
        if not raw_body:
            return {}
        try:
            decoded = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        raw_body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                with self._lock:
                    version, epoch = self._pipeline.store.get_active_state()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "coffee_roast_invariant",
                    "active_version": version,
                    "active_epoch": epoch,
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)}

            if verb == "GET" and path == "/api/v1/roasts/checkpoint":
                version_param = query.get("version", [None])[0]
                target_version = int(version_param) if version_param is not None else None
                with self._lock:
                    state = self._pipeline.get_checkpoint_state(version=target_version)
                return HTTPStatus.OK, state

            if verb == "POST" and path == "/api/v1/roasts/ingest":
                body = self._parse_json_body(raw_body)
                batch_key = str(body.get("batch_key", "")).strip()
                if not batch_key:
                    raise ValueError("batch_key is required")
                raw_points = body.get("points")
                if not isinstance(raw_points, list):
                    raise ValueError("points must be a JSON array")
                points = [RoastTelemetryPoint.from_dict(item) for item in raw_points]
                expected_ver = body.get("expected_version")
                cutoff_ms = body.get("causal_cutoff_ms")
                lot_key = body.get("lot_key")
                finalize_lot = bool(body.get("finalize_lot", True))
                with self._lock:
                    result = self._pipeline.ingest_batch(
                        batch_key=batch_key,
                        points=points,
                        expected_version=int(expected_ver) if expected_ver is not None else None,
                        causal_cutoff_ms=int(cutoff_ms) if cutoff_ms is not None else None,
                        lot_key=str(lot_key) if lot_key is not None else None,
                        finalize_lot=finalize_lot,
                    )
                return HTTPStatus.OK, result

            if verb == "POST" and path == "/api/v1/roasts/rollback":
                body = self._parse_json_body(raw_body)
                if "target_version" not in body:
                    raise ValueError("target_version is required")
                target_version = int(body["target_version"])
                with self._lock:
                    result = self._pipeline.rollback_version(target_version)
                return HTTPStatus.OK, result

            if verb == "POST" and path == "/api/v1/roasts/verify":
                body = self._parse_json_body(raw_body)
                mode = str(body.get("mode", "parity")).strip().lower()
                if mode == "fault_replay":
                    report = self._parity.run_fault_replay(db_path=":memory:")
                    return HTTPStatus.OK, report.to_dict()
                num_items = int(body.get("items", 24))
                seed = int(body.get("seed", 1505))
                stream = self._parity.generate_synthetic_roast_stream(
                    num_items=max(4, min(num_items, 200)),
                    seed=seed,
                )
                parity = self._parity.run_six_mode_parity(stream, micro_batch_size=4, seed=seed)
                return HTTPStatus.OK, parity.to_dict()

            if verb == "POST" and path == "/api/v1/roasts/reconcile":
                body = self._parse_json_body(raw_body)
                num_items = int(body.get("items", 32))
                seed = int(body.get("seed", 1505))
                chunk_size = int(body.get("chunk_size", 4))
                baseline_offset = float(body.get("baseline_offset", 0.0))
                stream = self._parity.generate_synthetic_roast_stream(
                    num_items=max(2, min(num_items, 2000)),
                    seed=seed,
                )
                report = self._parity.run_split_batch_reconcile(
                    stream,
                    chunk_size=max(1, chunk_size),
                    baseline_offset=baseline_offset,
                )
                return HTTPStatus.OK, report.to_dict()

            return HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {verb} {path}"}

        except (VersionConflictError, IdempotencyConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "error_type": type(exc).__name__}
        except CheckpointNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "error_type": type(exc).__name__}
        except (ValueError, KeyError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "error_type": type(exc).__name__}


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = ":memory:",
    json_mirror_path: str | None = None,
) -> tuple[ThreadingHTTPServer, RoastBatchPipeline]:
    """Build a ThreadingHTTPServer bound to host:port with an attached pipeline."""
    pipeline = RoastBatchPipeline(db_path=db_path, json_mirror_path=json_mirror_path)
    dispatcher = RoastApiDispatcher(pipeline)

    class RoastRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = dispatcher.dispatch(method, self.path, body)
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer((host, int(port)), RoastRequestHandler)
    return server, pipeline
