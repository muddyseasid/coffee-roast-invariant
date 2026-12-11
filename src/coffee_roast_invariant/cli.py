"""Command-line interface for demo, benchmark, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from coffee_roast_invariant.http_api import create_server
from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="coffee-roast-invariant",
        description="Batch-invariant multi-drum hot-air coffee bean roasting engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run a multi-drum roast ingest, retraction, and rollback demo")
    demo_cmd.add_argument("--items", type=int, default=32, help="Synthetic telemetry points to generate")
    demo_cmd.add_argument("--seed", type=int, default=1505, help="Deterministic stream seed")
    demo_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite ledger path")

    bench_cmd = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and tracemalloc peak memory")
    bench_cmd.add_argument("--items", type=int, default=300, help="Total telemetry items to process")
    bench_cmd.add_argument("--batches", type=int, default=10, help="Number of batches to split items into")
    bench_cmd.add_argument("--seed", type=int, default=1505, help="Deterministic stream seed")

    replay_cmd = sub.add_parser("fault-replay", help="Verify six-mode parity, shift invariance, retraction, and rollback")
    replay_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite ledger path for replay")

    serve_cmd = sub.add_parser("serve", help="Start the stdlib ThreadingHTTPServer API")
    serve_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite ledger file path")
    serve_cmd.add_argument("--mirror", type=str, default=None, help="Optional atomic JSON mirror path")

    return parser


def run_demo(items: int, seed: int, db_path: str) -> dict[str, object]:
    """Run an end-to-end multi-drum demo with scorch gating, retraction, and rollback."""
    parity = RoastParitySuiteService()
    stream = parity.generate_synthetic_roast_stream(
        num_items=max(8, int(items)),
        seed=int(seed),
        include_anomalous_drum=True,
    )
    midpoint = len(stream) // 2
    pipe = RoastBatchPipeline(db_path=db_path)
    try:
        batch_one = pipe.ingest_batch("demo-lot-v1", stream[:midpoint], expected_version=0)
        batch_two = pipe.ingest_batch("demo-lot-v2", stream[midpoint:], expected_version=1)
        retraction = pipe.retract_drum_lot("DRUM-D4", reason="scorch_damper_fault")
        rollback = pipe.rollback_version(1)
        final_state = pipe.get_checkpoint_state()
        return {
            "command": "demo",
            "batch_v1": {
                "version": batch_one["version"],
                "caramelization_index": batch_one["reduction"]["caramelization_index"],
                "digest": batch_one["reduction"]["digest"],
                "quarantined_drums": batch_one["scorch_verdict"]["quarantined_drums"],
            },
            "batch_v2": {
                "version": batch_two["version"],
                "caramelization_index": batch_two["reduction"]["caramelization_index"],
                "digest": batch_two["reduction"]["digest"],
                "quarantined_drums": batch_two["scorch_verdict"]["quarantined_drums"],
            },
            "retraction": {
                "retraction_id": retraction["retraction_id"],
                "drum_id": retraction["drum_id"],
                "retracted_count": retraction["retracted_count"],
            },
            "rollback": {
                "restored_version": rollback["restored_version"],
                "new_profile_epoch": rollback["new_profile_epoch"],
                "restored_weights": rollback["optimizer_state"]["weights"],
            },
            "active_state": {
                "active_version": final_state["active_version"],
                "active_epoch": final_state["active_epoch"],
            },
        }
    finally:
        pipe.close()


def run_bench(items: int, batches: int, seed: int) -> dict[str, object]:
    """Run bounded-memory throughput and P95 latency benchmark."""
    safe_items = max(1, int(items))
    safe_batches = max(1, int(batches))
    batch_size = max(1, (safe_items + safe_batches - 1) // safe_batches)
    parity = RoastParitySuiteService()
    report = parity.run_benchmark(num_items=safe_items, batch_size=batch_size, seed=int(seed))
    return {"command": "bench", **report.to_dict()}


def run_fault_replay(db_path: str) -> tuple[int, dict[str, object]]:
    """Run six-mode parity and recovery fault-replay audit."""
    parity = RoastParitySuiteService()
    report = parity.run_fault_replay(db_path=db_path)
    exit_code = 0 if report.all_passed else 1
    return exit_code, {"command": "fault-replay", **report.to_dict()}


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, execute the requested command, and emit JSON."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        payload = run_demo(items=args.items, seed=args.seed, db_path=args.db)
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0

    if args.command == "bench":
        payload = run_bench(items=args.items, batches=args.batches, seed=args.seed)
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0

    if args.command == "fault-replay":
        exit_code, payload = run_fault_replay(db_path=args.db)
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return exit_code

    if args.command == "serve":
        server, pipeline = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            json_mirror_path=args.mirror,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2
