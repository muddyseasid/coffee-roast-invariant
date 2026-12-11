> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# coffee-roast-invariant

Batch-invariant multi-drum hot-air coffee bean roasting telemetry aggregation, caramelization curve modeling, scorch drift gating, and transactional checkpoint engine built strictly on the Python 3.11 standard library.

## Local Python Quickstart

Run the full unit test suite and CLI workflows directly with Python 3.11 (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q
```

Execute the bundled CLI observability and verification commands:

```bash
PYTHONPATH=src python3 -m coffee_roast_invariant demo --items 32 --seed 1505
PYTHONPATH=src python3 -m coffee_roast_invariant bench --items 300 --batches 10
PYTHONPATH=src python3 -m coffee_roast_invariant fault-replay
PYTHONPATH=src python3 -m coffee_roast_invariant serve --host 127.0.0.1 --port 8000
```

## Architecture & Domain Modules

The engine processes bean probe temperatures, exhaust airflow, rate-of-rise, and first-crack offsets across parallel hot-air roasting drums while preserving deterministic outputs across arbitrary chunking, arrival permutations, sharded workers, and masked/idle inputs.

| Subpackage | Responsibility |
| --- | --- |
| `roaster_drum_intake` | Telemetry validation, idle/padding mask and non-finite filtering, causal timestamp cutoff, deterministic deduplication, and SHA-256 radix shard assignment. |
| `caramel_curve_scale` | High-precision min-max midpoint-anchored normalization preventing high-baseline precision loss, zero-variance/empty-lot guards, and bounded saturation. |
| `bean_lot_reducer` | Radix-bucketed canonical `(drum_id, lot_code, tick_ms)` pairwise-merge Decimal reducer with exact cross-topology parity and late-drum retraction tombstones. |
| `maillard_step_opt` | Cosine-annealed micro-batch gradient optimizer for caramelization index weights with L2 clipping, epoch fencing, and atomic staged-buffer wipe on rollback. |
| `scorch_anomaly_gate` | Cross-batch caramelization drift monitor, non-mutating preview isolation, overflow/underflow-safe peak-shifted risk weighting, outlier drum quarantine, and epoch-fenced resets. |
| `release_decision` | Sample-size-aware release adjudicator: releases only clean, sufficiently-sampled lots and holds under-powered or quarantined lots, returning per-drum evidence and a written rationale. Alerted roasts never train the formal model. |
| `roast_ckpt_store` | SQLite WAL checkpoint ledger (`roast_checkpoints`, `drum_revisions`, `retracted_roasts`) with optimistic version locking, idempotent batch keys, retraction logging, rollback, persisted release/model-applied state, and optional atomic JSON snapshot mirror. |
| `roast_parity_suite` | Six-mode parity verifier (`single`, `micro_batch`, `full_batch`, `shuffled`, `sharded`, `padded`), split-lot/whole-lot reconciliation under baseline offsets, end-to-end fault-replay audit, and `tracemalloc` bounded-memory benchmark. |

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`.

## HTTP API Endpoints

Start the standard-library `ThreadingHTTPServer` via `serve` and interact with JSON endpoints:

- `GET /healthz`: Liveness status with active checkpoint version and fencing epoch.
- `GET /routes`: Machine-readable catalog of registered routes.
- `POST /api/v1/roasts/ingest`: Ingest a multi-drum telemetry batch with optional `expected_version`, `causal_cutoff_ms`, `lot_key`, and `finalize_lot`. Micro-batches sharing a `lot_key` accumulate into one lot; the response carries `model_applied`, `isolated_drums`, and a `release_decision` receipt with the written RELEASE/HOLD rationale.
- `GET /api/v1/roasts/checkpoint`: Query the active checkpoint or historical state via `?version=<int>`.
- `POST /api/v1/roasts/rollback`: Roll back to `target_version` and monotonically advance the fencing epoch across downstream services, restoring the original release/hold posture.
- `POST /api/v1/roasts/verify`: Run six-mode parity (`{"mode": "parity"}`) or complete recovery audit (`{"mode": "fault_replay"}`).
- `POST /api/v1/roasts/reconcile`: Reconcile split micro-batch commits against one whole-batch commit, optionally applying a `baseline_offset`, and report bit-for-bit digest/weight parity.

## Configuration & Phase-2 Roadmap

Default runtime settings are stored in `config/defaults.json` covering intake bounds, midpoint scaling precision, radix bucket count, cosine annealing horizon, scorch quarantine limits, and SQLite WAL timeouts. See `docs/DESIGN.md` and `docs/SPEC.md` for full contracts and invariants.

Planned Phase-2 extension hooks:

1. Remote shard worker transport allowing distributed roaster floor gateways to submit pre-reduced `RadixShardAggregate` frames over persistent streams.
2. Multi-output sensory regression heads extending caramelization tracking to acidity balance and body development indices.
3. Versioned green-bean origin recipe registry binding roast curve targets per cultivar and moisture tier.

## Container Deployment

Optional container deployment exposes the HTTP service on host port `18574` mapped to container port `8000`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18574/healthz
```
