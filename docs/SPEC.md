# Technical Specification: coffee-roast-invariant

## 1. Runtime Constraints

- **Python Runtime**: Python 3.11+ standard library only; zero external dependencies.
- **Persistence**: Built-in `sqlite3` configured with `PRAGMA journal_mode=WAL` (for file-backed ledgers), `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`, and explicit `BEGIN IMMEDIATE` write transactions. Optional atomic JSON snapshot mirror via temporary file write and `os.replace`.
- **Precision**: High-precision `decimal.Decimal` arithmetic with `prec=28` and `ROUND_HALF_EVEN` canonical quantization to 12 decimal places (`0.000000000001`) for digest and checkpoint fields.

## 2. Behavioral Invariants

1. **Six-Mode Batch Parity**: Single-item staging, micro-batch staging, full-batch ingestion, shuffled arrival order, independent radix-sharded map-reduce, and padded/idle/non-finite polluted streams must yield identical `caramelization_index`, `reduction_digest`, `final_weights`, `weight_digest`, and `quarantined_drums`.
2. **Causal Profile Isolation**: When `causal_cutoff_ms` is configured, telemetry with `tick_ms > causal_cutoff_ms` is excluded before anchor fitting so future roast phases cannot leak into earlier scaling statistics.
3. **Baseline Shift Invariance**: Adding a large constant offset (e.g., `+1e8` or `+1e9`) to bean temperatures leaves midpoint-centered standard deviations and standardized features invariant within `< 1e-7`.
4. **Zero-Variance & Empty-Lot Safety**: Constant features emit `0` standardized values without division-by-zero; empty lots return neutral empty snapshots without raising.
5. **Extreme-Score Normalization Safety**: `ScorchAnomalyGateService.safe_normalized_weights` must produce finite probabilities in `[0, 1]` summing to `1.0` even when raw severities span `[-1200, +1200]`.
6. **Late-Drum Retraction**: Retracting a drum or lot removes its active samples, records a ledger entry in `retracted_roasts`, deactivates matching `drum_revisions`, and installs an epoch tombstone preventing re-ingestion of late duplicates.
7. **Atomic Cross-Module Rollback**: Rolling back to version `V` advances `profile_epoch` monotonically, restores weights and step index to version `V`, clears uncommitted optimizer gradient buffers, clears scorch quarantine state, and rejects stale-epoch requests across scaler, reducer, optimizer, and scorch gate.

## 3. CLI & HTTP Contract

### CLI Subcommands
- `python3 -m coffee_roast_invariant demo [--items N] [--seed S] [--db PATH]`
- `python3 -m coffee_roast_invariant bench [--items N] [--batches B] [--seed S]`
- `python3 -m coffee_roast_invariant fault-replay [--db PATH]`
- `python3 -m coffee_roast_invariant serve [--host H] [--port P] [--db PATH] [--mirror PATH]`

### HTTP Status Codes
- `200 OK`: Successful query, ingestion, idempotent replay, rollback, or parity verification.
- `400 Bad Request`: Malformed JSON body or missing required fields.
- `404 Not Found`: Unknown route or nonexistent checkpoint version.
- `409 Conflict`: `VersionConflictError` (stale optimistic lock/epoch) or `IdempotencyConflictError` (same `batch_key` with mismatched payload hash).

## 4. Phase-2 Evolution Boundaries

The following capabilities are intentionally scoped for Phase-2 without blocking Phase-1 invariants:
- External transport framing (HTTP/2 or TCP streams) for shipping `RadixShardAggregate` objects across hosts.
- Multi-head aroma/acidity regression models alongside caramelization index estimation.
- Dynamic per-cultivar target curve profiles loaded at runtime.
