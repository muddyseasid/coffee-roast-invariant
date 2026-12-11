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
8. **Alerted-Roast Model Isolation**: A roast whose drums trigger the scorch gate (cross-drum outlier or extreme caramelization) is previewed without mutating gate baseline or optimizer state. Isolated drums are tombstoned and re-reduced on the clean sample set; the formal optimizer takes a `noop_step` (weights and step index unchanged) and the gate EMA baseline never moves, so alerted roasts cannot train the production model.
9. **Split-Lot / Whole-Lot Reconciliation**: Micro-batches sharing a `lot_key` accumulate into one cross-batch `ScaleAnchorAccumulator` and one lot reduction; intermediate commits are model-neutral and the final commit re-transforms every retained sample against the single whole-lot anchor. Any chunking (single-item through whole-lot) yields identical `reduction_digest`, `caramelization_index`, and optimizer weights, including under large bean-temperature baseline offsets (`+1e8`/`+1e9`) with unchanged airflow.
10. **Sample-Size-Aware Release Adjudication**: A lot is released only when it is both clean and sufficiently sampled. Tiny clean lots are `HOLD` (`INSUFFICIENT_SAMPLES`) rather than silently released; quarantined drums, excessive quarantined risk share, or high mean quarantined risk also force a `HOLD`. The receipt always carries the machine-readable `decision`, `confidence`, evidence per drum, and a written `rationale`.
11. **Thousand-Point Budget**: A single 1000-point ingest stays within the legacy time and memory envelope (measured ≈100 ms and ≈1.7 MiB peak); anchor statistics and retained lot samples are bounded O(n), and intermediate micro-batch commits are O(batch size), never O(accumulated lot).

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

### Ingest Lot Semantics
`POST /api/v1/roasts/ingest` accepts optional `lot_key` and `finalize_lot` fields:
- Requests without `lot_key` keep the historical standalone per-batch behavior.
- Requests sharing a `lot_key` accumulate telemetry across calls; set `finalize_lot:false` on intermediate micro-batches and `finalize_lot:true` on the last one. Intermediate checkpoints are model-neutral (`model_applied:false`); the finalizing commit performs the single optimizer step and the authoritative release adjudication.
- The response includes `model_applied`, `isolated_drums`, and a `release_decision` object (`decision`, `confidence`, `rationale_codes`, written `rationale`, and per-drum `evidence`).
- `POST /api/v1/roasts/reconcile` runs the split-versus-whole reconciliation (optionally with a `baseline_offset`) and reports whether the digests and weights match bit-for-bit.

## 4. Phase-2 Evolution Boundaries

The following capabilities are intentionally scoped for Phase-2 without blocking Phase-1 invariants:
- External transport framing (HTTP/2 or TCP streams) for shipping `RadixShardAggregate` objects across hosts.
- Multi-head aroma/acidity regression models alongside caramelization index estimation.
- Dynamic per-cultivar target curve profiles loaded at runtime.
