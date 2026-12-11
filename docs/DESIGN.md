# System Design: coffee-roast-invariant

## 1. Domain Context

Industrial hot-air coffee bean roasteries run multiple roasting drums simultaneously across distinct green-bean lots. Bean probe thermometers, exhaust airflow dampers, rate-of-rise estimators, and first-crack event timers report asynchronous micro-batches that arrive out of order, carry idle-drum or padded frames, or occasionally suffer thermocouple drift requiring post-hoc drum retraction.

`coffee-roast-invariant` ensures that batch caramelization estimates, model gradient steps, scorch alerts, and persisted checkpoints remain bit-for-bit deterministic regardless of micro-batch size, arrival order, radix sharding, or padded sentinel noise.

## 2. Module Dependency Graph

All seven domain subpackages are isolated under `src/coffee_roast_invariant/` and interact strictly through their public contracts and services in an acyclic graph:

```text
roaster_drum_intake
        |
        v
caramel_curve_scale (ScaleAnchorAccumulator: cross-micro-batch whole-lot anchor)
        |
        v
bean_lot_reducer --------+
   |                     |
   v                     v
maillard_step_opt   scorch_anomaly_gate (preview isolation, no model pollution)
   |                     |
   +----------+----------+
              |
              v
      release_decision (sample-size-aware RELEASE / HOLD with written basis)
              |
              v
      pipeline.py  <---- roast_ckpt_store
              |
              v
      roast_parity_suite (six-mode parity + split/whole reconciliation)
              |
              v
     http_api.py / cli.py
```

## 3. Numerical & Determinism Architecture

### 3.1 Canonical Ordering & Radix Bucketing
Every accepted telemetry record is normalized to `(DRUM_ID, LOT_CODE, tick_ms)` and assigned a deterministic radix bucket via a SHA-256 prefix modulo `shard_radix`. Duplicate keys are resolved after deterministic tuple sorting so tie-breaking never depends on arrival sequence.

### 3.2 Midpoint-Anchored Shift-Invariant Scaling
Hot-air bean probes operate around high baseline offsets (or uncalibrated transducer offsets). `caramel_curve_scale` locates exact min-max midpoints in `Decimal(prec=28)` and subtracts the midpoint before computing mean offsets and variance. Shifting every temperature reading by an arbitrary constant baseline produces identical standardized scores without catastrophic cancellation. Constant or empty lots trigger explicit zero-variance and empty-lot guards, and extreme spikes pass through smooth bounded saturation.

A `ScaleAnchorAccumulator` folds micro-batches sharing a `lot_key`, retaining the lot's observations and running extrema. `build_partial_anchor` gives intermediate commits an O(batch-size) anchor over only their own window, while the lot-final `build_anchor` materializes one whole-lot anchor using the same balanced pairwise-merge summation as a full-batch fit. Re-transforming all retained samples against that final anchor makes split-lot and whole-lot features bit-for-bit identical, regardless of micro-batch boundaries or baseline offset.

### 3.5 Alert Isolation and Release Adjudication
The scorch gate exposes a non-mutating `preview_snapshot` so the pipeline can detect scorched drums before any formal-model side effect. Freshly flagged drums are installed as epoch tombstones; the lot is re-reduced over clean samples and the optimizer records a `noop_step`, leaving weights, step index, gradient buffers, and the gate EMA baseline untouched. A separate, dependency-light `release_decision` service reads only the gate verdict and sample coverage to adjudicate `RELEASE` versus `HOLD`. Under-powered lots (fewer than `min_release_samples`) and lots carrying quarantined drums or excessive quarantined risk share are held, and every verdict is returned with per-drum evidence and a written rationale. Alerted roasts therefore quarantine and hold without ever training the production model.

### 3.3 Pairwise-Merge High-Precision Reduction
`bean_lot_reducer` stores scaled features per radix bucket keyed by `(drum_id, lot_code, tick_ms)`. Each bucket sorts keys canonically and folds sufficient statistics and weighted caramelization gradients via balanced binary pairwise addition in `Decimal(prec=28)`. Independent shard workers produce `RadixShardAggregate` values that merge into the exact same `LotReductionSnapshot` and SHA-256 digest as single-item, micro-batch, full-batch, shuffled, and padded runs.

### 3.4 Epoch-Fenced Optimization & Scorch Gating
`maillard_step_opt` accumulates weighted micro-batch gradient sums, clips combined gradients to an L2 norm bound, and applies a cosine-annealed learning rate. `scorch_anomaly_gate` monitors cross-batch caramelization drift against an EMA baseline, isolates outlier drums relative to the cross-drum median, and computes normalized drum risk weights using peak-shifted exponentials in `Decimal(prec=28)` so arbitrarily large positive or negative raw severities never overflow or underflow.

## 4. Transactional Persistence & Rollback Fencing

`roast_ckpt_store` persists checkpoints (`roast_checkpoints`), drum batch lineage (`drum_revisions`), and late-drum retractions (`retracted_roasts`) in SQLite WAL mode (`PRAGMA journal_mode=WAL`, `BEGIN IMMEDIATE`).

- **Optimistic Concurrency**: Writes validate both `expected_version` and `profile_epoch` against `ledger_meta`, rejecting stale writers with `VersionConflictError`.
- **Idempotency**: Re-submitting an existing `batch_key` with matching `payload_hash` returns the existing checkpoint without double-stepping the optimizer; reusing a `batch_key` with a mutated payload raises `IdempotencyConflictError`.
- **Atomic Rollback Fencing**: Rolling back to `target_version` marks newer checkpoints `ROLLED_BACK`, deactivates their `drum_revisions`, monotonically increments `active_epoch`, updates the optional atomic JSON mirror (`os.replace`), and propagates the new epoch across `caramel_curve_scale`, `bean_lot_reducer`, `maillard_step_opt` (wiping staged micro-batch accumulators), and `scorch_anomaly_gate` (clearing stale quarantines). The pipeline then re-arms the quarantines recorded on the restored checkpoint and returns the persisted release decision, so rollback reinstates the original release/hold posture rather than silently dropping an in-force quarantine. Checkpoint rows additionally persist `model_applied`, `drift_alert`, and the release decision/confidence/rationale, with idempotent `ALTER TABLE` migration for pre-existing ledgers.

## 5. Phase-2 Extension Hooks

1. **Networked Shard Aggregator**: `RadixShardAggregate` is already self-contained and serializable so remote roaster edge gateways can submit shard summaries directly to `BeanLotReducerService.merge_aggregates`.
2. **Multi-Target Sensory Model**: `MaillardStepOptService` can be extended from a single 4-weight caramelization vector to multi-head sensory matrices while keeping the same cosine scheduler and epoch fencing contract.
3. **Origin Recipe Registry**: `ScaleConfig` and `ScorchGateConfig` can be bound dynamically to green-bean cultivar metadata loaded from a versioned recipe table.
