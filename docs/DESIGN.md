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
caramel_curve_scale
        |
        v
bean_lot_reducer --------+
   |                     |
   v                     v
maillard_step_opt   scorch_anomaly_gate
   |                     |
   +----------+----------+
              |
              v
      pipeline.py  <---- roast_ckpt_store
              |
              v
      roast_parity_suite
              |
              v
     http_api.py / cli.py
```

## 3. Numerical & Determinism Architecture

### 3.1 Canonical Ordering & Radix Bucketing
Every accepted telemetry record is normalized to `(DRUM_ID, LOT_CODE, tick_ms)` and assigned a deterministic radix bucket via a SHA-256 prefix modulo `shard_radix`. Duplicate keys are resolved after deterministic tuple sorting so tie-breaking never depends on arrival sequence.

### 3.2 Midpoint-Anchored Shift-Invariant Scaling
Hot-air bean probes operate around high baseline offsets (or uncalibrated transducer offsets). `caramel_curve_scale` locates exact min-max midpoints in `Decimal(prec=28)` and subtracts the midpoint before computing mean offsets and variance. Shifting every temperature reading by an arbitrary constant baseline produces identical standardized scores without catastrophic cancellation. Constant or empty lots trigger explicit zero-variance and empty-lot guards, and extreme spikes pass through smooth bounded saturation.

### 3.3 Pairwise-Merge High-Precision Reduction
`bean_lot_reducer` stores scaled features per radix bucket keyed by `(drum_id, lot_code, tick_ms)`. Each bucket sorts keys canonically and folds sufficient statistics and weighted caramelization gradients via balanced binary pairwise addition in `Decimal(prec=28)`. Independent shard workers produce `RadixShardAggregate` values that merge into the exact same `LotReductionSnapshot` and SHA-256 digest as single-item, micro-batch, full-batch, shuffled, and padded runs.

### 3.4 Epoch-Fenced Optimization & Scorch Gating
`maillard_step_opt` accumulates weighted micro-batch gradient sums, clips combined gradients to an L2 norm bound, and applies a cosine-annealed learning rate. `scorch_anomaly_gate` monitors cross-batch caramelization drift against an EMA baseline, isolates outlier drums relative to the cross-drum median, and computes normalized drum risk weights using peak-shifted exponentials in `Decimal(prec=28)` so arbitrarily large positive or negative raw severities never overflow or underflow.

## 4. Transactional Persistence & Rollback Fencing

`roast_ckpt_store` persists checkpoints (`roast_checkpoints`), drum batch lineage (`drum_revisions`), and late-drum retractions (`retracted_roasts`) in SQLite WAL mode (`PRAGMA journal_mode=WAL`, `BEGIN IMMEDIATE`).

- **Optimistic Concurrency**: Writes validate both `expected_version` and `profile_epoch` against `ledger_meta`, rejecting stale writers with `VersionConflictError`.
- **Idempotency**: Re-submitting an existing `batch_key` with matching `payload_hash` returns the existing checkpoint without double-stepping the optimizer; reusing a `batch_key` with a mutated payload raises `IdempotencyConflictError`.
- **Atomic Rollback Fencing**: Rolling back to `target_version` marks newer checkpoints `ROLLED_BACK`, deactivates their `drum_revisions`, monotonically increments `active_epoch`, updates the optional atomic JSON mirror (`os.replace`), and propagates the new epoch across `caramel_curve_scale`, `bean_lot_reducer`, `maillard_step_opt` (wiping staged micro-batch accumulators), and `scorch_anomaly_gate` (clearing stale quarantines).

## 5. Phase-2 Extension Hooks

1. **Networked Shard Aggregator**: `RadixShardAggregate` is already self-contained and serializable so remote roaster edge gateways can submit shard summaries directly to `BeanLotReducerService.merge_aggregates`.
2. **Multi-Target Sensory Model**: `MaillardStepOptService` can be extended from a single 4-weight caramelization vector to multi-head sensory matrices while keeping the same cosine scheduler and epoch fencing contract.
3. **Origin Recipe Registry**: `ScaleConfig` and `ScorchGateConfig` can be bound dynamically to green-bean cultivar metadata loaded from a versioned recipe table.
