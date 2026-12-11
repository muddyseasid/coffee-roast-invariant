"""Unit tests for maillard_step_opt cosine-annealed gradient optimizer."""

from __future__ import annotations

import unittest
from decimal import Decimal

from coffee_roast_invariant.bean_lot_reducer import LotReductionSnapshot
from coffee_roast_invariant.maillard_step_opt import (
    MaillardStepOptService,
    OptimizerConfig,
)


class TestMaillardStepOpt(unittest.TestCase):
    """Verify cosine LR schedule, L2 clipping, micro-batch parity, and rollback wipe."""

    def _make_snapshot(
        self,
        epoch: int = 1,
        active_count: int = 10,
        weight_total: str = "150.0",
        grad_sums: tuple[str, str, str, str] = ("15.0", "-7.5", "30.0", "12.0"),
    ) -> LotReductionSnapshot:
        return LotReductionSnapshot(
            profile_epoch=epoch,
            active_count=active_count,
            retracted_count=0,
            weight_total=weight_total,
            caramelization_index="0.500000000000",
            mean_temp_z="0.100000000000",
            mean_airflow_z="-0.050000000000",
            mean_ror_z="0.020000000000",
            mean_crack_progress="0.150000000000",
            grad_vector=("0.1", "-0.05", "0.2", "0.08"),
            grad_sums=grad_sums,
            per_drum_caramel={"DRUM-A1": "0.500000000000"},
            per_drum_counts={"DRUM-A1": active_count},
            radix_merges=8,
            digest="test-digest",
        )

    def test_cosine_lr_decreases_monotonically_to_min_lr(self) -> None:
        opt = MaillardStepOptService(
            OptimizerConfig(base_lr="0.10", min_lr="0.01", cosine_horizon_steps=10)
        )
        lrs = [opt.cosine_lr(step) for step in range(11)]
        self.assertAlmostEqual(float(lrs[0]), 0.10, places=9)
        self.assertAlmostEqual(float(lrs[-1]), 0.01, places=9)
        for prev, curr in zip(lrs, lrs[1:]):
            self.assertGreaterEqual(prev, curr)

    def test_l2_gradient_clipping_caps_extreme_step(self) -> None:
        opt = MaillardStepOptService(OptimizerConfig(l2_clip_norm="1.0"))
        huge_snap = self._make_snapshot(
            weight_total="10.0",
            grad_sums=("60.0", "80.0", "0.0", "0.0"),
        )
        result = opt.apply_step(profile_epoch=1, snapshot=huge_snap)
        self.assertTrue(result.was_clipped)
        self.assertEqual(Decimal(result.raw_grad_norm), Decimal("10.000000000000"))
        self.assertEqual(Decimal(result.clipped_grad_norm), Decimal("1.000000000000"))

    def test_micro_batch_gradient_accumulation_matches_full_batch(self) -> None:
        full_opt = MaillardStepOptService(OptimizerConfig())
        full_snap = self._make_snapshot(
            active_count=20,
            weight_total="200.0",
            grad_sums=("24.0", "-12.0", "40.0", "16.0"),
        )
        res_full = full_opt.apply_step(profile_epoch=1, snapshot=full_snap)

        micro_opt = MaillardStepOptService(OptimizerConfig())
        part_a = self._make_snapshot(
            active_count=8,
            weight_total="80.0",
            grad_sums=("10.0", "-5.0", "15.0", "6.0"),
        )
        part_b = self._make_snapshot(
            active_count=12,
            weight_total="120.0",
            grad_sums=("14.0", "-7.0", "25.0", "10.0"),
        )
        micro_opt.stage_gradient(part_a)
        micro_opt.stage_gradient(part_b)
        res_micro = micro_opt.apply_step(profile_epoch=1)

        self.assertEqual(res_full.weights_after, res_micro.weights_after)
        self.assertEqual(res_full.weight_digest, res_micro.weight_digest)

    def test_rollback_wipes_staged_gradients_and_fences_epoch(self) -> None:
        opt = MaillardStepOptService(OptimizerConfig(), active_epoch=1)
        snap = self._make_snapshot(epoch=1)
        step1 = opt.apply_step(profile_epoch=1, snapshot=snap)
        opt.stage_gradient(snap)
        self.assertEqual(opt.staged_count, 1)

        restored = opt.reset_to_checkpoint(
            new_profile_epoch=2,
            step_index=step1.step_index,
            weights=step1.weights_after,
        )
        self.assertEqual(restored.profile_epoch, 2)
        self.assertEqual(restored.staged_micro_batches, 0)
        self.assertEqual(opt.staged_count, 0)

        with self.assertRaises(ValueError):
            opt.stage_gradient(snap)
        with self.assertRaises(ValueError):
            opt.apply_step(profile_epoch=1)

    def test_empty_step_is_no_op_and_preserves_weights(self) -> None:
        opt = MaillardStepOptService(OptimizerConfig(), active_epoch=1)
        before = opt.current_weights_tuple()
        res = opt.apply_step(profile_epoch=1)
        self.assertEqual(res.weights_after, before)
        self.assertEqual(res.step_index, 0)

    def test_clear_staged_and_invalid_weight_reset(self) -> None:
        opt = MaillardStepOptService(OptimizerConfig(), active_epoch=1)
        opt.stage_gradient(self._make_snapshot(epoch=1))
        self.assertEqual(opt.clear_staged(), 1)
        self.assertEqual(opt.staged_count, 0)
        with self.assertRaises(ValueError):
            opt.reset_to_checkpoint(2, 0, ("0.1", "0.2"))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
