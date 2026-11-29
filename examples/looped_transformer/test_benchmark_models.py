import unittest

import torch

from benchmark_models import (
    AdaptiveLoopedTransformerRegressor,
    ConventionalTransformerRegressor,
    LinearRegressor,
    LoopedTransformerRegressor,
    MoETransformerRegressor,
)


class RegressionArchitectureTests(unittest.TestCase):
    def test_all_architectures_return_scalar_predictions(self) -> None:
        values = torch.randn(2, 5, 3)
        models = (
            LinearRegressor(sequence_length=5, input_features=3),
            ConventionalTransformerRegressor(5, 3, width=16, heads=4, depth=2),
            LoopedTransformerRegressor(5, 3, width=16, heads=4, num_loops=2),
            MoETransformerRegressor(5, 3, width=16, heads=4, depth=2),
        )

        for model in models:
            with self.subTest(model=type(model).__name__):
                predictions, auxiliary_loss = model(values)
                self.assertEqual(tuple(predictions.shape), (2,))
                self.assertEqual(auxiliary_loss.ndim, 0)

    def test_looping_shares_parameters_instead_of_copying_blocks(self) -> None:
        one_pass = LoopedTransformerRegressor(5, 3, width=16, heads=4, num_loops=1)
        four_passes = LoopedTransformerRegressor(5, 3, width=16, heads=4, num_loops=4)

        self.assertEqual(
            sum(parameter.numel() for parameter in one_pass.parameters()),
            sum(parameter.numel() for parameter in four_passes.parameters()),
        )

    def test_moe_routes_through_top_k_experts_and_has_trainable_router(self) -> None:
        model = MoETransformerRegressor(
            5,
            3,
            width=16,
            heads=4,
            depth=1,
            experts=4,
            top_k=2,
        )
        predictions, balance_loss = model(torch.randn(2, 5, 3))
        (predictions.square().mean() + balance_loss).backward()

        self.assertIsNotNone(model.blocks[0].router.weight.grad)
        self.assertGreater(balance_loss.item(), 0)

    def test_adaptive_model_learns_with_soft_halting_and_respects_maximum(self) -> None:
        model = AdaptiveLoopedTransformerRegressor(
            5,
            3,
            width=16,
            heads=4,
            min_loops=1,
            max_loops=3,
        )
        values = torch.randn(2, 5, 3)
        predictions, expected_loops = model(values)
        (predictions.square().mean() + 0.001 * expected_loops).backward()

        self.assertEqual(tuple(predictions.shape), (2,))
        self.assertGreaterEqual(expected_loops.item(), 1)
        self.assertLessEqual(expected_loops.item(), 3)
        self.assertIsNotNone(model.halting_head.weight.grad)

        model.eval()
        with torch.no_grad():
            model.halting_head.weight.zero_()
            model.halting_head.bias.fill_(100)
            _, early_loops = model(values[:1])
        self.assertEqual(early_loops.item(), 1)

    def test_adaptive_inference_obeys_minimum_and_maximum_loop_guardrails(self) -> None:
        model = AdaptiveLoopedTransformerRegressor(
            5,
            3,
            width=16,
            heads=4,
            min_loops=2,
            max_loops=3,
        )
        model.eval()
        values = torch.randn(1, 5, 3)

        with torch.no_grad():
            model.halting_head.weight.zero_()
            model.halting_head.bias.fill_(100)
            _, minimum_loops = model(values)
            model.halting_head.bias.fill_(-100)
            _, maximum_loops = model(values)

        self.assertEqual(minimum_loops.item(), 2)
        self.assertEqual(maximum_loops.item(), 3)

    def test_adaptive_model_rejects_invalid_loop_bounds(self) -> None:
        with self.assertRaisesRegex(ValueError, "loop bounds"):
            AdaptiveLoopedTransformerRegressor(
                5,
                3,
                min_loops=0,
                max_loops=3,
            )


if __name__ == "__main__":
    unittest.main()
