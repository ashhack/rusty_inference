import unittest

import torch

from benchmark_models import (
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


if __name__ == "__main__":
    unittest.main()
