import unittest

import torch

from looped_transformer import LoopedTransformer


class LoopedTransformerTests(unittest.TestCase):
    def test_returns_a_logit_vector_for_each_input_position(self) -> None:
        model = LoopedTransformer(vocab_size=32, width=16, heads=4, num_loops=2)
        logits = model(torch.tensor([[1, 2, 3], [4, 5, 6]]))

        self.assertEqual(tuple(logits.shape), (2, 3, 32))

    def test_reuses_one_block_for_each_loop_pass(self) -> None:
        model = LoopedTransformer(vocab_size=32, width=16, heads=4, num_loops=3)
        calls = 0

        def count_passes(*_: object) -> None:
            nonlocal calls
            calls += 1

        hook = model.shared_block.register_forward_hook(count_passes)
        model(torch.tensor([[1, 2, 3]]))
        hook.remove()

        self.assertEqual(calls, 3)

    def test_causal_mask_prevents_future_tokens_affecting_earlier_logits(self) -> None:
        torch.manual_seed(0)
        model = LoopedTransformer(vocab_size=32, width=16, heads=4, num_loops=2)
        model.eval()
        first = model(torch.tensor([[1, 2, 3]]))
        changed_future = model(torch.tensor([[1, 2, 9]]))

        torch.testing.assert_close(first[:, :2], changed_future[:, :2])

    def test_rejects_sequences_longer_than_configured_limit(self) -> None:
        model = LoopedTransformer(
            vocab_size=32,
            max_sequence_length=2,
            width=16,
            heads=4,
        )

        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            model(torch.tensor([[1, 2, 3]]))


if __name__ == "__main__":
    unittest.main()
