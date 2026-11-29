"""A small decoder-only Transformer that reuses one block for several passes."""

import argparse

import torch
from torch import Tensor, nn


class SharedDecoderBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, hidden: Tensor, causal_mask: Tensor) -> Tensor:
        normalized = self.attention_norm(hidden)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=False,
        )
        hidden = hidden + attended
        return hidden + self.mlp(self.mlp_norm(hidden))


class LoopedTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_sequence_length: int = 64,
        width: int = 64,
        heads: int = 4,
        num_loops: int = 3,
    ) -> None:
        super().__init__()
        if num_loops < 1:
            raise ValueError("num_loops must be at least 1")
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")

        self.max_sequence_length = max_sequence_length
        self.num_loops = num_loops
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(max_sequence_length, width)
        self.shared_block = SharedDecoderBlock(width, heads)
        self.output_norm = nn.LayerNorm(width)
        self.output_head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, input_ids: Tensor) -> Tensor:
        _, sequence_length = input_ids.shape
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds "
                f"maximum {self.max_sequence_length}"
            )

        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )

        for _ in range(self.num_loops):
            hidden = self.shared_block(hidden, causal_mask)

        return self.output_head(self.output_norm(hidden))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loops", type=int, default=3)
    args = parser.parse_args()

    model = LoopedTransformer(vocab_size=128, num_loops=args.loops)
    sample_tokens = torch.tensor([[1, 15, 42, 7]])
    logits = model(sample_tokens)
    print(f"input shape:  {tuple(sample_tokens.shape)}")
    print(f"logits shape: {tuple(logits.shape)}  # batch, positions, vocabulary")
    print(f"loop passes:  {model.num_loops}")
    print(f"parameters:   {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
