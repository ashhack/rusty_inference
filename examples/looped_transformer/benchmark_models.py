"""Small sequence-regression models for the architecture comparison demo."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LinearRegressor(nn.Module):
    def __init__(self, sequence_length: int, input_features: int) -> None:
        super().__init__()
        self.output = nn.Linear(sequence_length * input_features, 1)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        predictions = self.output(values.flatten(start_dim=1)).squeeze(-1)
        return predictions, values.new_zeros(())


class EncoderBlock(nn.Module):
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

    def forward(self, hidden: Tensor) -> Tensor:
        normalized = self.attention_norm(hidden)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        hidden = hidden + attended
        return hidden + self.mlp(self.mlp_norm(hidden))


class ConventionalTransformerRegressor(nn.Module):
    def __init__(
        self,
        sequence_length: int,
        input_features: int,
        width: int = 32,
        heads: int = 4,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_features, width)
        self.position_embedding = nn.Parameter(torch.randn(1, sequence_length, width) * 0.02)
        self.blocks = nn.ModuleList(EncoderBlock(width, heads) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.input_projection(values) + self.position_embedding[:, : values.size(1)]
        for block in self.blocks:
            hidden = block(hidden)
        pooled = self.output_norm(hidden).mean(dim=1)
        return self.output(pooled).squeeze(-1), values.new_zeros(())


class LoopedTransformerRegressor(nn.Module):
    def __init__(
        self,
        sequence_length: int,
        input_features: int,
        width: int = 32,
        heads: int = 4,
        num_loops: int = 2,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_features, width)
        self.position_embedding = nn.Parameter(torch.randn(1, sequence_length, width) * 0.02)
        self.shared_block = EncoderBlock(width, heads)
        self.num_loops = num_loops
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.input_projection(values) + self.position_embedding[:, : values.size(1)]
        for _ in range(self.num_loops):
            hidden = self.shared_block(hidden)
        pooled = self.output_norm(hidden).mean(dim=1)
        return self.output(pooled).squeeze(-1), values.new_zeros(())


class AdaptiveLoopedTransformerRegressor(nn.Module):
    """A shared-block regressor with learned, bounded sequence-level halting."""

    def __init__(
        self,
        sequence_length: int,
        input_features: int,
        width: int = 32,
        heads: int = 4,
        min_loops: int = 1,
        max_loops: int = 4,
        halt_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if min_loops < 1 or max_loops < min_loops:
            raise ValueError("loop bounds must satisfy 1 <= min_loops <= max_loops")
        if not 0 < halt_threshold < 1:
            raise ValueError("halt_threshold must be between 0 and 1")

        self.input_projection = nn.Linear(input_features, width)
        self.position_embedding = nn.Parameter(torch.randn(1, sequence_length, width) * 0.02)
        self.shared_block = EncoderBlock(width, heads)
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)
        self.halting_head = nn.Linear(width, 1)
        self.min_loops = min_loops
        self.max_loops = max_loops
        self.halt_threshold = halt_threshold

    def _embed(self, values: Tensor) -> Tensor:
        return self.input_projection(values) + self.position_embedding[:, : values.size(1)]

    def _pooled(self, hidden: Tensor) -> Tensor:
        return self.output_norm(hidden).mean(dim=1)

    def training_trace(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Return every pass prediction and halt logit for supervised halting."""
        hidden = self._embed(values)
        predictions = []
        halt_logits = []
        for _ in range(self.max_loops):
            hidden = self.shared_block(hidden)
            pooled = self._pooled(hidden)
            predictions.append(self.output(pooled).squeeze(-1))
            halt_logits.append(self.halting_head(pooled).squeeze(-1))
        return torch.stack(predictions, dim=1), torch.stack(halt_logits, dim=1)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        if self.training:
            return self._soft_halting_forward(values)
        return self._bounded_inference_forward(values)

    def _soft_halting_forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        predictions, halt_logits = self.training_trace(values)
        survival = values.new_ones(values.size(0))
        weighted_predictions = values.new_zeros(values.size(0))
        expected_loops = values.new_zeros(values.size(0))

        for loop_index in range(1, self.max_loops + 1):
            if loop_index < self.min_loops:
                halt_probability = values.new_zeros(values.size(0))
            elif loop_index == self.max_loops:
                halt_probability = values.new_ones(values.size(0))
            else:
                halt_probability = halt_logits[:, loop_index - 1].sigmoid()

            halt_weight = survival * halt_probability
            weighted_predictions = (
                weighted_predictions + halt_weight * predictions[:, loop_index - 1]
            )
            expected_loops = expected_loops + halt_weight * loop_index
            survival = survival * (1 - halt_probability)

        return weighted_predictions, expected_loops.mean()

    def _bounded_inference_forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self._embed(values)
        active = torch.ones(values.size(0), dtype=torch.bool, device=values.device)
        loop_counts = torch.zeros(values.size(0), device=values.device)
        predictions = values.new_zeros(values.size(0))

        for loop_index in range(1, self.max_loops + 1):
            updated = self.shared_block(hidden)
            hidden = torch.where(active[:, None, None], updated, hidden)
            pooled = self._pooled(hidden)
            current_predictions = self.output(pooled).squeeze(-1)
            predictions = torch.where(active, current_predictions, predictions)
            loop_counts = torch.where(active, loop_index, loop_counts)

            should_halt = torch.zeros_like(active)
            if loop_index >= self.min_loops:
                halt_probability = self.halting_head(pooled).sigmoid().squeeze(-1)
                should_halt = halt_probability >= self.halt_threshold
            if loop_index == self.max_loops:
                should_halt = torch.ones_like(active)

            active = active & ~should_halt
            if not active.any():
                break

        return predictions, loop_counts


class MoEEncoderBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= experts:
            raise ValueError("top_k must be between 1 and experts")
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(width)
        self.router = nn.Linear(width, experts)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, 4 * width),
                nn.GELU(),
                nn.Linear(4 * width, width),
            )
            for _ in range(experts)
        )
        self.top_k = top_k
        self.expert_count = experts

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normalized = self.attention_norm(hidden)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        hidden = hidden + attended

        tokens = self.mlp_norm(hidden).reshape(-1, hidden.size(-1))
        probabilities = self.router(tokens).softmax(dim=-1)
        top_probabilities, top_experts = probabilities.topk(self.top_k, dim=-1)
        expert_output = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            token_indices, choice_indices = torch.where(top_experts == expert_index)
            if token_indices.numel() == 0:
                continue
            updates = expert(tokens[token_indices]) * top_probabilities[
                token_indices, choice_indices, None
            ]
            expert_output.index_add_(0, token_indices, updates)

        expert_output = expert_output.view_as(hidden)
        assignments = F.one_hot(top_experts, self.expert_count).float().mean(dim=(0, 1))
        importance = probabilities.mean(dim=0)
        balance_loss = self.expert_count * torch.sum(assignments * importance) / self.top_k
        return hidden + expert_output, balance_loss


class MoETransformerRegressor(nn.Module):
    def __init__(
        self,
        sequence_length: int,
        input_features: int,
        width: int = 32,
        heads: int = 4,
        depth: int = 2,
        experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_features, width)
        self.position_embedding = nn.Parameter(torch.randn(1, sequence_length, width) * 0.02)
        self.blocks = nn.ModuleList(
            MoEEncoderBlock(width, heads, experts, top_k) for _ in range(depth)
        )
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.input_projection(values) + self.position_embedding[:, : values.size(1)]
        balance_losses = []
        for block in self.blocks:
            hidden, balance_loss = block(hidden)
            balance_losses.append(balance_loss)
        pooled = self.output_norm(hidden).mean(dim=1)
        return self.output(pooled).squeeze(-1), torch.stack(balance_losses).mean()
