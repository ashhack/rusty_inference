"""Train a bounded adaptive-depth looped Transformer and fixed-depth baselines."""

import argparse
import json
import random
import time
from pathlib import Path
from collections.abc import Callable

import torch
from torch import Tensor, nn

from benchmark_models import AdaptiveLoopedTransformerRegressor, LoopedTransformerRegressor
from train_and_compare import (
    BATCH_SIZE,
    DEPTH,
    EPOCHS,
    FEATURE_COUNT,
    HEADS,
    SEED,
    SEQUENCE_LENGTH,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    WIDTH,
    make_dataset,
    save_loss_plot,
)

MIN_LOOPS = 1
MAX_LOOPS = 4
HALT_THRESHOLD = 0.5
PONDER_WEIGHT = 1.5e-3
HALTING_LOSS_WEIGHT = 0.1


def evaluate(model: nn.Module, values: Tensor, targets: Tensor) -> tuple[float, float]:
    model.eval()
    with torch.inference_mode():
        predictions, loop_statistic = model(values)
        mse = nn.functional.mse_loss(predictions, targets).item()
    return mse, loop_statistic.float().mean().item()


def measure_validation_latency(
    model: nn.Module,
    values: Tensor,
    device: torch.device,
    sample_count: int = 50,
) -> dict[str, float]:
    model.eval()
    samples = values[:sample_count].to(device)
    latencies = []
    with torch.inference_mode():
        for _ in range(5):
            model(samples[:1])
        for sample in samples:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            model(sample.unsqueeze(0))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000)
    ordered = sorted(latencies)
    return {
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[min(int(0.95 * len(ordered)), len(ordered) - 1)],
    }


def train_model(
    model: nn.Module,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    device: torch.device,
    epochs: int,
    ponder_weight: float,
) -> tuple[dict[str, list[float]], float]:
    train_values, train_targets = (tensor.to(device) for tensor in train)
    validation_values, validation_targets = (tensor.to(device) for tensor in validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = {"train": [], "validation": [], "validation_loops": []}
    started = time.perf_counter()

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(train_values.size(0), device=device)
        epoch_mse = 0.0
        for indices in permutation.split(BATCH_SIZE):
            batch_values = train_values[indices]
            batch_targets = train_targets[indices]
            if isinstance(model, AdaptiveLoopedTransformerRegressor):
                step_predictions, halt_logits = model.training_trace(batch_values)
                step_errors = (step_predictions - batch_targets[:, None]).square()
                candidate_steps = torch.arange(
                    model.min_loops,
                    model.max_loops + 1,
                    device=device,
                )
                step_costs = ponder_weight * (candidate_steps - model.min_loops)
                best_steps = (step_errors[:, model.min_loops - 1 :] + step_costs).argmin(
                    dim=1
                ) + model.min_loops
                halt_steps = torch.arange(
                    model.min_loops,
                    model.max_loops,
                    device=device,
                )
                halt_targets = (best_steps[:, None] == halt_steps[None, :]).float()
                halt_loss = nn.functional.binary_cross_entropy_with_logits(
                    halt_logits[:, model.min_loops - 1 : model.max_loops - 1],
                    halt_targets,
                )
                mse = step_errors.mean()
                loss = mse + HALTING_LOSS_WEIGHT * halt_loss
            else:
                predictions, _ = model(batch_values)
                mse = nn.functional.mse_loss(predictions, batch_targets)
                loss = mse
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_mse += mse.detach().item() * indices.numel()

        validation_mse, validation_loops = evaluate(
            model,
            validation_values,
            validation_targets,
        )
        if not isinstance(model, AdaptiveLoopedTransformerRegressor):
            validation_loops = model.num_loops
        history["train"].append(epoch_mse / train_values.size(0))
        history["validation"].append(validation_mse)
        history["validation_loops"].append(validation_loops)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return history, time.perf_counter() - started


def model_factories() -> dict[str, Callable[[], nn.Module]]:
    return {
        "fixed_2_loops": lambda: LoopedTransformerRegressor(
            SEQUENCE_LENGTH,
            FEATURE_COUNT,
            width=WIDTH,
            heads=HEADS,
            num_loops=2,
        ),
        "fixed_4_loops": lambda: LoopedTransformerRegressor(
            SEQUENCE_LENGTH,
            FEATURE_COUNT,
            width=WIDTH,
            heads=HEADS,
            num_loops=MAX_LOOPS,
        ),
        "adaptive_1_to_4": lambda: AdaptiveLoopedTransformerRegressor(
            SEQUENCE_LENGTH,
            FEATURE_COUNT,
            width=WIDTH,
            heads=HEADS,
            min_loops=MIN_LOOPS,
            max_loops=MAX_LOOPS,
            halt_threshold=HALT_THRESHOLD,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--ponder-weight", type=float, default=PONDER_WEIGHT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.ponder_weight < 0:
        parser.error("--ponder-weight cannot be negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    train = make_dataset(TRAIN_SIZE, SEED)
    validation = make_dataset(VALIDATION_SIZE, SEED + 1)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    histories: dict[str, dict[str, list[float]]] = {}
    results = {}
    for name, factory in model_factories().items():
        torch.manual_seed(SEED)
        model = factory().to(device)
        history, training_seconds = train_model(
            model,
            train,
            validation,
            device,
            args.epochs,
            args.ponder_weight,
        )
        histories[name] = history
        average_loops = history["validation_loops"][-1]
        if isinstance(model, AdaptiveLoopedTransformerRegressor):
            with torch.inference_mode():
                _, loop_counts = model(validation[0].to(device))
            loop_histogram = torch.bincount(
                loop_counts.to(torch.int64).cpu(),
                minlength=MAX_LOOPS + 1,
            )[MIN_LOOPS : MAX_LOOPS + 1].tolist()
        else:
            loop_histogram = [0] * (MAX_LOOPS - MIN_LOOPS + 1)
            loop_histogram[model.num_loops - MIN_LOOPS] = VALIDATION_SIZE
        active_latency = measure_validation_latency(model, validation[0], device)
        model.to("cpu")
        cpu_latency = measure_validation_latency(model, validation[0], torch.device("cpu"))
        fixed_loops = getattr(model, "num_loops", None)
        with torch.inference_mode():
            example_prediction, example_loop_metric = model(validation[0][:1])
        example_loops = (
            fixed_loops
            if fixed_loops is not None
            else int(example_loop_metric.item())
        )
        results[name] = {
            "validation_mse": history["validation"][-1],
            "average_validation_loops": average_loops if fixed_loops is None else fixed_loops,
            "validation_loop_histogram": loop_histogram,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_seconds": training_seconds,
            "active_device_batch_1_latency": active_latency,
            "cpu_batch_1_latency": cpu_latency,
            "example_prediction": example_prediction.item(),
            "example_loops": example_loops,
        }
        print(
            f"{name:16} validation MSE={results[name]['validation_mse']:.6f}  "
            f"average loops={results[name]['average_validation_loops']:.2f}  "
            f"parameters={results[name]['parameters']:,}  "
            f"{device.type.upper()} batch-1 p50={active_latency['p50_ms']:.3f}ms"
        )

    save_loss_plot(output_dir / "adaptive_halting_curves.png", histories)
    with (output_dir / "adaptive_halting_metrics.json").open("w") as metrics_file:
        json.dump(
            {
                "device_used_for_training": str(device),
                "seed": SEED,
                "epochs": args.epochs,
                "min_loops": MIN_LOOPS,
                "max_loops": MAX_LOOPS,
                "halt_threshold": HALT_THRESHOLD,
                "ponder_weight": args.ponder_weight,
                "halting_loss_weight": HALTING_LOSS_WEIGHT,
                "results": results,
                "history": histories,
            },
            metrics_file,
            indent=2,
        )

    ranking = sorted(results.items(), key=lambda item: item[1]["validation_mse"])
    print(f"\nLowest validation MSE: {ranking[0][0]}")
    print(f"Example target: {validation[1][0].item():.4f}")
    for name, result in results.items():
        print(
            f"  {name:16} prediction={result['example_prediction']:.4f}  "
            f"loops={result['example_loops']}"
        )
    print(f"Loss curves: {output_dir / 'adaptive_halting_curves.png'}")
    print(f"Metrics:     {output_dir / 'adaptive_halting_metrics.json'}")


if __name__ == "__main__":
    main()
