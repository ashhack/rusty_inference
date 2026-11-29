"""Train and compare toy regression models on the same generated dataset."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from torch import Tensor, nn

from benchmark_models import (
    ConventionalTransformerRegressor,
    LinearRegressor,
    LoopedTransformerRegressor,
    MoETransformerRegressor,
)

SEQUENCE_LENGTH = 8
FEATURE_COUNT = 4
TRAIN_SIZE = 512
VALIDATION_SIZE = 160
WIDTH = 32
HEADS = 4
DEPTH = 2
EPOCHS = 30
BATCH_SIZE = 64
SEED = 23


def make_dataset(count: int, seed: int) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(count, SEQUENCE_LENGTH, FEATURE_COUNT, generator=generator)
    per_position = (
        torch.tanh(1.2 * values[:, :, 0])
        + 0.6 * values[:, :, 1] * values[:, :, 2]
        + 0.25 * values[:, :, 3].square()
    )
    targets = per_position.mean(dim=1)
    return values, targets


def save_dataset(
    path: Path,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
) -> None:
    columns = [
        f"x_{position}_{feature}"
        for position in range(SEQUENCE_LENGTH)
        for feature in range(FEATURE_COUNT)
    ]
    with path.open("w", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(["split", *columns, "target"])
        for split, (values, targets) in (("train", train), ("validation", validation)):
            for row, target in zip(values.tolist(), targets.tolist(), strict=True):
                writer.writerow(
                    [split, *(value for position in row for value in position), target]
                )


def make_models() -> dict[str, nn.Module]:
    return {
        "linear": LinearRegressor(SEQUENCE_LENGTH, FEATURE_COUNT),
        "conventional": ConventionalTransformerRegressor(
            SEQUENCE_LENGTH,
            FEATURE_COUNT,
            width=WIDTH,
            heads=HEADS,
            depth=DEPTH,
        ),
        "looped": LoopedTransformerRegressor(
            SEQUENCE_LENGTH,
            FEATURE_COUNT,
            width=WIDTH,
            heads=HEADS,
            num_loops=DEPTH,
        ),
        "moe": MoETransformerRegressor(
            SEQUENCE_LENGTH,
            FEATURE_COUNT,
            width=WIDTH,
            heads=HEADS,
            depth=DEPTH,
            experts=4,
            top_k=2,
        ),
    }


def predict(model: nn.Module, values: Tensor) -> tuple[Tensor, Tensor]:
    return model(values)  # type: ignore[no-any-return]


def evaluate(model: nn.Module, values: Tensor, targets: Tensor) -> float:
    model.eval()
    with torch.inference_mode():
        predictions, _ = predict(model, values)
        return nn.functional.mse_loss(predictions, targets).item()


def train_model(
    model: nn.Module,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    device: torch.device,
    epochs: int,
) -> tuple[dict[str, list[float]], float]:
    train_values, train_targets = (tensor.to(device) for tensor in train)
    validation_values, validation_targets = (tensor.to(device) for tensor in validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = {"train": [], "validation": []}
    started = time.perf_counter()

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(train_values.size(0), device=device)
        train_loss = 0.0
        for indices in permutation.split(BATCH_SIZE):
            batch_values = train_values[indices]
            batch_targets = train_targets[indices]
            predictions, balance_loss = predict(model, batch_values)
            loss = nn.functional.mse_loss(predictions, batch_targets) + 0.01 * balance_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += nn.functional.mse_loss(
                predictions.detach(), batch_targets
            ).item() * indices.numel()

        history["train"].append(train_loss / train_values.size(0))
        history["validation"].append(
            evaluate(model, validation_values, validation_targets)
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return history, time.perf_counter() - started


def measure_latency(
    model: nn.Module,
    sample: Tensor,
    device: torch.device,
    repetitions: int = 50,
) -> dict[str, float]:
    model.eval()
    latencies = []
    with torch.inference_mode():
        for _ in range(5):
            predict(model, sample)
        for _ in range(repetitions):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            predict(model, sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000)
    ordered = sorted(latencies)
    return {
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[min(int(0.95 * len(ordered)), len(ordered) - 1)],
    }


def save_loss_plot(path: Path, histories: dict[str, dict[str, list[float]]]) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in histories.items():
        axes[0].plot(history["train"], label=name)
        axes[1].plot(history["validation"], label=name)
    for axis, title in zip(axes, ("Training loss", "Validation loss"), strict=True):
        axis.set(title=title, xlabel="Epoch", ylabel="Mean squared error")
        axis.set_yscale("log")
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.suptitle("Synthetic sequence regression (log scale)")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train = make_dataset(TRAIN_SIZE, SEED)
    validation = make_dataset(VALIDATION_SIZE, SEED + 1)
    save_dataset(output_dir / "synthetic_regression.csv", train, validation)
    histories: dict[str, dict[str, list[float]]] = {}
    results = {}
    example_target = validation[1][0].item()

    for name, model in make_models().items():
        torch.manual_seed(SEED)
        model.to(device)
        history, training_seconds = train_model(
            model, train, validation, device, args.epochs
        )
        histories[name] = history
        active_device_latency = measure_latency(
            model,
            validation[0][:1].to(device),
            device,
        )
        model.to("cpu")
        with torch.inference_mode():
            example_prediction, _ = predict(model, validation[0][:1])
        cpu_latency = measure_latency(model, validation[0][:1], torch.device("cpu"))
        results[name] = {
            "validation_mse": history["validation"][-1],
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_seconds": training_seconds,
            "active_device_batch_1_latency": active_device_latency,
            "cpu_batch_1_latency": cpu_latency,
            "example_prediction": example_prediction.item(),
        }
        print(
            f"{name:12} validation MSE={results[name]['validation_mse']:.6f}  "
            f"parameters={results[name]['parameters']:,}  "
            f"training={training_seconds:.2f}s  "
            f"{device.type.upper()} batch-1 p50="
            f"{active_device_latency['p50_ms']:.3f}ms  "
            f"CPU batch-1 p50={cpu_latency['p50_ms']:.3f}ms"
        )

    save_loss_plot(output_dir / "loss_curves.png", histories)
    with (output_dir / "metrics.json").open("w") as metrics_file:
        json.dump(
            {
                "device_used_for_training": str(device),
                "seed": SEED,
                "epochs": args.epochs,
                "results": results,
                "history": histories,
            },
            metrics_file,
            indent=2,
        )

    ranking = sorted(results.items(), key=lambda item: item[1]["validation_mse"])
    print(f"\nLowest validation MSE: {ranking[0][0]}")
    print(f"Example held-out target: {example_target:.4f}")
    for name, result in results.items():
        print(f"  {name:12} prediction={result['example_prediction']:.4f}")
    print(f"Loss curves: {output_dir / 'loss_curves.png'}")
    print(f"Metrics:     {output_dir / 'metrics.json'}")
    print(f"Dataset:     {output_dir / 'synthetic_regression.csv'}")


if __name__ == "__main__":
    main()
