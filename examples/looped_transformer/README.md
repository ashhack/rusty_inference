# Looped Transformer: a small teaching example

This folder contains a small decoder-only language-model example and a
reproducible regression benchmark comparing conventional, looped, and
mixture-of-experts (MoE) Transformer blocks. The examples are educational and
are not intended to replace the pretrained SmolLM model or the production
inference code in this repository.

## Looped language-model example

`looped_transformer.py` applies **one shared Transformer block repeatedly**.

```text
token IDs
   │
   ├── token embedding + position embedding
   ▼
hidden states ──┐
                ▼
        ┌───────────────────────┐
        │ shared decoder block  │◄── same learned weights each pass
        │ causal self-attention │
        │ feed-forward network  │
        │ residual connections │
        └───────────────────────┘
                │
          repeat num_loops times
                │
                ▼
       layer norm + vocabulary head
                │
                ▼
       next-token logits per position
```

In an ordinary Transformer with three layers, each layer normally has its own
weights: `block_1`, `block_2`, `block_3`. Here, the `for` loop calls
`self.shared_block` three times, so every pass uses exactly the same attention
and feed-forward parameters. The hidden states change from pass to pass even
though the weights do not.

The attention mask is causal: at position `t`, attention cannot see tokens
after `t`. Residual connections preserve the incoming representation while
each pass adds attention and feed-forward updates. Increasing `--loops` adds
compute, but not another copy of the block's parameters.

Run it from this folder:

```bash
uv run --no-project python looped_transformer.py --loops 3
```

## Regression architecture comparison

`benchmark_models.py` and `train_and_compare.py` compare four regressors using
the same generated sequence data:

1. **Linear baseline** — flattens the input and predicts with one linear layer.
2. **Conventional Transformer** — uses two independent self-attention blocks.
3. **Looped Transformer** — applies the same self-attention block twice.
4. **MoE Transformer** — uses two attention blocks; each token is routed to its
   top two of four feed-forward experts.

```text
Linear:        sequence ── flatten ── linear head ── scalar

Conventional: sequence ── embed ── [block 1] ── [block 2] ── pool ── scalar
                                      own weights    own weights

Looped:        sequence ── embed ── [shared block] ──┐
                                     ▲               │
                                     └── repeat 2x ──┘── pool ── scalar

MoE:           sequence ── embed ── attention ── router ──┬─ expert 1 ─┐
                                                           ├─ expert 2 ─┤
                                                           ├─ expert 3 ─┤─ weighted sum
                                                           └─ expert 4 ─┘
                                  (top 2 experts per token)       ── pool ── scalar
```

The target is generated locally: each sequence position contributes a
nonlinear function of four random features, and those contributions are
averaged into one scalar. There is no network download. The script writes the
generated rows (with train/validation labels), training and validation loss
curves, and measurements under `results/`.

Run the benchmark from this folder:

```bash
uv run --no-project python train_and_compare.py
```

By default, it uses CUDA when available and trains for 30 epochs. To select a
device or make a shorter smoke run:

```bash
uv run --no-project python train_and_compare.py --device cpu --epochs 5
```

Generating the plotted loss curves requires Matplotlib; install it in the
active Python environment with `uv pip install matplotlib` if it is missing.

The comparison reports **validation MSE** (lower is better), parameter count,
training duration, and batch-size-one p50/p95 inference latency on the
training device and CPU. The generated `results/metrics.json` contains the
measurements, `results/loss_curves.png` plots train and validation loss, and
`results/synthetic_regression.csv` is the actual synthetic dataset.

### Recorded run

The checked-in results use seed 23, 30 epochs, 512 training samples, 160
validation samples, PyTorch 2.10.0, and the NVIDIA GeForce RTX 3050 Laptop GPU.
Lower validation MSE is better; latency is the measured batch-size-one p50.

| Model | Validation MSE | Parameters | Train time | CUDA latency | CPU latency |
|---|---:|---:|---:|---:|---:|
| Linear | 0.075842 | 33 | 0.29 s | 0.039 ms | 0.011 ms |
| Conventional Transformer | 0.005321 | 25,921 | 0.80 s | 0.370 ms | 0.295 ms |
| Looped Transformer | 0.005641 | 13,217 | 0.80 s | 0.432 ms | 0.256 ms |
| MoE Transformer | **0.005267** | 76,297 | 2.03 s | 1.452 ms | 0.839 ms |

![Training and validation loss curves for all four regressors](results/loss_curves.png)

On this one run, MoE had the lowest validation error by a small margin, while
the conventional Transformer was almost as accurate and about four times
faster for batch-size-one inference on the GPU. The looped version used about
half as many parameters as the conventional model but had similar latency,
because it still executes two attention passes. The linear model was fastest
but underfit this nonlinear target.

Example held-out prediction from the recorded run:

```text
target:       0.1230
linear:       0.0799
conventional: 0.1518
looped:       0.1884
moe:          0.1448
```

These are measurements of tiny models on one toy regression task, not a
general ranking of Transformer architectures. This is a single seeded run, not
a statistically robust comparison. MoE's sparse routing does not guarantee
lower latency: the model still pays for its router and dispatch, and small
workloads often do not benefit from expert parallelism. Accuracy and latency
are separate metrics; choose according to the actual task and hardware.

## Run the focused tests

```bash
uv run --no-project python -m unittest -v
```

For example, the model returns logits shaped
`(batch_size, sequence_length, vocabulary_size)`. These are unnormalized scores
for possible next tokens at each input position; this demo does not include
tokenization, training, or text generation.

## Where to look in the code

- `SharedDecoderBlock.forward` performs pre-normalized causal self-attention
  and a feed-forward update, each with a residual connection.
- `LoopedTransformer.forward` embeds token IDs, constructs the causal mask,
  repeatedly calls the same block instance, then maps hidden states to logits.
- `benchmark_models.py` defines the linear, conventional, looped, and MoE
  regression architectures.
- `test_looped_transformer.py` and `test_benchmark_models.py` cover output
  shapes, shared weights, expert routing, causal masking, and sequence limits.
