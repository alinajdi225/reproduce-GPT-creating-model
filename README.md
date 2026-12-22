# Reproducing GPT: a small Transformer language model from scratch

A decoder-only Transformer (GPT-style) written from scratch in PyTorch, trained as a
character-level language model on Tiny Shakespeare. It is followed by an experiment
measuring how the **number of attention heads**, the **number of layers** and the
**embedding size** each affect the model.

## What's inside

| File | What it does |
|---|---|
| [`gpt.py`](gpt.py) | The model and training loop: multi-head causal self-attention, MLP, pre-LayerNorm blocks with residual connections, token + position embeddings, weight tying, AdamW with warmup + cosine decay, and text generation with temperature / top-k |
| [`sweep.py`](sweep.py) | Runs the hyperparameter sweeps and writes `results.csv` |
| [`make_plots.py`](make_plots.py) | Turns `results.csv` and `sweep.log` into the charts below |
| [`results.csv`](results.csv) | Final losses, parameter counts, training time and a text sample for every run |
| [`sweep.log`](sweep.log) | Full training log of the sweep |

The model, from the bottom up:

```
tokens ─► token embedding + position embedding
       ─► N × [ LayerNorm ─► masked multi-head self-attention ─► + residual
                LayerNorm ─► MLP (4× wide, GELU)               ─► + residual ]
       ─► LayerNorm ─► linear head (tied to token embedding) ─► next-character logits
```

## Running it

Requires Python 3.10–3.12 and PyTorch. A GPU is optional but makes the sweep much faster.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)

# PyTorch with CUDA. Pick the command for your system at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

```bash
python gpt.py --n_layer 4 --n_head 4 --n_embd 128   # train one model and print a sample
python sweep.py                                       # all three sweeps (~25 min on an RTX 3060 Laptop)
python sweep.py --only layers --iters 500             # one quicker sweep
python sweep.py --big                                 # also try n_embd 384 and 512
python make_plots.py                                  # redraw the charts
```

`input.txt` (Tiny Shakespeare, ~1 MB) is included and is downloaded automatically if missing.

## Experiment

Each sweep changes one setting and keeps the others fixed. Every run uses the same
settings: 2,000 training steps, batch size 32, context length 128 characters, dropout 0.1,
learning rate 1e-3 and seed 1337. The data is split 90% train / 10% validation.

![Train and validation loss for each sweep](plots/sweep_results.png)

| Sweep | n_layer | n_head | n_embd | Params (M) | Train loss | Val loss | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| heads | 4 | 1 | 128 | 0.80 | 1.694 | 1.856 | 97 |
| heads | 4 | 2 | 128 | 0.80 | 1.666 | 1.829 | 95 |
| heads | 4 | 4 | 128 | 0.80 | 1.645 | 1.813 | 94 |
| heads | 4 | 8 | 128 | 0.80 | 1.630 | **1.804** | 108 |
| heads | 4 | 16 | 128 | 0.80 | 1.633 | 1.810 | 110 |
| layers | 1 | 4 | 128 | 0.21 | 1.793 | 1.946 | 54 |
| layers | 2 | 4 | 128 | 0.41 | 1.732 | 1.878 | 67 |
| layers | 4 | 4 | 128 | 0.80 | 1.645 | 1.813 | 102 |
| layers | 6 | 4 | 128 | 1.20 | 1.580 | 1.754 | 137 |
| layers | 8 | 4 | 128 | 1.60 | 1.553 | **1.747** | 178 |
| embd | 4 | 4 | 64 | 0.20 | 1.990 | 2.055 | 102 |
| embd | 4 | 4 | 128 | 0.80 | 1.645 | 1.813 | 100 |
| embd | 4 | 4 | 256 | 3.18 | 1.362 | **1.566** | 102 |

*Hardware: NVIDIA RTX 3060 Laptop GPU (6 GB), PyTorch 2.11 + CUDA 12.8.*

### Findings

- **Embedding size had the biggest effect.** Going from 64 to 256 lowered validation loss
  from 2.055 to 1.566, the best result in the experiment, with no extra training time at
  this scale. The training curves show the gap between sizes opening early and staying open:

  ![Validation loss over training for each embedding size](plots/embd_training_curves.png)

- **More heads do not mean a bigger model.** The 128-dimensional embedding is split between
  the heads, so every run in the heads sweep has the same 0.80M parameters. Only how attention
  divides that width changes. The gains are small and level off at 8 heads. At 16 heads each
  head has only 8 dimensions, and the result gets slightly worse.
- **More layers help, with smaller gains each time.** Going from 1 to 4 layers improves
  validation loss by 0.13, but going from 6 to 8 improves it by only 0.007. Training time rises
  steadily, because the layers run one after another.
- **Larger models start to overfit.** The gap between validation and training loss grows from
  0.07 (n_embd 64) to 0.20 (n_embd 256). Going bigger (`--big`) would likely need more
  regularisation or more data to help.

### Sample output

From the best model (4 layers, 4 heads, n_embd 256), generated after 2,000 steps:

```
Do marry! had leave your nost ways be the breath.

MOPSA:
Tell these your great while dear here?

Second Lord:
That should I true the I now right in a man off,
I must not ever from death.
```

The model has learned the format of a play (speaker names, line breaks, punctuation) and
mostly real English words, though not yet meaning.

## Acknowledgements

- Dataset: Tiny Shakespeare, from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn).
- Architecture follows GPT-2 (Radford et al., 2019): pre-LayerNorm blocks, weight tying and
  scaled initialisation of residual projections.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017).

## License

[MIT](LICENSE)
