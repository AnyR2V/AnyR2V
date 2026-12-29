# Installation

Inference uses eight GPUs. We tested it on eight 80 GB A100 GPUs. You can view the archived videos without running inference.

## Environment

We used Ubuntu 22.04, Python 3.10, PyTorch 2.7.1 and CUDA 12.8. Install FFmpeg and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following from `AnyR2V/`.

```bash
uv sync --frozen --extra cu128
source .venv/bin/activate
```

## Model files

Keep both [weight files](downloads.md#model-weights) next to `AnyR2V/`. Install the checkpoint and fetch the [video tokenizer and text encoder](upstream.md#model-components).

```bash
python -m anyr2v.download weights --from-archives ..
python -m anyr2v.fetch_models
```

Run either [example](../README.md#try-the-examples) in the active environment. See [inference](inference.md) for the outputs.
