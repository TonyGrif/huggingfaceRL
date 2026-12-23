# huggingfaceRL

Work for the [Hugging Face Deep Reinforcement Learning Course](https://huggingface.co/learn/deep-rl-course).

The project is managed with [pixi](https://pixi.sh).
Notebooks live in `notebooks/`, and reusable code lives in the `huggingfacerl` package in `src/`,
which is installed into every environment in editable mode.

## Environments

| Environment | PyTorch build | Use it for |
|-------------|---------------|------------|
| `default`   | `pytorch-cpu` | Local work on any machine |
| `prod`      | `pytorch-gpu` (CUDA 12) | Training on an NVIDIA GPU |

Both environments share all other dependencies.

### Default (CPU)

```bash
pixi install
pixi run ...
```

### Prod (CUDA)

On a machine with an NVIDIA GPU and a CUDA 12 driver:

```bash
pixi install -e prod
pixi run -e prod ...
```

#### Installing `prod` Without a GPU

You don't need GPU time just to install or try out `prod`.
Pixi normally refuses to install a CUDA environment on a machine without an NVIDIA driver,
but you can target the CUDA platform explicitly:

```bash
pixi install -e prod --platform linux-64-cuda-12
pixi run -e prod --platform linux-64-cuda-12 ...
```

Pixi prints a warning and goes ahead.
Setting `CONDA_OVERRIDE_CUDA=12` in front of a `pixi` command does the same thing.

The CUDA build still runs on CPU: `torch.cuda.is_available()` returns `False`,
and stable-baselines3 (`device="auto"`) falls back to CPU automatically.
Note that `prod` is much larger than `default` (about 8.6 GB vs. 2.6 GB) because it includes the CUDA libraries.

## Uploading to the Hub

The course uses `huggingface_sb3`, which no longer works with current `huggingface_hub` releases. Use the drop-in replacements in `huggingfacerl.hub` instead:

```python
from huggingfacerl.hub import load_from_hub, package_to_hub
```

They take the same arguments as the originals. Log in first with `hf auth login`, or with `huggingface_hub.notebook_login()` from a notebook.
