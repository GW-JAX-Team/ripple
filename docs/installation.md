# Installation

The simplest way to install ripple is through pip:

```bash
pip install rippleGW
```

This will install the latest stable release and its dependencies.
ripple is built on [JAX](https://github.com/jax-ml/jax).
By default, this installs the CPU version of JAX.
If you have an NVIDIA GPU, install the CUDA-enabled version:

```bash
pip install "rippleGW[cuda]"
```

If you have an AMD GPU, install the ROCm-enabled version of JAX together with ripple.
Replace `gfx90a` (MI200 series) with your GPU's architecture:

```bash
pip install rippleGW "jax[rocm7-device-gfx90a]>=0.12.1" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/
```

The [JAX installation page](https://docs.jax.dev/en/latest/installation.html#amd-gpu-linux) explains how to find the architecture and which GPUs and ROCm versions are supported.
We have tested ripple on an AMD Instinct MI250X only; other AMD GPUs that JAX supports should work.
Run `python -c "import jax; print(jax.devices())"` to check that JAX sees the GPU: without it, JAX falls back to the CPU.

If you want to install the latest version of ripple, you can clone this repo and install it locally:

```bash
git clone https://github.com/GW-JAX-Team/ripple.git
cd ripple
pip install -e .
```

We recommend using [uv](https://docs.astral.sh/uv/) to manage your Python environment.
After cloning the repository, run `uv sync` to create a virtual environment with all dependencies installed.

For an AMD GPU, add the ROCm packages after `uv sync`:

```bash
uv pip install "jax[rocm7-device-gfx90a]>=0.12.1" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/ --index-strategy unsafe-best-match
```

`uv run` keeps these packages, but a plain `uv sync` removes them; use `uv sync --inexact` instead.
Run the command again whenever the JAX version changes.
uv 0.14.0 [cannot install AMD's packages](https://github.com/ROCm/TheRock/issues/10863); use uv 0.13.17.

## Continuous-wave ephemeris data

The CW waveform models (`PulsarSignal`, `ExactPulsarSignal`, `BinaryPulsarSignal`) need a LALPulsar Earth/Sun ephemeris file, which isn't bundled with ripple.
By default this is downloaded automatically and cached locally the first time it's needed, so most users don't need to do anything.

If you're running on a machine without internet access -- e.g. an HPC compute node -- that automatic download will fail.
Run this once on a machine that does have internet access (e.g. the cluster's login node):

```bash
ripplegw-fetch-ephemeris
```

The cache directory (`$RIPPLEGW_CACHE_DIR`, or `~/.cache/ripplegw/ephemeris` by default) is normally on shared/home storage, so a later job on a node without internet access will find the file already cached and never attempt a download.
