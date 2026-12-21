# Benchmarking

This page shows how to benchmark waveform generation in ripple.

The recommended workflow is to use the maintained scripts in `benchmarks/`, which run benchmarks and postprocessing for you.

## 1. Run a benchmark

The repository script `benchmarks/timing.py` (not installed with the package) times waveform generation for a chosen approximant.
Run it from the repository root.
GPU runs need `uv run --extra cuda` on NVIDIA GPUs; on AMD GPUs, [install the ROCm packages](../installation.md) and leave out `--extra cuda`.

```bash
uv run --extra cuda python benchmarks/timing.py IMRPhenomXAS \
  --device gpu \
  --precision float64 \
  --n-waveforms 20000 \
  --n-runs 5 \
  --duration 4.0 \
  --f-min 20.0 \
  --f-max 2048.0 \
  --f-ref 50.0
```

By default, results are written to `benchmarks/outdir/<waveform>_<device>_<precision>.json`.

## 2. Recommended script workflows

### Local CPU smoke test + postprocessing

From the repository root:

```bash
bash benchmarks/test.sh
```

This runs a small benchmark sweep and then automatically runs postprocessing.

### Slurm GPU batch + postprocessing

```bash
bash benchmarks/submit_slurm.sh
```

This submits one job per `(model, precision)` pair and then submits a dependent postprocessing job.

### HTCondor DAG + postprocessing

```bash
bash benchmarks/submit_condor.sh
```

This generates a DAG, submits all timing jobs, and runs postprocessing after all timing jobs complete.

## 3. Understand the timing output

Each run reports:

- first-run time (includes JIT compilation)
- mean/std/min/max execution time over timed runs
- mean time per waveform (ms)
- mean waveforms per second

For fair comparisons, use the timed runs and treat the first run separately.

Postprocessing requires matplotlib from the `test` group (`uv run --group test python benchmarks/postprocess.py`).
The postprocessing step creates bar plots for:

- time per waveform
- throughput (waveforms per second)

By default, generated figures are written to `benchmarks/figures`.
