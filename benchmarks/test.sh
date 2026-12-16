#!/usr/bin/env bash
DEVICE="cpu"
N_WAVEFORMS="1000"
N_RUNS="5"
PRECISION="float32"

uv run python benchmarks/timing.py TaylorF2 --device "$DEVICE" --n-waveforms "$N_WAVEFORMS" --n-runs "$N_RUNS" --precision "$PRECISION"
uv run python benchmarks/timing.py IMRPhenomD --device "$DEVICE" --n-waveforms "$N_WAVEFORMS" --n-runs "$N_RUNS" --precision "$PRECISION"
uv run python benchmarks/timing.py IMRPhenomXAS --device "$DEVICE" --n-waveforms "$N_WAVEFORMS" --n-runs "$N_RUNS" --precision "$PRECISION"
uv run python benchmarks/timing.py IMRPhenomPv2 --device "$DEVICE" --n-waveforms "$N_WAVEFORMS" --n-runs "$N_RUNS" --precision "$PRECISION"

echo "Running postprocessing..."
uv run --group test python benchmarks/postprocess.py --device "$DEVICE"
