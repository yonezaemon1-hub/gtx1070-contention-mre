# GTX 1070 CUDA Stream Contention — Tail Latency MRE

A minimal reproducible example for tail latency inflation of a compute kernel
when a memory-bound workload runs concurrently on a separate CUDA stream, on a
GTX 1070 (Pascal architecture).

This repository contains measurement and reproduction code only. It reports
raw latencies and standard percentile statistics. It performs no classification
and offers no interpretation of the results.

## What it does

Two workloads run on separate CUDA streams:

- Stream A: compute-bound kernel (matrix multiplication, 4096x4096 float32)
- Stream B: memory-bound workload (repeated large device-to-device copies)

Both are launched concurrently without explicit synchronization. Stream B runs
during Stream A's execution window. Per-iteration latency of A is timed with
CUDA events in two conditions:

- baseline: A only
- contended: A with B running during A's execution window

## Requirements

- NVIDIA GPU + CUDA toolkit
- Python 3.8+
- CuPy matching your CUDA version: pip install cupy-cuda11x (or cupy-cuda12x)
- matplotlib is optional, for plotting: pip install matplotlib

## Usage

    python contention_mre.py --iters 500 --size 4096 --mem-mib 512 --bursts 8 --out data/latencies.csv
    python measure.py --in data/latencies.csv
    python measure.py --in data/latencies.csv --plot data/tail_latency.png

## Observations (500 iterations per condition, 3 independent runs)

Contended vs baseline latency ratio:

- p50: ~1.04x (median nearly unchanged)
- p95: 1.18x - 1.25x
- p99: 1.18x - 1.26x

The contended/baseline ratio increases with the percentile; the median is
essentially unaffected and the increase is concentrated in the tail.
Per-iteration latency standard deviation rises from ~0.5 ms (baseline) to
~3.3 ms (contended). The effect reproduces across independent runs. No errors,
throttling signals, or scheduling failures are reported via nvidia-smi.

## Environment

- GPU: GTX 1070 (Pascal), driver 560.94
- CUDA toolkit: 11.8
- CuPy: 13.6.0
- OS: Windows 10 22H2

## Scope

This is a measurement artifact for a hardware/scheduling discussion. It is
limited to operational variables (stream workload, buffer size, burst count)
and factual measurements (execution time, latency distribution, tail latency).
The observed behavior is presented as a reproducible, condition-dependent
effect, not as a bug report or a claim of malfunction.

## License

MIT