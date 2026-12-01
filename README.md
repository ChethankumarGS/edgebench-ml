# EdgeBench-ML: Multi-Runtime Model Conversion, Quantization and Benchmarking

A small Python CLI that takes a PyTorch model, exports it to ONNX, applies ONNX Runtime dynamic INT8
quantization, checks each variant numerically against the PyTorch reference, and measures p50/p95 latency
and process memory. The steps run as a dependency graph (build, export, quantize, load runtimes, then
accuracy and benchmark, then report).

## What the code does

| Piece | What it does | Verified |
| --- | --- | --- |
| `edgebench/models.py` | Two seeded test models: a small MLP and a small CNN (random weights, not trained) | Yes, tests |
| `edgebench/convert.py` | `torch.onnx.export` to ONNX; ONNX Runtime dynamic INT8 quantization of MatMul/Gemm nodes | Yes, tests and CI |
| `edgebench/runtimes.py` | Adapters for PyTorch and ONNX Runtime (CPU, 1 thread) | Yes |
| `edgebench/accuracy.py` | Per-sample cosine similarity, L2 distance, max abs error and top-1 agreement versus PyTorch, with a pass/fail tolerance gate | Yes, tests |
| `edgebench/bench.py` | Warmup, timed runs, p50/p95/mean latency, process RSS | Yes |
| `edgebench/pipeline.py`, `cli.py` | The dependency graph and the command line; writes `report.json` and `report.md`; exits non-zero if a variant fails the tolerance | Yes |
| `airflow/edgebench_dag.py` | An Airflow DAG that calls the same pipeline | **Not run** (Airflow is not installed here or in CI) |
| `TFLiteAdapter` in `runtimes.py` | Runs a `.tflite` file you already have | **Not run** |

## Limits (read this)

- **No PyTorch to TFLite conversion.** The repo does not convert models to TFLite. The TFLite adapter only
  loads a `.tflite` file you provide, and is untested.
- **INT8 only.** There is no FP16 path. Conv layers stay FP32 because ONNX Runtime's CPU build has no
  `ConvInteger` kernel, so on the CNN only the final linear layer is quantized.
- **Test models, one CPU.** The models are tiny with random weights. All numbers come from one CPU, one thread.
  There are no hardware targets, so "variants" means runtime and precision, not chip.
- **Memory is the whole process RSS**, which is dominated by importing PyTorch. It is not a per-model footprint.
- **No time-saving percentage is claimed.** The repo does not measure how much manual qualification time it saves.
- At these model sizes ONNX Runtime FP32 is faster than PyTorch eager, but INT8 is not faster than FP32. The
  models are too small for quantization to help. Look at your own model before drawing conclusions.

## Run it

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxruntime onnxscript numpy pytest
python -m pytest -q
python -m edgebench --model cnn --out out --iters 200
```

Example output from one run (numbers vary by machine):

```
| runtime      | p50 ms | p95 ms | RSS MB | min cosine | max L2   | pass |
| pytorch-fp32 | 0.135  | 0.191  | 312    | reference  | -        | -    |
| onnx-fp32    | 0.034  | 0.045  | 312    | 1.000000   | 2.84e-07 | PASS |
| onnx-int8    | 0.035  | 0.045  | 312    | 0.999986   | 4.65e-03 | PASS |
```

Tolerances: FP32 variants must reach cosine >= 0.99999 and L2 <= 0.001 against PyTorch. INT8 loses precision by
design, so it has its own looser gate (cosine >= 0.995, L2 <= 0.1). Change them with `--min-cosine`, `--max-l2`,
`--int8-min-cosine` and `--int8-max-l2`. INT8 error varies a little between CPUs, which is why that gate is not tight.

## Layout

```
edgebench/   models, convert, runtimes, accuracy, bench, pipeline, cli
tests/       pytest suite (11 tests)
airflow/     optional DAG wrapper (not run)
.github/workflows/ci.yml   installs CPU PyTorch, runs pytest and a smoke run
```
