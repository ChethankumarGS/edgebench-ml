"""convert -> accuracy -> benchmark -> report, run as a small dependency graph."""
import json
from graphlib import TopologicalSorter
from pathlib import Path

from . import accuracy, bench, convert, models, runtimes


def run(model_name="mlp", out_dir="out", variants=("onnx-fp32", "onnx-int8"),
        samples=16, iters=200, min_cosine=0.99999, max_l2=1e-3, tflite=None,
        int8_min_cosine=0.995, int8_max_l2=0.1) -> dict:
    """FP32 variants must match PyTorch tightly. INT8 loses precision by design, so it has its own looser gate."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {}

    def t_build():
        state["model"], state["shape"] = models.build(model_name)
        state["inputs"] = models.sample_inputs(state["shape"], samples)

    def t_export():
        state["onnx"] = convert.export_onnx(state["model"], state["inputs"][0], out / f"{model_name}.onnx")

    def t_quant():
        state["int8"] = convert.quantize_int8(state["onnx"], out / f"{model_name}.int8.onnx")

    def t_runtimes():
        ref = runtimes.TorchRuntime(state["model"])
        cands = []
        if "onnx-fp32" in variants:
            cands.append(runtimes.OnnxRuntimeAdapter(state["onnx"], "onnx-fp32"))
        if "onnx-int8" in variants:
            cands.append(runtimes.OnnxRuntimeAdapter(state["int8"], "onnx-int8"))
        if tflite:
            cands.append(runtimes.TFLiteAdapter(tflite))
        state["ref"], state["cands"] = ref, cands

    def t_accuracy():
        state["acc"] = {}
        for c in state["cands"]:
            lo, hi = (int8_min_cosine, int8_max_l2) if "int8" in c.name else (min_cosine, max_l2)
            state["acc"][c.name] = accuracy.evaluate(state["ref"], c, state["inputs"], lo, hi)

    def t_bench():
        x = state["inputs"][0]
        state["lat"] = {r.name: bench.latency(r, x, iters=iters) for r in [state["ref"], *state["cands"]]}

    def t_report():
        rep = {"model": model_name, "input_shape": list(state["shape"]), "accuracy": state["acc"],
               "latency": state["lat"], "note": "CPU, single thread, random-weight test model"}
        (out / "report.json").write_text(json.dumps(rep, indent=2))
        (out / "report.md").write_text(render_md(rep))
        state["report"] = rep

    graph = {
        "build": set(), "export": {"build"}, "quant": {"export"},
        "runtimes": {"quant"}, "accuracy": {"runtimes"}, "bench": {"runtimes"},
        "report": {"accuracy", "bench"},
    }
    tasks = {"build": t_build, "export": t_export, "quant": t_quant, "runtimes": t_runtimes,
             "accuracy": t_accuracy, "bench": t_bench, "report": t_report}
    for name in TopologicalSorter(graph).static_order():
        tasks[name]()
    return state["report"]


def render_md(rep: dict) -> str:
    lines = [f"# EdgeBench report: {rep['model']}", "",
             "| runtime | p50 ms | p95 ms | RSS MB | min cosine | max L2 | pass |",
             "|---|---|---|---|---|---|---|"]
    for name, lat in rep["latency"].items():
        a = rep["accuracy"].get(name)
        acc = f"{a['min_cosine']:.6f} | {a['max_l2']:.2e} | {'PASS' if a['passed'] else 'FAIL'}" if a else "reference | - | -"
        lines.append(f"| {name} | {lat['p50_ms']:.3f} | {lat['p95_ms']:.3f} | {lat['rss_mb_after']:.0f} | {acc} |")
    lines += ["", rep["note"]]
    return "\n".join(lines) + "\n"
