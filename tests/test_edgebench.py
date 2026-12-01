import numpy as np
import pytest
import torch

from edgebench import accuracy, bench, models, runtimes
from edgebench.convert import export_onnx, quantize_int8
from edgebench.pipeline import run


def test_models_are_seeded():
    a, _ = models.build("mlp")
    b, _ = models.build("mlp")
    x = models.sample_inputs((1, 64), 1)[0]
    assert torch.equal(a(x), b(x))


def test_unknown_model():
    with pytest.raises(KeyError):
        models.build("nope")


def test_compare_identical():
    r = np.random.rand(1, 10).astype(np.float32)
    c = accuracy.compare(r, r)
    assert c["cosine"] == pytest.approx(1.0) and c["l2"] == 0 and c["top1_match"]


def test_compare_detects_difference():
    r = np.array([[1.0, 0.0, 0.0]])
    c = accuracy.compare(r, np.array([[0.0, 1.0, 0.0]]))
    assert c["cosine"] == pytest.approx(0.0) and not c["top1_match"]


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_onnx_fp32_matches_torch(tmp_path, name):
    model, shape = models.build(name)
    xs = models.sample_inputs(shape, 4)
    p = export_onnx(model, xs[0], tmp_path / "m.onnx")
    res = accuracy.evaluate(runtimes.TorchRuntime(model), runtimes.OnnxRuntimeAdapter(p, "onnx"), xs)
    assert res["passed"], res


def test_int8_is_smaller_and_runs(tmp_path):
    model, shape = models.build("mlp")
    xs = models.sample_inputs(shape, 4)
    p = export_onnx(model, xs[0], tmp_path / "m.onnx")
    q = quantize_int8(p, tmp_path / "m.int8.onnx")
    assert q.stat().st_size < p.stat().st_size
    out = runtimes.OnnxRuntimeAdapter(q, "int8").run(xs[0])
    assert out.shape == (1, 10)


def test_tolerance_gate_fails_when_too_tight(tmp_path):
    model, shape = models.build("mlp")
    xs = models.sample_inputs(shape, 4)
    p = export_onnx(model, xs[0], tmp_path / "m.onnx")
    q = quantize_int8(p, tmp_path / "m.int8.onnx")
    res = accuracy.evaluate(runtimes.TorchRuntime(model), runtimes.OnnxRuntimeAdapter(q, "int8"), xs,
                            min_cosine=1.0, max_l2=0.0)
    assert not res["passed"]


def test_latency_percentiles_ordered():
    class Dummy:
        def run(self, x):
            return x
    r = bench.latency(Dummy(), torch.zeros(1), warmup=2, iters=30)
    assert 0 <= r["p50_ms"] <= r["p95_ms"] and r["iters"] == 30


def test_pipeline_writes_reports(tmp_path):
    rep = run("mlp", tmp_path, samples=4, iters=10)
    assert (tmp_path / "report.json").exists() and (tmp_path / "report.md").exists()
    assert set(rep["latency"]) == {"pytorch-fp32", "onnx-fp32", "onnx-int8"}
    assert rep["accuracy"]["onnx-fp32"]["passed"]


def test_pipeline_cnn_int8(tmp_path):
    rep = run("cnn", tmp_path, samples=4, iters=10)
    assert rep["accuracy"]["onnx-int8"]["passed"], rep["accuracy"]
