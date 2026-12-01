import argparse
import sys

from .pipeline import run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="edgebench", description="Convert, quantize, validate and benchmark a model.")
    p.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    p.add_argument("--out", default="out")
    p.add_argument("--variants", default="onnx-fp32,onnx-int8")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--min-cosine", type=float, default=0.99999)
    p.add_argument("--max-l2", type=float, default=1e-3)
    p.add_argument("--int8-min-cosine", type=float, default=0.995)
    p.add_argument("--int8-max-l2", type=float, default=0.1)
    p.add_argument("--tflite", help="optional path to an already converted .tflite file")
    a = p.parse_args(argv)
    rep = run(a.model, a.out, tuple(a.variants.split(",")), a.samples, a.iters, a.min_cosine, a.max_l2, a.tflite,
              a.int8_min_cosine, a.int8_max_l2)
    print(open(f"{a.out}/report.md").read())
    return 0 if all(v["passed"] for v in rep["accuracy"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
