"""Numerical agreement between a candidate runtime and the PyTorch reference."""
import numpy as np


def compare(ref: np.ndarray, cand: np.ndarray) -> dict:
    r, c = ref.reshape(-1).astype(np.float64), cand.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(r) * np.linalg.norm(c)
    cosine = float(r @ c / denom) if denom else 1.0
    return {
        "cosine": cosine,
        "l2": float(np.linalg.norm(r - c)),
        "max_abs": float(np.max(np.abs(r - c))),
        "top1_match": bool(np.argmax(ref) == np.argmax(cand)),
    }


def evaluate(reference, candidate, inputs, min_cosine=0.999, max_l2=1e-2) -> dict:
    """Run both runtimes on every input. Passes when each sample meets the tolerances."""
    rows = [compare(reference.run(x), candidate.run(x)) for x in inputs]
    worst_cos = min(r["cosine"] for r in rows)
    worst_l2 = max(r["l2"] for r in rows)
    return {
        "samples": len(rows),
        "min_cosine": worst_cos,
        "max_l2": worst_l2,
        "top1_agreement": sum(r["top1_match"] for r in rows) / len(rows),
        "passed": worst_cos >= min_cosine and worst_l2 <= max_l2,
        "tolerance": {"min_cosine": min_cosine, "max_l2": max_l2},
    }
