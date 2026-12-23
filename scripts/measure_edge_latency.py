"""Paired CPU latency of the two committed ONNX models (FP32 and mixed-precision INT8).

scripts/quantize_edge_model.py times one model after the other, so a change of machine load
between the two shows up as a speed difference. Here the models alternate, one inference each,
with the order swapped every pair; the reported ratio is the median over rounds of the ratio of
round medians. Batch 1, fixed synthetic input (convolution time does not depend on pixel values),
so no images are needed.
Writes results/edge_latency.json and figures/edge_fp32_vs_int8.png. The numbers depend on the machine: not an edge device.

usage: python scripts/measure_edge_latency.py [--rounds 10] [--pairs 200]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quantize_edge_model import FP32, INT8, cpu_name, figure, session, sha256  # noqa: E402
from wastecollect.io import read_json, write_json  # noqa: E402

N_WARM = 50


def measure(threads: int, rounds: int, pairs: int, x: np.ndarray) -> dict:
    sess = {"fp32": session(FP32, threads), "int8": session(INT8, threads)}
    for _ in range(N_WARM):
        for s in sess.values():
            s.run(None, {"input": x})
    meds = {"fp32": [], "int8": []}
    for _ in range(rounds):
        ts = {"fp32": [], "int8": []}
        for i in range(pairs):
            for name in (("fp32", "int8") if i % 2 == 0 else ("int8", "fp32")):
                t0 = time.perf_counter()
                sess[name].run(None, {"input": x})
                ts[name].append((time.perf_counter() - t0) * 1000.0)
        for name in ts:
            meds[name].append(float(np.median(ts[name])))
    ratio = [a / b for a, b in zip(meds["fp32"], meds["int8"])]
    return {"fp32_p50_ms": float(np.median(meds["fp32"])), "int8_p50_ms": float(np.median(meds["int8"])),
            "speedup_median": float(np.median(ratio)), "speedup_min": min(ratio), "speedup_max": max(ratio),
            "round_p50_ms": meds}


def main(argv=None) -> int:
    import onnxruntime as ort
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=200)
    args = ap.parse_args(argv)
    if args.rounds < 1 or args.pairs < 1:
        ap.error("--rounds and --pairs must be at least 1")
    x = np.random.default_rng(2026).standard_normal((1, 3, 224, 224)).astype(np.float32)
    res = {"method": "alternating single inferences, order swapped every pair; medians per round",
           "rounds": args.rounds, "pairs_per_round": args.pairs, "onnxruntime": ort.__version__, "cpu": cpu_name(),
           "edge_hardware_tested": False, "models_sha256": {"fp32": sha256(FP32), "int8": sha256(INT8)},
           "threads": {str(t): measure(t, args.rounds, args.pairs, x) for t in (1, 4)}}
    write_json(ROOT / "results" / "edge_latency.json", res)
    figure(read_json(ROOT / "results" / "edge_model.json"), res)
    for t, r in res["threads"].items():
        print(f"{t} thread(s): FP32 {r['fp32_p50_ms']:.2f} ms, INT8 {r['int8_p50_ms']:.2f} ms, "
              f"speed-up {r['speedup_median']:.2f}x ({r['speedup_min']:.2f}-{r['speedup_max']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
