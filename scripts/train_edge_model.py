"""Fine-tune MobileNetV3-Small on TrashNet and export it to ONNX (separate, documented step).

Needs torch + torchvision + onnx (requirements-edge.txt) and the images from
scripts/fetch_trashnet.py. Uses CUDA when available. Writes
  data/inputs/trashnet_split.csv        the fixed 70/13/17 stratified split (file names only)
  models/trashnet_mnv3s_fp32.onnx       FP32 model, opset 17, dynamic batch
  results/edge_training.json            epochs, validation curve, device, versions, wall time
Training is seeded but GPU kernels are not bit-reproducible; the committed ONNX file and the
metrics computed from it (scripts/quantize_edge_model.py) are the reference.

The implementation lives in wastecollect.edge (config / train / report), matching the
routing and forecast modules; this script is only the CLI entry point.

usage: python scripts/train_edge_model.py [--epochs 25] [--batch 32] [--lr 0.001] [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wastecollect.edge.config import TrainConfig  # noqa: E402
from wastecollect.edge.data import list_images, make_split  # noqa: E402
from wastecollect.edge.report import write_split_table, write_training_report  # noqa: E402
from wastecollect.edge.train import ROOT as PKG_ROOT, train  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = TrainConfig(epochs=args.epochs, batch=args.batch, lr=args.lr, seed=args.seed)
    cfg.require_valid()

    df = make_split(list_images(PKG_ROOT / cfg.img_dir), seed=cfg.seed)
    write_split_table(df, cfg.split_csv)

    record = train(cfg, df, progress=lambda ep, loss, acc: print(
        f"epoch {ep:2d} loss {loss:.4f} val_acc {acc:.4f}", flush=True))
    write_training_report(record, cfg.report_out)
    print("best epoch", record["best_epoch"], "val", record["best_val_acc"],
          "test (pytorch)", record["test_acc_pytorch"], f"{record['train_seconds']:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
