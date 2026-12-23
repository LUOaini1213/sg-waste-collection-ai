"""Result persistence for the CV pipeline.

All JSON goes through wastecollect.io.write_json (LF endings, fixed rounding),
so training and quantisation reports are stable across Windows and Linux checkouts.
Nothing here imports torch or reads images; the files are pure records.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..io import write_json

ROOT = Path(__file__).resolve().parents[2]


def write_training_report(record: Mapping[str, Any], path: str | Path | None = None) -> Path:
    """results/edge_training.json: hyper-parameters, curve, device, versions, split counts."""
    p = ROOT / (path or "results/edge_training.json")
    write_json(p, dict(record))
    return p


def write_evaluation_report(record: Mapping[str, Any], path: str | Path | None = None) -> Path:
    """results/edge_model.json: accuracy / F1 / latency / hashes for FP32 and INT8 models."""
    p = ROOT / (path or "results/edge_model.json")
    write_json(p, dict(record))
    return p


def write_split_table(df, path: str | Path | None = None) -> Path:
    """data/inputs/trashnet_split.csv: file names and labels only, no images committed."""
    from ..io import write_csv

    p = ROOT / (path or "data/inputs/trashnet_split.csv")
    write_csv(p, df[["file", "class", "label", "split"]])
    return p
