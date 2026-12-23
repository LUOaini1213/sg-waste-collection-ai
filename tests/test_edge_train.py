"""The CV training modules, tested without torch or TrashNet images.

config / data / evaluate / report are importable on plain CI (requirements.txt only);
these tests cover the six documented stages - dataset, config, train contract, metrics,
result persistence and reproduction notes - using synthetic tables and tiny numpy arrays.
The real GPU fit stays in scripts/train_edge_model.py and is checked via its committed report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wastecollect.edge.config import CLASSES, FRACTIONS, TrainConfig
from wastecollect.edge.data import make_split, preprocess
from wastecollect.edge.evaluate import per_class_recall, summarise, topk_accuracy
from wastecollect.edge.report import write_evaluation_report, write_training_report

ROOT = Path(__file__).resolve().parents[1]


def synthetic_split(n_per_class: int = 12) -> pd.DataFrame:
    rows = [{"file": f"{c}/{c}{i:03d}.jpg", "label": k, "class": c}
            for k, c in enumerate(CLASSES) for i in range(n_per_class)]
    return make_split(pd.DataFrame(rows), seed=0)


def test_config_defaults_match_committed_report():
    cfg = TrainConfig()
    cfg.require_valid()
    record = json.loads((ROOT / "results" / "edge_training.json").read_text(encoding="utf-8"))
    assert cfg.epochs == record["epochs"] == 25
    assert cfg.batch == record["batch"] == 32
    assert cfg.lr == pytest.approx(record["lr"])
    assert cfg.seed == record["seed"] == 0
    assert cfg.classes == CLASSES and cfg.fractions == FRACTIONS
    assert cfg.augmentation == record["augmentation"]
    assert cfg.optimizer == record["optimizer"]
    assert cfg.model_name == record["model"]


def test_config_rejects_invalid_values():
    for bad in (TrainConfig(epochs=0), TrainConfig(batch=-1), TrainConfig(lr=2.0),
                TrainConfig(label_smoothing=0.5), TrainConfig(classes=("a",))):
        with pytest.raises(ValueError):
            bad.require_valid()


def test_config_record_is_json_round_trippable(tmp_path):
    cfg = TrainConfig(extras={"note": "synthetic"})
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg.to_record()), encoding="utf-8")
    got = json.loads(p.read_text(encoding="utf-8"))
    assert got["epochs"] == 25 and got["note"] == "synthetic"
    assert "extras" not in got


def test_dataset_split_is_stratified_disjoint_and_complete():
    df = synthetic_split()
    assert len(df) == 6 * 12 and df["file"].is_unique
    counts = df.groupby(["label", "split"]).size().unstack(fill_value=0)
    assert (counts["train"] == 8).all() and (counts["val"] == 2).all() and (counts["test"] == 2).all()
    assert set(df.loc[df.split == "train", "file"]).isdisjoint(df.loc[df.split == "test", "file"])
    assert make_split(df[["file", "label", "class"]], seed=0).equals(df)


def test_preprocess_shape_normalisation_and_reproducibility(tmp_path):
    from PIL import Image

    p = tmp_path / "flat.jpg"
    Image.new("RGB", (400, 300), (100, 150, 200)).save(p)
    a, b = preprocess(p), preprocess(p)
    assert a.shape == (3, 224, 224) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()


def test_metrics_match_hand_worked_example():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    s = summarise(y, p, 3)
    assert s["accuracy"] == pytest.approx(4 / 6)
    assert s["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert s["confusion"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert s["per_class_recall"]["cardboard"] == pytest.approx(0.5)


def test_topk_accuracy_uses_logits_without_softmax():
    logits = np.array([[3.0, 2.0, 1.0], [0.0, 5.0, 4.0]])
    assert topk_accuracy(logits, [0, 2], k=1) == pytest.approx(0.5)
    assert topk_accuracy(logits, [0, 2], k=2) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        topk_accuracy(logits, [0], k=2)


def test_report_helpers_write_lf_json_and_keep_key_order(tmp_path):
    t = write_training_report({"epochs": 25, "note": "x"}, tmp_path / "training.json")
    e = write_evaluation_report({"accuracy": 0.935, "note": "y"}, tmp_path / "edge.json")
    for path in (t, e):
        raw = path.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
    assert json.loads(t.read_text(encoding="utf-8"))["epochs"] == 25
    assert list(json.loads(t.read_text(encoding="utf-8"))) == ["epochs", "note"]


def test_reproduction_note_is_present_and_consistent():
    cfg = TrainConfig()
    assert "not bit-reproducible" in cfg.seed_note
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "not measured on edge hardware" in readme
    assert "bit-reproducible" in readme


def test_training_script_is_thin_entry_point():
    src = (ROOT / "scripts" / "train_edge_model.py").read_text(encoding="utf-8")
    assert "from wastecollect.edge" in src
    assert "CrossEntropyLoss" not in src  # implementation moved to wastecollect.edge.train
    assert "torch.onnx.export" not in src
