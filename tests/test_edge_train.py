"""The CV training modules, tested without TrashNet images.

Configuration, split, metrics and report tests need only requirements.txt. The two tests of
wastecollect.edge.train need torch and torchvision; they skip without them and run in the
``edge-train`` CI job, on random images and with an untrained network (nothing is downloaded).
The real GPU fit stays in scripts/train_edge_model.py and is checked via its committed report.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wastecollect.edge.config import MEAN, STD, WEIGHTS, TrainConfig
from wastecollect.edge.data import CLASSES, make_split, preprocess
from wastecollect.edge import data as edge_data
from wastecollect.edge.evaluate import per_class_recall, summarise, topk_accuracy
from wastecollect.edge.report import write_evaluation_report, write_training_report

ROOT = Path(__file__).resolve().parents[1]


def synthetic_split(n_per_class: int = 12) -> pd.DataFrame:
    rows = [{"file": f"{c}/{c}{i:03d}.jpg", "label": k, "class": c}
            for k, c in enumerate(CLASSES) for i in range(n_per_class)]
    return make_split(pd.DataFrame(rows), seed=0)


def committed(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_config_defaults_match_committed_report():
    cfg = TrainConfig()
    cfg.require_valid()
    record = committed("edge_training.json")
    assert cfg.epochs == record["epochs"] == 25
    assert cfg.batch == record["batch"] == 32
    assert cfg.lr == pytest.approx(record["lr"])
    assert cfg.seed == record["seed"] == 0
    # the configuration block is the head of the report: same keys, same order, same values
    head = cfg.to_record()
    assert list(record)[:len(head)] == list(head) and list(record)[len(head)] == "best_epoch"
    assert {k: record[k] for k in head} == head
    # train.py and the torch-free preprocessing normalise with the same numbers
    assert np.allclose(MEAN, edge_data.MEAN) and np.allclose(STD, edge_data.STD)


def test_optimizer_description_follows_the_values():
    assert TrainConfig(weight_decay=5e-3, label_smoothing=0.05).optimizer == \
        "AdamW, weight decay 5e-3, cosine schedule, label smoothing 0.05"


def test_config_rejects_invalid_values():
    for bad in (TrainConfig(epochs=0), TrainConfig(batch=-1), TrainConfig(lr=2.0),
                TrainConfig(label_smoothing=0.5), TrainConfig(classes=CLASSES[::-1])):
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


def test_summarise_reproduces_the_committed_metric_block():
    """Labels and predictions rebuilt from each committed confusion matrix give the committed metrics."""
    for name, m in committed("edge_model.json")["models"].items():
        pairs = [(t, p) for t, row in enumerate(m["confusion"]) for p, n in enumerate(row) for _ in range(n)]
        got = summarise(*zip(*pairs))
        assert got["confusion"] == m["confusion"], name
        assert got["accuracy"] == pytest.approx(m["accuracy"], abs=1e-6)
        assert got["macro_f1"] == pytest.approx(m["macro_f1"], abs=1e-6)
        assert got["per_class_recall"] == pytest.approx(m["per_class_recall"], abs=1e-6)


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


def test_training_script_is_thin_entry_point():
    src = (ROOT / "scripts" / "train_edge_model.py").read_text(encoding="utf-8")
    assert "from wastecollect.edge" in src
    assert "CrossEntropyLoss" not in src  # implementation moved to wastecollect.edge.train
    assert "torch.onnx.export" not in src


def test_edge_modules_import_without_torch():
    code = ("import sys; sys.modules['torch'] = sys.modules['torchvision'] = None; "
            "import wastecollect.edge, wastecollect.edge.train")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.fixture
def untrained_backbone(monkeypatch):
    """torchvision's MobileNetV3-Small without the weight download; records the weights asked for."""
    pytest.importorskip("torch")
    models = pytest.importorskip("torchvision").models
    original, asked = models.mobilenet_v3_small, []

    def fake(weights=None):
        asked.append(weights)
        return original(weights=None)

    monkeypatch.setattr(models, "mobilenet_v3_small", fake)
    return asked


def test_build_model_asks_for_the_configured_weights(untrained_backbone):
    from wastecollect.edge.train import build_model

    model = build_model(TrainConfig())
    assert [str(w) for w in untrained_backbone] == [WEIGHTS]
    assert model.classifier[3].out_features == len(CLASSES)


def test_training_run_writes_the_report_and_model_in_the_committed_format(tmp_path, untrained_backbone):
    from PIL import Image

    from wastecollect.edge.train import train

    df = synthetic_split(6)
    rng = np.random.default_rng(0)
    for f in df["file"]:
        (tmp_path / f).parent.mkdir(exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(tmp_path / f)
    # absolute paths replace the repository root, so nothing committed is touched
    cfg = TrainConfig(epochs=2, batch=8, img_dir=str(tmp_path), model_out=str(tmp_path / "m.onnx"))
    seen = []
    record = train(cfg, df, progress=lambda *a: seen.append(a))
    got = json.loads(write_training_report(record, tmp_path / "r.json").read_text(encoding="utf-8"))
    want = committed("edge_training.json")
    assert list(got) == list(want)
    assert list(got["curve"][0]) == list(want["curve"][0]) and set(got["versions"]) == set(want["versions"])
    assert got["split_counts"] == df["split"].value_counts().to_dict()
    accs = [row["val_acc"] for row in record["curve"]]
    assert seen == [(row["epoch"], row["train_loss"], row["val_acc"]) for row in record["curve"]] and len(seen) == 2
    assert record["best_val_acc"] == max(accs) and record["best_epoch"] == 1 + accs.index(max(accs))
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    out = session.run(["logits"], {"input": np.zeros((3, 3, 224, 224), dtype=np.float32)})[0]
    assert out.shape == (3, len(CLASSES))
