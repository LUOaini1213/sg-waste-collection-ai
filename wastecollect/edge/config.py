"""Reproducible configuration for the TrashNet fine-tuning run.

The dataclass is the single source of truth for hyper-parameters, augmentation and
data provenance. ``scripts/train_edge_model.py`` builds it from CLI flags and both the
training report and the README prose are checked against it, so a parameter change
cannot silently desynchronise the documentation.

No torch import here: the whole module is importable in plain CI (CPU, no edge GPU).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
FRACTIONS = (0.70, 0.13, 0.17)  # train / val / test, as in the TrashNet README
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WEIGHTS = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
MODEL_NAME = "MobileNetV3-Small (torchvision, ImageNet-1k weights IMAGENET1K_V1), new 6-class head"


@dataclass(frozen=True)
class TrainConfig:
    """Frozen training configuration; every field ends up in edge_training.json."""

    epochs: int = 25
    batch: int = 32
    lr: float = 1e-3
    seed: int = 0
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    val_batch: int = 64
    img_dir: str = "data/external/trashnet/dataset-resized"
    split_csv: str = "data/inputs/trashnet_split.csv"
    model_out: str = "models/trashnet_mnv3s_fp32.onnx"
    report_out: str = "results/edge_training.json"
    classes: tuple[str, ...] = CLASSES
    fractions: tuple[float, float, float] = FRACTIONS
    mean: tuple[float, float, float] = MEAN
    std: tuple[float, float, float] = STD
    weights: str = WEIGHTS
    model_name: str = MODEL_NAME
    augmentation: str = (
        "RandomResizedCrop(224, scale 0.5-1), horizontal and vertical flips, ColorJitter(0.2)"
    )
    optimizer: str = "AdamW, weight decay 1e-4, cosine schedule, label smoothing 0.1"
    seed_note: str = (
        "Seeded, but GPU kernels are not bit-reproducible; the committed ONNX file and metrics "
        "recomputed from it are the reference."
    )
    extras: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable record for results/edge_training.json (stable key order)."""
        d = asdict(self)
        d.pop("extras", None)
        d.update(self.extras)
        return d

    def require_valid(self) -> None:
        if self.epochs < 1 or self.batch < 1 or self.val_batch < 1:
            raise ValueError("epochs, batch and val_batch must be positive")
        if not 0.0 <= self.lr <= 1.0:
            raise ValueError("lr must be in [0, 1]")
        if not 0.0 <= self.label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in [0, 0.5)")
        if len(self.classes) != 6 or len(self.fractions) != 3:
            raise ValueError("the TrashNet run fixes six classes and three splits")
        if abs(sum(self.fractions) - 1.0) > 1e-9:
            raise ValueError("fractions must sum to 1")
