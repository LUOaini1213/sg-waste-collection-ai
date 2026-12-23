"""Reproducible configuration for the TrashNet fine-tuning run.

``scripts/train_edge_model.py`` builds the dataclass from CLI flags. ``to_record`` returns the
configuration part of results/edge_training.json; tests check the defaults against that file.
The class list and the split fractions belong to ``data.py`` and are not configurable here.

No torch import here: the whole module is importable in plain CI (CPU, no edge GPU).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .data import CLASSES

MEAN = (0.485, 0.456, 0.406)    # as plain floats for torchvision; a test compares them with data.py
STD = (0.229, 0.224, 0.225)
WEIGHTS = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
MODEL_NAME = "MobileNetV3-Small (torchvision, ImageNet-1k weights IMAGENET1K_V1), new 6-class head"


def _sci(x: float) -> str:
    """1e-4 rather than 0.0001 or 1e-04, the notation used in the committed report."""
    mantissa, exponent = f"{x:e}".split("e")
    return f"{float(mantissa):g}e{int(exponent)}"


@dataclass(frozen=True)
class TrainConfig:
    """Frozen training configuration; ``to_record`` lists what ends up in edge_training.json."""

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
    mean: tuple[float, float, float] = MEAN
    std: tuple[float, float, float] = STD
    weights: str = WEIGHTS
    model_name: str = MODEL_NAME
    # describes the fixed transforms in train.build_transforms
    augmentation: str = "RandomResizedCrop(224, scale 0.5-1), horizontal and vertical flips, ColorJitter(0.2)"
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def optimizer(self) -> str:
        """Description for the report, built from the values so that the two cannot disagree."""
        return (f"AdamW, weight decay {_sci(self.weight_decay)}, cosine schedule, "
                f"label smoothing {self.label_smoothing:g}")

    def to_record(self) -> dict[str, Any]:
        """The configuration keys of results/edge_training.json, in the committed order, then ``extras``."""
        return {"model": self.model_name, "epochs": self.epochs, "batch": self.batch, "lr": self.lr,
                "seed": self.seed, "optimizer": self.optimizer, "augmentation": self.augmentation, **self.extras}

    def require_valid(self) -> None:
        if self.epochs < 1 or self.batch < 1 or self.val_batch < 1:
            raise ValueError("epochs, batch and val_batch must be positive")
        if not 0.0 <= self.lr <= 1.0:
            raise ValueError("lr must be in [0, 1]")
        if not 0.0 <= self.label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in [0, 0.5)")
        if self.classes != CLASSES:
            raise ValueError("the class list and its order are fixed by wastecollect.edge.data")
