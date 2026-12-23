"""Reusable training / validation loops for the TrashNet fine-tune.

Mirrors ``scripts/train_edge_model.py`` exactly (same transforms, model, optimiser,
scheduler, best-epoch selection and export) but exposes it as functions so that the
script is a thin CLI entry point, like ``wastecollect.routing`` and ``wastecollect.forecast``.

torch / torchvision / PIL are imported inside functions: importing this module in CI
without ``requirements-edge.txt`` stays cheap and side-effect free.
"""
from __future__ import annotations

import platform
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import TrainConfig

ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    """Seed python/numpy/torch and make cuDNN deterministic (not bit-exact across GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_transforms(cfg: TrainConfig):
    """Training augmentation and the eval geometry shared with edge/data.preprocess."""
    from torchvision import transforms as T

    norm = T.Normalize(list(cfg.mean), list(cfg.std))
    train = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                       T.RandomVerticalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
    eval_ = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])
    return train, eval_


def build_model(cfg: TrainConfig):
    """ImageNet-pretrained MobileNetV3-Small with a fresh six-class classifier head."""
    import torch
    from torch import nn
    import torchvision

    weights = getattr(torchvision.models, cfg.weights)
    model = torchvision.models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(cfg.classes))
    return model


def build_optimizer(model, cfg: TrainConfig):
    """AdamW + cosine schedule + label-smoothed cross entropy, as recorded in the report."""
    import torch
    from torch import nn

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    return opt, sched, loss_fn


class TrashNetDataset:
    """PIL-lazy dataset: images are cached in memory by index, split table holds names only."""

    def __init__(self, frame, root: Path, transform):
        self.files = frame["file"].tolist()
        self.labels = frame["label"].tolist()
        self.root = root
        self.tf = transform
        self.cache: dict[int, object] = {}

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        from PIL import Image

        im = self.cache.get(i)
        if im is None:
            with Image.open(self.root / self.files[i]) as f:
                im = f.convert("RGB")
            self.cache[i] = im
        return self.tf(im), self.labels[i]


def evaluate(model, loader, device) -> float:
    """Plain accuracy; no TTA, test split is touched once by the caller."""
    import torch

    model.eval()
    correct = n = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += int((pred == y).sum())
            n += len(y)
    return correct / n if n else 0.0


def train(cfg: TrainConfig, df, *, progress: Callable[[int, float, float], None] | None = None,
          export: bool = True) -> dict[str, Any]:
    """Full fit + validation + best-checkpoint export. Returns the edge_training record.

    ``df`` is the split table from wastecollect.edge.data.make_split. ``progress`` receives
    (epoch, train_loss, val_acc) after each epoch; the CLI uses it to print. Set
    ``export=False`` for synthetic-data smoke tests that must not overwrite committed ONNX.
    """
    import torch

    from .data import make_split  # noqa: F401 - re-exported for callers importing from train

    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf_train, tf_eval = build_transforms(cfg)
    root = ROOT / cfg.img_dir
    generator = torch.Generator().manual_seed(cfg.seed)
    loader = lambda part, tf, bs, shuffle=False: torch.utils.data.DataLoader(  # noqa: E731
        TrashNetDataset(df[df.split == part], root, tf), batch_size=bs, shuffle=shuffle,
        num_workers=0, generator=generator if shuffle else None)
    dl_train = loader("train", tf_train, cfg.batch, True)
    dl_val = loader("val", tf_eval, cfg.val_batch)
    dl_test = loader("test", tf_eval, cfg.val_batch)

    model = build_model(cfg).to(device)
    opt, sched, loss_fn = build_optimizer(model, cfg)

    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    best, best_state, best_epoch = -1.0, None, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        total = count = 0.0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss) * len(y)
            count += len(y)
        sched.step()
        va = evaluate(model, dl_val, device)
        curve.append({"epoch": ep, "train_loss": total / count, "val_acc": va})
        if progress:
            progress(ep, total / count, va)
        if va > best:
            best, best_epoch = va, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - t0

    model.load_state_dict(best_state)
    test_acc = evaluate(model, dl_test, device)
    record = cfg.to_record()
    record["model"] = cfg.model_name  # stable key expected by the existing report
    record.update({
        "best_epoch": best_epoch,
        "best_val_acc": best,
        "test_acc_pytorch": test_acc,
        "train_seconds": train_seconds,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "versions": {"torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
                     "python": platform.python_version()},
        "split_counts": df["split"].value_counts().to_dict(),
        "curve": curve,
    })

    if export:
        import torchvision  # noqa: F401 - already imported by build_model

        out = ROOT / cfg.model_out
        out.parent.mkdir(parents=True, exist_ok=True)
        model.cpu().eval()
        torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(out), opset_version=17,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    return record
