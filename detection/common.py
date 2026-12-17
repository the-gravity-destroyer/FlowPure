"""Shared helpers, kept identical to the evaluation code of the main project where it matters
(subset selection, threshold rule, detection metrics), so results are directly comparable."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset

from data.dataloader import DataModuleFactory
from models.classifier.classifier import Classifier

DATA_VARIANT = "flow_matching"  # images in [0, 1], no augmentation
DEFAULT_DATA_DIR = "/home/leonis/project_datasets"

# Placeholder monitor "grid" so the CSVs share the columns of the main project. The velocity
# score is one network evaluation -> nfe = 1. guidance_scale is not applicable (0.0, not NaN,
# because pandas groupby drops NaN keys).
FLOWPURE_GRID = {"t_star": 0.0, "guidance_scale": 0.0, "solver": "euler", "n_steps": 1}
FLOWPURE_NFE = 1


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_classifier(path: str | Path, device: torch.device) -> Classifier:
    return Classifier.load_from_checkpoint(str(path), map_location="cpu").eval().requires_grad_(False).to(device)


def build_datamodule(dataset: str, data_dir: str, batch_size: int, num_workers: int = 0):
    datamodule = DataModuleFactory.create(dataset_name=dataset, model_type=DATA_VARIANT,
                                          data_dir=data_dir, batch_size=batch_size,
                                          num_workers=num_workers)
    datamodule.prepare_data()
    return datamodule


def split_dataset(datamodule, split: str):
    if split == "val":
        datamodule.setup("validate")
        return datamodule.val_dataset
    if split == "test":
        datamodule.setup("predict")
        return datamodule.test_dataset
    raise ValueError("split must be val or test")


def build_subset_loader(datamodule, batch_size: int, subset_size: int | None,
                        split: str = "test", seed: int = 42) -> tuple[DataLoader, np.ndarray]:
    """Same subset rule as the main project: randperm(len(split), seed)[:subset_size]."""
    dataset = split_dataset(datamodule, split)
    if subset_size is None:
        indices = list(range(len(dataset)))
    else:
        if subset_size < 1:
            raise ValueError("subset_size must be positive")
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:subset_size].tolist()
    print(f"[SUBSET] {len(indices)} images from {split} (first indices: {indices[:5]})")
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=datamodule._collate)
    return loader, np.asarray(indices)


def threshold_at_fpr(scores: torch.Tensor, target_fpr: float) -> float:
    """For reject iff score > threshold, bound empirical clean FPR."""
    if scores.ndim != 1 or scores.numel() == 0 or not torch.isfinite(scores).all():
        raise ValueError("Calibration requires nonempty, finite per-image anomaly scores")
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be in (0,1)")
    return float(torch.quantile(scores.double(), 1 - target_fpr, interpolation="higher").item())


def detection_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_5fpr": float(tpr[np.searchsorted(fpr, 0.05, side="right") - 1]),
        "fpr_at_95tpr": float(fpr[np.searchsorted(tpr, 0.95, side="left")]),
    }
