"""Calibrate the FlowPure velocity-score threshold on clean validation images only.

Decision rule: flag iff ||v(0,x)||^2 > threshold; threshold = (1 - fpr) quantile of clean
validation scores (same rule as the main project). The validation split is disjoint from the
FlowPure training data (train_flowpure_custom.py trains on the 90 % train part).

Aufruf (aus dem FlowPure-Root):
  python scripts/calibrate_flowpure.py --dataset cifar10 --arch resnet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FLOWPURE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FLOWPURE_ROOT))

import torch
import yaml

from detection.common import (DEFAULT_DATA_DIR, FLOWPURE_GRID, build_datamodule, resolve_device,
                              split_dataset, threshold_at_fpr)
from detection.flowpure_monitor import (IMAGE_SIZE, default_classifier_checkpoint,
                                        default_flowpure_checkpoint, load_flowpure)


def default_threshold_path(dataset: str, arch: str, fpr: float) -> Path:
    return FLOWPURE_ROOT / "evaluation" / "flowpure" / "thresholds" / \
        f"threshold_{dataset}_{arch}_velocity_fpr{fpr:g}.yaml"


def calibrate(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device)
    classifier = Path(args.classifier or default_classifier_checkpoint(args.dataset, args.arch))
    flowpure_path = Path(args.flowpure or default_flowpure_checkpoint(args.dataset, args.arch))
    detector, meta = load_flowpure(flowpure_path, device, dataset=args.dataset, arch=args.arch,
                                   classifier=classifier)

    datamodule = build_datamodule(args.dataset, args.data_dir, args.batch_size, args.num_workers)
    split_dataset(datamodule, "val")
    scores = []
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(datamodule.val_dataloader()):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            scores.append(detector(images.to(device)).float().cpu())
    if not scores:
        raise RuntimeError("No clean validation images were loaded")
    scores = torch.cat(scores)
    if len(scores) < 100:
        raise ValueError("Fewer than 100 clean validation images; increase --max_batches")
    threshold = threshold_at_fpr(scores, args.fpr)

    metadata = {
        "detector_threshold": threshold,
        "metric": "velocity",
        "target_fpr": float(args.fpr),
        "empirical_clean_fpr": float((scores > threshold).float().mean()),
        "n_calibration_samples": len(scores),
        "score_quantiles": {q: float(torch.quantile(scores.double(), q)) for q in (0.05, 0.5, 0.95)},
        **FLOWPURE_GRID,
        "dataset": args.dataset,
        "arch": args.arch,
        "image_size": IMAGE_SIZE[args.dataset],
        "classifier_checkpoint": str(classifier.expanduser().resolve()),
        "flow_checkpoint": str(flowpure_path.expanduser().resolve()),
        "flowpure_step": int(meta["step"]),
        "calibration_split": "clean_validation",
        "decision_rule": "flag if ||v(0,x)||^2 > detector_threshold",
    }
    output = Path(args.output or default_threshold_path(args.dataset, args.arch, args.fpr))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(metadata, stream, sort_keys=False)
    print(f"Saved {output}; n={len(scores)}, velocity threshold={threshold:.6g}, "
          f"target FPR={args.fpr:.1%}, empirical clean FPR={metadata['empirical_clean_fpr']:.2%}")
    return metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(IMAGE_SIZE))
    p.add_argument("--arch", required=True, choices=["resnet", "densenet"])
    p.add_argument("--classifier", default=None, help="Default: newest last.ckpt under checkpoints/classifier")
    p.add_argument("--flowpure", default=None, help="Default: resources/checkpoints/flowpure_pgd/<ds>_<arch>_300000.pth")
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args()


if __name__ == "__main__":
    calibrate(parse_args())
