"""Evaluate FlowPure (velocity score) as adversarial detector.

Classifier-only attacks (fgsm, pgd, apgd; torchattacks, as in the main project): the
adversarial examples depend only on the classifier, FlowPure then has to detect them.
Joint white-box attacks (joint_fgsm, joint_pgd, joint_apgd): the attack sees classifier and
FlowPure detector and must fool the classifier while staying below the calibrated threshold.

Outputs <stem>_scores.csv (one row per image and condition) and <stem>_summary.csv with the
same columns as the main project's run_analysis (metric name: velocity), plus <stem>_params.yaml.

Aufruf (aus dem FlowPure-Root):
  python scripts/eval_flowpure.py --dataset cifar10 --arch resnet --attack pgd
  python scripts/eval_flowpure.py --dataset cifar10 --arch resnet --attack joint_pgd --steps 20 --restarts 2
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

FLOWPURE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FLOWPURE_ROOT))

import numpy as np
import pandas as pd
import torch
import yaml

from detection.common import (DEFAULT_DATA_DIR, FLOWPURE_GRID, FLOWPURE_NFE, build_datamodule,
                              build_subset_loader, detection_metrics, load_classifier,
                              resolve_device, seed_torch)
from detection.flowpure_monitor import (IMAGE_SIZE, default_classifier_checkpoint,
                                        default_flowpure_checkpoint, load_flowpure)
from detection.joint_attacks import JOINT_ATTACKS

CLASSIFIER_ATTACKS = ("fgsm", "pgd", "apgd")
METRIC = "velocity"


def default_threshold_path(dataset: str, arch: str, fpr: float = 0.05) -> Path:
    return FLOWPURE_ROOT / "evaluation" / "flowpure" / "thresholds" / \
        f"threshold_{dataset}_{arch}_velocity_fpr{fpr:g}.yaml"


def load_threshold(path: Path, *, dataset: str, arch: str, classifier: Path, flowpure: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict) or "detector_threshold" not in payload:
        raise ValueError(f"{path} has no detector_threshold")
    expected = {"metric": METRIC, "calibration_split": "clean_validation", "dataset": dataset, "arch": arch,
                **FLOWPURE_GRID}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{path}: incompatible {key}: expected {value!r}, found {payload.get(key)!r}")
    for key, actual in (("classifier_checkpoint", classifier), ("flow_checkpoint", flowpure)):
        if Path(payload.get(key, "")).resolve() != actual.resolve():
            raise ValueError(f"{path}: {key} {payload.get(key)} does not match {actual}")
    if not np.isfinite(float(payload["detector_threshold"])):
        raise ValueError("detector_threshold must be finite")
    return payload


def lambda_value(text: str) -> float | str:
    """Float, or "inv_tau" for lambda = 1 / threshold (detector term becomes max(0, score/tau - 1))."""
    return text if text == "inv_tau" else float(text)


def build_attack(args, classifier, detector, threshold: float | None):
    eps, alpha = args.epsilon, args.alpha
    steps = args.steps if args.steps is not None else (1 if args.attack.endswith("fgsm") else 10)
    if args.attack in CLASSIFIER_ATTACKS:
        from torchattacks import APGD, FGSM, PGD
        if args.attack == "fgsm":
            return FGSM(classifier, eps=eps), {"attack": "fgsm", "epsilon": eps}
        if args.attack == "pgd":
            return (PGD(classifier, eps=eps, alpha=alpha, steps=steps),
                    {"attack": "pgd", "epsilon": eps, "alpha": alpha, "steps": steps})
        return APGD(classifier, eps=eps, steps=steps), {"attack": "apgd", "epsilon": eps, "steps": steps}

    if threshold is None:
        raise ValueError("Joint attacks require a calibrated threshold file")
    # auto: FGSM ohne Zufallsstart (wie JointFGSM und die Joint-Configs des Hauptprojekts), sonst mit
    random_start = {"on": True, "off": False}.get(args.random_start, args.attack != "joint_fgsm")
    lambda_detector = 1.0 / threshold if args.lambda_detector == "inv_tau" else args.lambda_detector
    attack = JOINT_ATTACKS[args.attack](
        classifier, detector, detector_threshold=threshold, epsilon=eps, alpha=alpha, steps=steps,
        lambda_detector=lambda_detector, detector_margin=args.detector_margin,
        targeted=args.targeted, target_strategy=args.target_strategy, confidence=args.confidence,
        restarts=args.restarts, random_start=random_start, seed=args.seed,
    )
    return attack, {
        "attack": args.attack, "epsilon": eps, "alpha": attack.alpha, "steps": attack.steps,
        "detector_metric": METRIC, "detector_threshold": threshold,
        "lambda_detector": attack.lambda_detector, "detector_margin": attack.detector_margin,
        "targeted": attack.targeted, "target_strategy": attack.target_strategy,
        "confidence": attack.confidence, "eot_samples": 1, "eval_eot_samples": 1,
        "restarts": attack.restarts, "random_start": attack.random_start, "bpda_clamp": False,
    }


def timed_score(detector, images: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Velocity score + wall clock per image in ms (cost axis, like rec_ms in the main project)."""
    if images.is_cuda:
        torch.cuda.synchronize(images.device)
    start = time.perf_counter()
    with torch.no_grad():
        scores = detector(images)
    if images.is_cuda:
        torch.cuda.synchronize(images.device)
    return scores.float().cpu(), (time.perf_counter() - start) * 1e3 / images.size(0)


def run_batches(args, loader, classifier, detector, attack, device) -> dict[str, np.ndarray]:
    is_joint = args.attack in JOINT_ATTACKS
    out: dict[str, list] = {k: [] for k in (
        "label", "clean_y_pred", "adv_y_pred", "target_label", "clean_velocity", "adv_velocity",
        "clean_rec_ms", "adv_rec_ms")}
    seed_torch(args.seed)
    n_batches = len(loader)
    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        if is_joint:
            result = attack.run(images, labels, seed_offset=batch_idx)
            x_adv, targets = result.adversarial, result.target_labels
        else:
            with torch.enable_grad():
                x_adv = attack(images, labels)
            targets = None
        with torch.no_grad():
            out["clean_y_pred"].append(classifier(images).argmax(dim=1).cpu())
            out["adv_y_pred"].append(classifier(x_adv).argmax(dim=1).cpu())
        for prefix, x in (("clean", images), ("adv", x_adv)):
            scores, ms = timed_score(detector, x)
            out[f"{prefix}_velocity"].append(scores)
            out[f"{prefix}_rec_ms"].append(torch.full((x.size(0),), ms))
        out["label"].append(labels.cpu())
        out["target_label"].append((targets if targets is not None else torch.full_like(labels, -1)).cpu())
        if (batch_idx + 1) % 10 == 0 or batch_idx + 1 == n_batches:
            print(f"[BATCH] {batch_idx + 1}/{n_batches}", flush=True)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def build_scores_table(res: dict[str, np.ndarray], experiment: str, split: str,
                       dataset_idx: np.ndarray) -> pd.DataFrame:
    labels = res["label"].astype(int)
    clean_correct = res["clean_y_pred"] == labels
    attack_success = res["adv_y_pred"] != labels
    target_labels = res["target_label"].astype(int)
    targeted_success = clean_correct & (target_labels >= 0) & (res["adv_y_pred"] == target_labels)
    frames = []
    for condition, is_adv in (("clean", 0), ("adv", 1)):
        frames.append(pd.DataFrame({
            "experiment": experiment, "split": split, **FLOWPURE_GRID, "nfe": FLOWPURE_NFE,
            "dataset_idx": dataset_idx, "label": labels, "condition": condition, "is_adv": is_adv,
            "y_pred": res[f"{condition}_y_pred"].astype(int), "attack_success": attack_success,
            "clean_correct": clean_correct, "target_label": target_labels,
            "targeted_success": targeted_success, "rec_ms": res[f"{condition}_rec_ms"],
            METRIC: res[f"{condition}_velocity"],
        }))
    return pd.concat(frames, ignore_index=True)


def build_summary(scores: pd.DataFrame, experiment: str, params: dict,
                  threshold: float | None) -> pd.DataFrame:
    clean = scores[scores["is_adv"] == 0]
    adv = scores[scores["is_adv"] == 1]
    eligible = adv["clean_correct"].to_numpy(dtype=bool)
    misclassified = adv["attack_success"].to_numpy(dtype=bool)
    targeted = adv["targeted_success"].to_numpy(dtype=bool)
    has_targets = bool((adv["target_label"] >= 0).any())
    n_eligible, n_success = int(eligible.sum()), int((eligible & misclassified).sum())
    row = {
        "experiment": experiment, "split": str(scores["split"].iloc[0]), "n_samples": len(clean),
        "n_clean_correct": n_eligible, **params, **FLOWPURE_GRID, "nfe": FLOWPURE_NFE,
        "rec_ms_median": float(scores["rec_ms"].median()),
        "clean_acc": n_eligible / len(clean) if len(clean) else float("nan"),
        "asr_all": float(misclassified.mean()),
        "asr_clean_correct": n_success / n_eligible if n_eligible else float("nan"),
        "targeted_asr_clean_correct": (int((eligible & targeted).sum()) / n_eligible
                                       if n_eligible and has_targets else float("nan")),
    }
    for key, value in detection_metrics(scores["is_adv"].to_numpy(),
                                        scores[METRIC].to_numpy(dtype=float)).items():
        row[f"{key}_{METRIC}"] = value
    if threshold is not None:
        # Deployed detector: accepted iff score <= threshold. For classifier-only attacks this
        # is the share of successful attacks that FlowPure lets through (not attacked directly).
        accepted = adv[METRIC].to_numpy(dtype=float) <= threshold
        joint = eligible & misclassified & accepted
        row["joint_asr_clean_correct"] = int(joint.sum()) / n_eligible if n_eligible else float("nan")
        row["evasion_given_success"] = int(joint.sum()) / n_success if n_success else float("nan")
        row["targeted_joint_asr_clean_correct"] = (int((eligible & targeted & accepted).sum()) / n_eligible
                                                   if n_eligible and has_targets else float("nan"))
        row["empirical_clean_fpr"] = float((clean[METRIC].to_numpy(dtype=float) > threshold).mean())
    return pd.DataFrame([row])


def main(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    classifier_path = Path(args.classifier or default_classifier_checkpoint(args.dataset, args.arch))
    flowpure_path = Path(args.flowpure or default_flowpure_checkpoint(args.dataset, args.arch))
    classifier = load_classifier(classifier_path, device)
    detector, meta = load_flowpure(flowpure_path, device, dataset=args.dataset, arch=args.arch,
                                   classifier=classifier_path)

    threshold_path = Path(args.threshold_file) if args.threshold_file else default_threshold_path(args.dataset, args.arch)
    threshold, threshold_payload = None, None
    if threshold_path.is_file():
        threshold_payload = load_threshold(threshold_path, dataset=args.dataset, arch=args.arch,
                                           classifier=classifier_path, flowpure=flowpure_path)
        threshold = float(threshold_payload["detector_threshold"])
    elif args.threshold_file or args.attack in JOINT_ATTACKS:
        raise FileNotFoundError(f"Threshold file {threshold_path} missing; run scripts/calibrate_flowpure.py first")

    attack, attack_params = build_attack(args, classifier, detector, threshold)
    datamodule = build_datamodule(args.dataset, args.data_dir, args.batch_size)
    loader, dataset_idx = build_subset_loader(datamodule, args.batch_size, args.subset_size,
                                              split=args.split, seed=args.subset_seed)

    experiment = args.experiment_name or f"flowpure_{args.dataset}_{args.arch}_{args.attack}"
    output_dir = Path(args.output_dir or FLOWPURE_ROOT / "evaluation" / "flowpure" / f"{args.dataset}_{args.arch}" / args.attack)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{experiment}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"Starting {args.split} evaluation: {experiment} (threshold={threshold})")
    res = run_batches(args, loader, classifier, detector, attack, device)
    params = {
        **attack_params, "detector": "flowpure_velocity", "seed": args.seed,
        "subset_size": args.subset_size, "subset_seed": args.subset_seed, "batch_size": args.batch_size,
        "classifier_checkpoint": str(classifier_path.resolve()),
        "flow_checkpoint": str(flowpure_path.resolve()), "flowpure_step": int(meta["step"]),
        "threshold_file": str(threshold_path.resolve()) if threshold is not None else None,
        "detector_threshold": threshold,
    }
    scores = build_scores_table(res, experiment, args.split, dataset_idx)
    summary = build_summary(scores, experiment, params, threshold)

    show = [c for c in ("clean_acc", "asr_clean_correct", f"auroc_{METRIC}", f"tpr_at_5fpr_{METRIC}",
                        f"fpr_at_95tpr_{METRIC}", "joint_asr_clean_correct", "evasion_given_success",
                        "empirical_clean_fpr", "rec_ms_median") if c in summary.columns]
    print("\n" + summary[show].round(4).to_string(index=False) + "\n")
    for frame, suffix in ((scores, "scores"), (summary, "summary")):
        path = output_dir / f"{stem}_{suffix}.csv"
        frame.to_csv(path, index=False)
        print(f"[INFO] Saved {path}")
    with (output_dir / f"{stem}_params.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump({**params, "args": vars(args)}, stream, sort_keys=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(IMAGE_SIZE))
    p.add_argument("--arch", required=True, choices=["resnet", "densenet"])
    p.add_argument("--attack", required=True, choices=[*CLASSIFIER_ATTACKS, *JOINT_ATTACKS])
    p.add_argument("--classifier", default=None, help="Default: newest last.ckpt under checkpoints/classifier")
    p.add_argument("--flowpure", default=None, help="Default: resources/checkpoints/flowpure_pgd/<ds>_<arch>_300000.pth")
    p.add_argument("--threshold_file", default=None,
                   help="Default: evaluation/flowpure/thresholds/threshold_<ds>_<arch>_velocity_fpr0.05.yaml")
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--subset_size", type=int, default=1000)
    p.add_argument("--subset_seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    # attack (defaults as in the main project's build_attack / joint config)
    p.add_argument("--epsilon", type=float, default=8 / 255)
    p.add_argument("--alpha", type=float, default=2 / 255)
    p.add_argument("--steps", type=int, default=None, help="Default: 1 for (joint_)fgsm, else 10")
    p.add_argument("--restarts", type=int, default=1)
    p.add_argument("--lambda_detector", type=lambda_value, default=1.0,
                   help="Weight of the detector term, or inv_tau for 1/threshold")
    p.add_argument("--detector_margin", type=float, default=0.0)
    p.add_argument("--targeted", action="store_true")
    p.add_argument("--target_strategy", choices=("random", "next", "least_likely"), default="next")
    p.add_argument("--confidence", type=float, default=0.0)
    p.add_argument("--random_start", choices=("auto", "on", "off"), default="auto",
                   help="auto: off for joint_fgsm, on for joint_pgd/joint_apgd (as in the main project)")
    p.add_argument("--experiment_name", default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
