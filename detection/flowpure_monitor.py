"""FlowPure detector: score(x) = ||v_theta(0, x)||_2^2 (Collaert et al. 2025, Sec. 3.3).

The velocity field at t=0 (adversarial end of the learned path) is large for inputs far
from the clean data distribution. Larger score = more anomalous; flag iff score > threshold.
The score is a single network evaluation, deterministic and unconditional (no label, no noise),
so a white-box attack gets the exact gradient through one forward/backward pass.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

import score_sde.models.utils as mutils

FLOWPURE_ROOT = Path(__file__).resolve().parent.parent
NCSNPP_CONFIG = FLOWPURE_ROOT / "diffusion_configs" / "cifar10.yml"
IMAGE_SIZE = {"cifar10": 32, "gtsrb": 32, "tiny_imagenet": 64}
CKPT_SUBDIR = {"cifar10": "cifar", "gtsrb": "gtsrb", "tiny_imagenet": "tiny_imagenet"}
TRAINED_STEPS = 300000


class FlowPureVelocity(nn.Module):
    """Wraps the trained NCSN++ velocity network; forward returns the per-image detection score."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def velocity(self, images: Tensor) -> Tensor:
        # Training called RevDiff(net)(t, x) == net(x, t); images in [0, 1] (config: centered=True,
        # i.e. no rescaling inside NCSN++), exactly as during FlowPure training.
        t = torch.zeros(images.size(0), device=images.device, dtype=images.dtype)
        return self.net(images, t)

    def forward(self, images: Tensor) -> Tensor:
        return self.velocity(images).flatten(1).pow(2).sum(dim=1)


def default_flowpure_checkpoint(dataset: str, arch: str) -> Path:
    return FLOWPURE_ROOT / "resources" / "checkpoints" / "flowpure_pgd" / f"{dataset}_{arch}_{TRAINED_STEPS}.pth"


def default_classifier_checkpoint(dataset: str, arch: str) -> Path:
    """last.ckpt of the newest timestamp folder (same rule as scripts/train_grid.sh)."""
    root = FLOWPURE_ROOT / "checkpoints" / "classifier" / CKPT_SUBDIR[dataset] / f"{arch}.ckpt"
    runs = sorted(p for p in root.glob("*/") if p.is_dir())
    if not runs or not (runs[-1] / "last.ckpt").is_file():
        raise FileNotFoundError(f"No last.ckpt under {root}")
    return runs[-1] / "last.ckpt"


def load_flowpure(path: str | Path, device: torch.device, *, dataset: str | None = None,
                  arch: str | None = None, classifier: str | Path | None = None) -> tuple[FlowPureVelocity, dict]:
    """Loads a checkpoint written by scripts/train_flowpure_custom.py.

    Format: [model_state (DataParallel, 'module.' prefix), optim_state, step, meta]. The meta
    entry (dataset, arch, classifier, image_size) is checked against the evaluated run so that
    a FlowPure model is never paired with the wrong dataset or victim classifier.
    """
    states = torch.load(path, map_location="cpu")
    if len(states) < 4 or not isinstance(states[3], dict):
        raise ValueError(f"{path}: expected [model, optim, step, meta] from train_flowpure_custom.py")
    state_dict, step, meta = states[0], int(states[2]), dict(states[3])
    meta["step"] = step
    if dataset is not None and meta.get("dataset") != dataset:
        raise ValueError(f"{path} was trained on {meta.get('dataset')!r}, not {dataset!r}")
    if arch is not None and meta.get("arch") != arch:
        raise ValueError(f"{path} was trained against {meta.get('arch')!r}, not {arch!r}")
    if classifier is not None and meta.get("classifier") is not None:
        if Path(meta["classifier"]).name != Path(classifier).name or \
                Path(meta["classifier"]).parent.name != Path(classifier).parent.name:
            raise ValueError(f"{path} was trained against {meta['classifier']}, not {classifier}")

    config = mutils.parse_config(str(NCSNPP_CONFIG))
    config.data.image_size = int(meta["image_size"])
    net = mutils.create_model(config).module  # create_model wraps in DataParallel
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    net.load_state_dict(state_dict, strict=True)
    model = FlowPureVelocity(net).to(device).eval().requires_grad_(False)
    return model, meta
