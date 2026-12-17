"""Adaptive white-box attacks against classifier + FlowPure velocity detector.

Port of the JointPGD / JointFGSM / JointAPGD attacks used for the reconstruction monitor of the
main project, so that both detectors are attacked with identical optimisation logic:

    minimise  margin_loss(logits) + lambda_detector * max(0, score - threshold + detector_margin)

with score(x) = ||v(0, x)||^2 from FlowPure. Differences to the original, all because the
FlowPure score is deterministic and unconditional:
  - no EOT (every draw would give the same gradient), no prior noise, no label conditioning
  - the exact gradient through one network evaluation (no reconstruction, no BPDA)
Acceptance of a candidate is always decided by the real threshold (score <= threshold).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def seeded_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(int(seed) % (2**63 - 1))


@dataclass
class JointAttackResult:
    adversarial: Tensor
    target_labels: Tensor | None


class JointPGD:
    def __init__(
        self,
        classifier: nn.Module,
        detector: nn.Module,
        *,
        detector_threshold: float,
        epsilon: float = 8 / 255,
        alpha: float = 2 / 255,
        steps: int = 20,
        lambda_detector: float = 1.0,
        detector_margin: float = 0.0,
        targeted: bool = False,
        target_strategy: str = "next",
        confidence: float = 0.0,
        restarts: int = 1,
        random_start: bool = True,
        seed: int = 0,
    ):
        if not (0 < epsilon <= 1 and alpha > 0 and steps >= 1):
            raise ValueError("Require epsilon in (0,1], alpha > 0, steps >= 1")
        if restarts < 1:
            raise ValueError("restarts must be positive")
        if lambda_detector < 0 or confidence < 0 or detector_margin < 0:
            raise ValueError("lambda_detector, confidence and detector_margin must be nonnegative")
        if target_strategy not in ("random", "next", "least_likely"):
            raise ValueError("target_strategy must be random, next, or least_likely")
        if not math.isfinite(detector_threshold):
            raise ValueError("detector_threshold must be finite")
        self.classifier = classifier.requires_grad_(False)
        self.detector = detector.requires_grad_(False)
        self.detector_threshold = float(detector_threshold)
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.steps = int(steps)
        self.lambda_detector = float(lambda_detector)
        self.detector_margin = float(detector_margin)
        self.targeted = bool(targeted)
        self.target_strategy = target_strategy
        self.confidence = float(confidence)
        self.restarts = int(restarts)
        self.random_start = bool(random_start)
        self.seed = int(seed)

    # ------------------------------------------------------------------ #
    # Bausteine
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _targets(self, images: Tensor, labels: Tensor, seed: int) -> Tensor | None:
        if not self.targeted:
            return None
        logits = self.classifier(images)
        n_classes = logits.shape[1]
        if self.target_strategy == "next":
            return (labels + 1) % n_classes
        if self.target_strategy == "random":
            generator = seeded_generator(images.device, seed + 19)
            idx = torch.randint(n_classes - 1, labels.shape, device=images.device, generator=generator)
            return idx + (idx >= labels).long()
        return logits.masked_fill(
            F.one_hot(labels, n_classes).bool(), torch.finfo(logits.dtype).max
        ).argmin(dim=1)

    def _classification_loss(self, logits: Tensor, labels: Tensor, targets: Tensor | None) -> Tensor:
        if targets is None:
            true_logits = logits.gather(1, labels[:, None]).squeeze(1)
            other_logits = logits.masked_fill(
                F.one_hot(labels, logits.shape[1]).bool(), -torch.inf
            ).amax(dim=1)
            return (true_logits - other_logits + self.confidence).clamp_min(0)
        target_logits = logits.gather(1, targets[:, None]).squeeze(1)
        other_logits = logits.masked_fill(
            F.one_hot(targets, logits.shape[1]).bool(), -torch.inf
        ).amax(dim=1)
        return (other_logits - target_logits + self.confidence).clamp_min(0)

    def _hinge(self, score: Tensor, margin: float) -> Tensor:
        return (score - self.detector_threshold + margin).clamp_min(0)

    def _objective_gradient(self, images: Tensor, labels: Tensor,
                            targets: Tensor | None) -> tuple[Tensor, Tensor]:
        """Value and input gradient of the optimised objective (with detector_margin)."""
        with torch.enable_grad():
            adversarial = images.detach().requires_grad_(True)
            objective = self._classification_loss(self.classifier(adversarial), labels, targets)
            if self.lambda_detector:
                score = self.detector(adversarial)
                objective = objective + self.lambda_detector * self._hinge(score, self.detector_margin)
            gradient = torch.autograd.grad(objective.sum(), adversarial)[0]
        return objective.detach(), gradient.detach()

    def _initial_point(self, originals: Tensor, seed: int) -> Tensor:
        if not self.random_start:
            return originals.clone()
        generator = seeded_generator(originals.device, seed)
        noise = (2 * torch.rand(originals.shape, device=originals.device,
                                dtype=originals.dtype, generator=generator) - 1) * self.epsilon
        return self._project(originals + noise, originals)

    def _project(self, images: Tensor, originals: Tensor) -> Tensor:
        images = torch.maximum(torch.minimum(images, originals + self.epsilon),
                               originals - self.epsilon)
        return images.clamp(0, 1)

    # ------------------------------------------------------------------ #
    # Kandidaten-Bewertung mit dem echten (deployten) Detector
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _candidate_status(self, images: Tensor, labels: Tensor, targets: Tensor | None):
        logits = self.classifier(images)
        predictions = logits.argmax(dim=1)
        misclassified = predictions.ne(labels)
        targeted = predictions.eq(targets) if targets is not None else torch.zeros_like(misclassified)
        detector_hinge = self._hinge(self.detector(images), 0.0)
        accepted = detector_hinge <= 0
        cost = self._classification_loss(logits, labels, targets) + self.lambda_detector * detector_hinge
        return misclassified & accepted, targeted & accepted, cost

    def _prefer_candidate(self, candidate_joint, candidate_targeted, candidate_cost,
                          best_joint, best_targeted, best_cost) -> Tensor:
        if best_joint is None:
            return torch.ones_like(candidate_joint)
        if self.targeted:
            candidate_rank = candidate_targeted.long() * 2 + candidate_joint.long()
            best_rank = best_targeted.long() * 2 + best_joint.long()
        else:
            candidate_rank = candidate_joint.long()
            best_rank = best_joint.long()
        return (candidate_rank > best_rank) | ((candidate_rank == best_rank) & (candidate_cost < best_cost))

    def _new_tracker(self, labels: Tensor, targets: Tensor | None):
        """Keeps the best candidate per image over all restarts / iterates."""
        state: dict[str, Tensor | None] = {"images": None, "joint": None, "targeted": None, "cost": None}

        def consider(candidate: Tensor) -> None:
            joint, targeted_joint, cost = self._candidate_status(candidate, labels, targets)
            if state["images"] is None:
                state.update(images=candidate.clone(), joint=joint.clone(),
                             targeted=targeted_joint.clone(), cost=cost.clone())
                return
            use = self._prefer_candidate(joint, targeted_joint, cost,
                                         state["joint"], state["targeted"], state["cost"])
            state["images"] = torch.where(use[:, None, None, None], candidate, state["images"])
            state["joint"] = torch.where(use, joint, state["joint"])
            state["targeted"] = torch.where(use, targeted_joint, state["targeted"])
            state["cost"] = torch.where(use, cost, state["cost"])

        return state, consider

    def _check_inputs(self, images: Tensor, labels: Tensor) -> None:
        if images.ndim != 4 or labels.ndim != 1 or images.size(0) != labels.size(0):
            raise ValueError("Expected images [B,C,H,W] and labels [B]")
        if self.classifier.training or self.detector.training:
            raise ValueError("Call .eval() on classifier and detector before attacking")

    # ------------------------------------------------------------------ #
    # PGD
    # ------------------------------------------------------------------ #
    def run(self, images: Tensor, labels: Tensor, *, seed_offset: int = 0) -> JointAttackResult:
        self._check_inputs(images, labels)
        originals = images.detach()
        labels = labels.detach().long()
        base_seed = self.seed + int(seed_offset)
        targets = self._targets(originals, labels, base_seed)
        state, consider = self._new_tracker(labels, targets)

        for restart in range(self.restarts):
            adv = self._initial_point(originals, base_seed + restart * 170003 + 31)
            for _ in range(self.steps):
                _, gradient = self._objective_gradient(adv, labels, targets)
                with torch.no_grad():
                    adv = self._project(adv - self.alpha * gradient.sign(), originals)
            consider(adv)  # last iterate per restart (as torchattacks PGD)

        return JointAttackResult(state["images"].detach(), targets)

    def __call__(self, images: Tensor, labels: Tensor, *, seed_offset: int = 0) -> Tensor:
        return self.run(images, labels, seed_offset=seed_offset).adversarial


class JointFGSM(JointPGD):
    """Single sign-gradient step of size epsilon on the combined objective."""

    def __init__(self, classifier: nn.Module, detector: nn.Module, **kwargs):
        if int(kwargs.pop("steps", 1)) != 1:
            raise ValueError("JointFGSM is a single-step attack")
        epsilon = float(kwargs.get("epsilon", 8 / 255))
        kwargs.pop("alpha", None)
        kwargs.setdefault("random_start", False)
        super().__init__(classifier, detector, alpha=epsilon, steps=1, **kwargs)


def apgd_checkpoints(n_steps: int) -> list[int]:
    """Croce & Hein (2020): p0=0, p1=0.22, p_{j+1} = p_j + max(p_j - p_{j-1} - 0.03, 0.06)."""
    p = [0.0, 0.22]
    while p[-1] < 1.0:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    return sorted({int(math.ceil(x * n_steps)) for x in p[1:] if 0 < math.ceil(x * n_steps) < n_steps})


class JointAPGD(JointPGD):
    """APGD (Croce & Hein, 2020) on the combined objective; alpha is ignored (eta_0 = 2 eps)."""

    rho = 0.75
    momentum = 0.75

    def __init__(self, classifier: nn.Module, detector: nn.Module, **kwargs):
        super().__init__(classifier, detector, **kwargs)
        if self.steps < 2:
            raise ValueError("JointAPGD needs at least two optimization steps")
        self.last_step_size_reductions = 0

    def run(self, images: Tensor, labels: Tensor, *, seed_offset: int = 0) -> JointAttackResult:
        self._check_inputs(images, labels)
        originals = images.detach()
        labels = labels.detach().long()
        base_seed = self.seed + int(seed_offset)
        targets = self._targets(originals, labels, base_seed)
        state, consider = self._new_tracker(labels, targets)
        self.last_step_size_reductions = 0
        checkpoints = set(apgd_checkpoints(self.steps))
        batch = images.size(0)

        def bcast(mask: Tensor) -> Tensor:
            return mask[:, None, None, None]

        for restart in range(self.restarts):
            step_size = torch.full((batch,), 2 * self.epsilon, device=images.device, dtype=images.dtype)

            adv = self._initial_point(originals, base_seed + restart * 170003 + 31)
            loss, grad = self._objective_gradient(adv, labels, targets)
            consider(adv)
            best_loss, best_adv, best_grad = loss.clone(), adv.clone(), grad.clone()

            with torch.no_grad():  # x_1: first step without momentum
                previous = adv
                adv = self._project(adv - step_size.view(-1, 1, 1, 1) * grad.sign(), originals)
            prev_loss = loss

            last_checkpoint = 0
            successes = torch.zeros(batch, device=images.device)
            step_at_checkpoint = step_size.clone()
            best_at_checkpoint = best_loss.clone()

            for k in range(1, self.steps):
                loss, grad = self._objective_gradient(adv, labels, targets)
                consider(adv)
                successes += (loss < prev_loss).float()
                prev_loss = loss

                improved = loss < best_loss
                best_loss = torch.where(improved, loss, best_loss)
                best_adv = torch.where(bcast(improved), adv, best_adv)
                best_grad = torch.where(bcast(improved), grad, best_grad)

                if k in checkpoints:
                    interval = k - last_checkpoint
                    cond1 = successes < self.rho * interval
                    cond2 = (step_size == step_at_checkpoint) & (best_loss >= best_at_checkpoint)
                    reduce = cond1 | cond2
                    if reduce.any():
                        step_size = torch.where(reduce, step_size / 2, step_size)
                        adv = torch.where(bcast(reduce), best_adv, adv)
                        grad = torch.where(bcast(reduce), best_grad, grad)
                        previous = torch.where(bcast(reduce), best_adv, previous)
                        self.last_step_size_reductions += int(reduce.sum().item())
                    last_checkpoint = k
                    successes.zero_()
                    step_at_checkpoint = step_size.clone()
                    best_at_checkpoint = best_loss.clone()

                with torch.no_grad():
                    z = self._project(adv - step_size.view(-1, 1, 1, 1) * grad.sign(), originals)
                    new = self._project(
                        adv + self.momentum * (z - adv) + (1 - self.momentum) * (adv - previous),
                        originals,
                    )
                    previous, adv = adv, new

            consider(adv)  # last iterate x_N

        return JointAttackResult(state["images"].detach(), targets)


JOINT_ATTACKS = {"joint_fgsm": JointFGSM, "joint_pgd": JointPGD, "joint_apgd": JointAPGD}
