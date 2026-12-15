"""Training and deployment helpers shared by COVAL-Lite and full COVAL."""
from copy import deepcopy
from typing import Mapping, Optional

import torch
from torch import Tensor
import torch.nn.functional as F

from .augmentation import ConceptMap, remove_concepts, sample_multiscale_mask
from .imputation import HeteroscedasticConceptImputer
from .model import COVAL, PairedPredictor
from .training import _member_bce, coval_loss


class PredictorEMA:
    """Maintain Full's inference weights apart from the optimized predictor."""
    def __init__(self, predictor: PairedPredictor, decay: float = 0.995) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.model = deepcopy(predictor).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, predictor: PairedPredictor) -> None:
        source = predictor.state_dict()
        for key, tensor in self.model.state_dict().items():
            if tensor.is_floating_point():
                tensor.mul_(self.decay).add_(source[key], alpha=1 - self.decay)
            else:
                tensor.copy_(source[key])


def paired_loss(
    model: PairedPredictor, logits: Tensor, hidden: Tensor, targets: Tensor,
    raw_summary: Tensor, removed_summary: Tensor, *, alpha: float = 0.5,
    reconstruction: float = 0.25, alignment: float = 0.25,
) -> Tensor:
    """Original rows precede reduced rows. The caller supplies reconstruction coordinates."""
    if raw_summary.shape != removed_summary.shape or removed_summary.dtype != torch.bool:
        raise ValueError("expected Boolean removed_summary with shape [B,L]")
    original, reduced = logits.chunk(2)
    h_original, h_reduced = hidden.float().mean(1).chunk(2)
    task = coval_loss(original, reduced, targets, alpha=alpha)
    error = F.smooth_l1_loss(model.recon_head(h_reduced), raw_summary.float(), reduction="none")
    mask = removed_summary.float()
    rec = (error * mask).sum() / mask.sum().clamp_min(1.)
    rep = (1 - F.cosine_similarity(h_reduced, h_original.detach(), dim=-1)).mean()
    return task + reconstruction * rec + alignment * rep


def prepare_view(
    inputs: Mapping[str, Tensor], available: Tensor,
    imputer: Optional[HeteroscedasticConceptImputer], tau: float,
) -> dict[str, Tensor]:
    view = dict(inputs)
    if imputer is not None:
        if imputer.training or any(p.requires_grad for p in imputer.parameters()):
            raise ValueError("call imputer.freeze() before paired training or prediction")
        with torch.no_grad():
            view["summary"] = imputer.bayes_impute(inputs["summary"], available, tau)
    return view


def paired_step(
    model: PairedPredictor, inputs: Mapping[str, Tensor], targets: Tensor,
    optimizer: torch.optim.Optimizer, mapping: ConceptMap, available: Tensor,
    *, warmup: bool = False, imputer: Optional[HeteroscedasticConceptImputer] = None,
    ema: Optional[PredictorEMA] = None, tau: float = 1., generator: Optional[torch.Generator] = None,
    drop: Optional[Tensor] = None, valid_summary: Optional[Tensor] = None,
) -> float:
    """One classifier update. Omit the frozen imputer and EMA to train Lite."""
    if available.shape != (len(targets), mapping.num_concepts) or available.dtype != torch.bool:
        raise ValueError("available must be Boolean [B,C] for all concepts")
    if valid_summary is not None and (
        valid_summary.dtype != torch.bool or valid_summary.shape != inputs["summary"].shape
    ):
        raise ValueError("valid_summary must be Boolean [B,L]")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    original = prepare_view(inputs, available, imputer, tau)
    if warmup:
        loss = _member_bce(model(original), targets)
    else:
        if drop is None:
            drop = sample_multiscale_mask(len(targets), mapping.num_concepts,
                                          device=available.device, generator=generator)
        # Reduce the raw inputs before calling the frozen imputer again.
        raw_reduced = remove_concepts(inputs, drop, mapping)
        reduced = prepare_view(raw_reduced, available & ~drop, imputer, tau)
        paired = {key: torch.cat((value, reduced[key])) for key, value in original.items()}
        logits, hidden = model.forward_with_hidden(paired)
        removed = (available & drop)[:, mapping.summary_to_concept.to(available.device)]
        if valid_summary is not None:
            removed = removed & valid_summary
        loss = paired_loss(model, logits, hidden, targets, inputs["summary"], removed)
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite paired loss")
    loss.backward()
    optimizer.step()
    if ema is not None:
        ema.update(model)
    return float(loss.detach())


@torch.inference_mode()
def paired_predict(
    predictor: COVAL, inputs: Mapping[str, Tensor], available: Tensor,
    *, imputer: Optional[HeteroscedasticConceptImputer] = None, tau: float = 1.,
) -> Tensor:
    """Use the selected predictor and, for Full, the same frozen imputer."""
    predictor.eval()
    logits = predictor(prepare_view(inputs, available, imputer, tau))
    return logits[..., 0].float().sigmoid().mean(1)
