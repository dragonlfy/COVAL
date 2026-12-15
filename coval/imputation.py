"""Full COVAL's source-trained heteroscedastic imputer and shrinkage rule."""
from typing import Optional

import torch
from torch import Tensor, nn

from .augmentation import ConceptMap, sample_multiscale_mask


class MaskedKeyConceptBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, observed: Tensor) -> Tensor:
        # For fully masked rows only concept identities remain. Unblock keys
        # in these rows to avoid the softmax of an all-negative-infinity vector.
        safe = torch.where(observed.any(dim=1, keepdim=True), observed, torch.ones_like(observed))
        h = self.norm1(x)
        update, _ = self.attn(h, h, h, key_padding_mask=~safe, need_weights=False)
        x = x + update
        return x + self.ffn(self.norm2(x))


class HeteroscedasticConceptImputer(nn.Module):
    """Pack each concept's summary coordinates into one attention token."""

    def __init__(self, mapping: ConceptMap, *, d_model: int = 96, n_layers: int = 3) -> None:
        super().__init__()
        ids = mapping.summary_to_concept.detach().cpu().clone()
        if not ids.numel() or d_model <= 0 or d_model % 4 or n_layers < 1:
            raise ValueError("need summary columns, positive width divisible by four and at least one layer")
        self.n_concepts = mapping.num_concepts
        counts = [0] * self.n_concepts
        slots = []
        for c in ids.tolist():
            slots.append(counts[c])
            counts[c] += 1
        self.max_stats = max(counts)
        self.register_buffer("col_to_concept", ids)
        self.register_buffer("col_to_slot", torch.tensor(slots, dtype=torch.long))
        self.register_buffer("baseline", mapping.missing_summary.detach().float().cpu().clone())
        self.in_w = nn.Parameter(torch.randn(self.n_concepts, self.max_stats, d_model) * 0.05)
        self.in_b = nn.Parameter(torch.zeros(self.n_concepts, d_model))
        self.concept_id = nn.Parameter(torch.randn(1, self.n_concepts, d_model) * 0.05)
        self.blocks = nn.ModuleList([MaskedKeyConceptBlock(d_model, 4, 0.1) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_w = nn.Parameter(torch.randn(self.n_concepts, d_model, self.max_stats * 2) * 0.05)
        self.out_b = nn.Parameter(torch.zeros(self.n_concepts, self.max_stats * 2))

    def forward(self, summary: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
        """Return raw means and clipped log variances for each summary."""
        if summary.ndim != 2 or summary.shape[1] != len(self.col_to_slot):
            raise ValueError("expected finite summary [B,L] with the fitted column order")
        if observed.shape != (len(summary), self.n_concepts) or observed.dtype != torch.bool:
            raise ValueError("expected Boolean concept availability [B,C]")
        packed = summary.new_zeros((len(summary), self.n_concepts, self.max_stats))
        packed[:, self.col_to_concept, self.col_to_slot] = summary
        obs = observed.to(summary.dtype).unsqueeze(-1)
        packed = packed * obs
        tokens = (torch.einsum("bcs,csd->bcd", packed, self.in_w) + self.in_b[None]) * obs + self.concept_id
        for block in self.blocks:
            tokens = block(tokens, observed)
        out = torch.einsum("bcd,cdk->bck", self.out_norm(tokens), self.out_w) + self.out_b[None]
        mean, logvar = out.chunk(2, dim=-1)
        return (mean[:, self.col_to_concept, self.col_to_slot],
                logvar[:, self.col_to_concept, self.col_to_slot].clamp(-4.0, 4.0))

    def bayes_impute(self, summary: Tensor, observed: Tensor, tau: float = 1.0) -> Tensor:
        """Shrink uncertain estimates toward the baseline, keeping observed values."""
        if tau < 0:
            raise ValueError("tau must be nonnegative")
        mean, logvar = self(summary.float(), observed)
        weight = 1.0 / (1.0 + tau * torch.exp(logvar))
        fused = weight * mean.clamp(-5., 5.) + (1.0 - weight) * self.baseline[None]
        return torch.where(observed[:, self.col_to_concept], summary, fused.to(summary.dtype))

    def freeze(self):
        return self.eval().requires_grad_(False)


def imputation_loss(
    imputer: HeteroscedasticConceptImputer, summary: Tensor, observed: Tensor, drop: Tensor,
    *, kept_weight: float = 0.05, valid_summary: Optional[Tensor] = None,
) -> Tensor:
    """Masked NLL and an auxiliary kept-entry MSE. No outcome is supplied."""
    if drop.shape != observed.shape or drop.dtype != torch.bool or observed.dtype != torch.bool:
        raise ValueError("observed and drop must be Boolean masks with matching shape")
    remaining = observed & ~drop
    mean, logvar = imputer(summary, remaining)
    # Match the training implementation, including its squared-error cap.
    sq = (summary.float() - mean.float()).square().clamp_max(25.0)
    lv = logvar.float()
    nll = 0.5 * (torch.exp(-lv) * sq + lv)
    removed = (observed & drop)[:, imputer.col_to_concept]
    kept = remaining[:, imputer.col_to_concept]
    # Supplying coordinate validity also excludes individual missing
    # statistics, such as an undefined slope, from both loss terms.
    if valid_summary is not None:
        if valid_summary.shape != summary.shape or valid_summary.dtype != torch.bool:
            raise ValueError("valid_summary must be Boolean [B,L]")
        removed = removed & valid_summary
        kept = kept & valid_summary
    removed, kept = removed.float(), kept.float()
    return ((nll * removed).sum() / removed.sum().clamp_min(1.)
            + kept_weight * (sq * kept).sum() / kept.sum().clamp_min(1.))


def imputation_step(
    imputer: HeteroscedasticConceptImputer, summary: Tensor, observed: Tensor,
    optimizer: torch.optim.Optimizer, *, generator: Optional[torch.Generator] = None,
    drop: Optional[Tensor] = None, valid_summary: Optional[Tensor] = None,
) -> float:
    """One outcome-free source update before freezing the imputer."""
    imputer.train()
    if drop is None:
        drop = sample_multiscale_mask(len(summary), imputer.n_concepts, device=summary.device,
                                      low=0.05, high=0.75, generator=generator)
    optimizer.zero_grad(set_to_none=True)
    loss = imputation_loss(imputer, summary, observed, drop, valid_summary=valid_summary)
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite imputation loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(imputer.parameters(), 2.0)
    optimizer.step()
    return float(loss.detach())
