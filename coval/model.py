"""The active COVAL prediction path: numerical embeddings and a TabM ensemble."""

from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
import rtdl_num_embeddings as rtdl
import tabm


class COVAL(nn.Module):
    """Concept-aware summary/trajectory encoder with an official TabM head.

    The trajectory branch averages embeddings over sampling points.
    The order of those points does not affect the pooled representation.
    """

    def __init__(
        self,
        summary_bins: Sequence[Tensor],
        trajectory_bins: Sequence[Tensor],
        *,
        embedding_dim: int = 16,
        k: int = 32,
        n_blocks: int = 2,
        d_block: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not summary_bins or not trajectory_bins:
            raise ValueError("both branches need at least one numeric feature")
        self.d = embedding_dim
        self.hidden_dim = d_block
        self.n_summary = len(summary_bins)
        self.n_fields = len(trajectory_bins)
        self.summary_embedding = rtdl.PiecewiseLinearEmbeddings(
            summary_bins, self.d, activation=False, version="B"
        )
        self.field_embedding = rtdl.PiecewiseLinearEmbeddings(
            trajectory_bins, self.d, activation=False, version="B"
        )
        weight = torch.zeros(self.n_fields, 4 * self.d, self.d)
        weight[:, : self.d, :] = torch.eye(self.d)[None]
        self.temporal_projection = nn.Parameter(weight)
        chunks = [self.d] * (len(summary_bins) + self.n_fields)
        self.ensemble = tabm.EnsembleView(k=k)
        self.backbone = tabm.make_tabm_backbone(
            d_in=sum(chunks),
            start_scaling_init="normal",
            start_scaling_init_chunks=chunks,
            k=k,
            n_blocks=n_blocks,
            d_block=d_block,
            dropout=dropout,
            arch_type="tabm",
        )
        self.head = tabm.LinearEnsemble(d_block, 1, k=k)

    def forward(self, inputs: Mapping[str, Tensor]) -> Tensor:
        return self.forward_with_hidden(inputs)[0]

    def forward_with_hidden(self, inputs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Return per-member logits and the final hidden states before the head."""
        summary, clock, observed = (inputs[key] for key in ("summary", "clock", "observed"))
        if summary.ndim != 2 or clock.ndim != 3 or observed.shape != (clock.shape[0], self.n_fields):
            raise ValueError("expected summary [B,L], clock [B,Q,J], observed [B,J]")
        if summary.shape[0] != clock.shape[0] or clock.shape[2] != self.n_fields:
            raise ValueError("inconsistent batch or trajectory dimensions")

        embedded_summary = self.summary_embedding(summary).flatten(1)
        batch_size, points, fields = clock.shape
        embedded_clock = self.field_embedding(clock.reshape(batch_size * points, fields))
        embedded_clock = embedded_clock.reshape(batch_size, points, fields, self.d)
        # Preserve the exact clock-static reduction used during mixed-precision training.
        zero = torch.zeros_like(clock)
        basis = torch.stack((torch.ones_like(clock), zero, zero, zero), dim=-1)
        moments = torch.einsum("bqfd,bqfk->bfkd", embedded_clock, basis) / points
        field = torch.einsum("bfi,fij->bfj", moments.flatten(2), self.temporal_projection)
        field = (field * observed[:, :, None]).flatten(1)
        representation = torch.cat((embedded_summary, field), dim=1)
        hidden = self.backbone(self.ensemble(representation))
        return self.head(hidden), hidden


class PairedPredictor(COVAL):
    """Training backbone shared by Lite and Full. Export to COVAL for inference."""

    def __init__(self, summary_bins: Sequence[Tensor], trajectory_bins: Sequence[Tensor], **kwargs) -> None:
        super().__init__(summary_bins, trajectory_bins, **kwargs)
        self.recon_head = nn.Linear(self.hidden_dim, self.n_summary)

    def inference_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if not k.startswith("recon_head.")}
