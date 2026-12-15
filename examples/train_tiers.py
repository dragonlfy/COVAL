"""Train Lite and Full on the CPU with generated data and a held-out split."""
import torch

from coval import (
    COVAL, ConceptMap, HeteroscedasticConceptImputer, PairedPredictor, PredictorEMA,
    imputation_step, paired_predict, paired_step,
)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    n, c = 96, 4
    ids = torch.arange(c).repeat_interleave(2)
    mapping = ConceptMap(ids, torch.arange(c), torch.zeros(len(ids)), c)
    available = torch.rand(n, c) >= 0.20
    raw = torch.randn(n, len(ids))
    inputs = {
        "summary": torch.where(available[:, ids], raw, mapping.missing_summary),
        "clock": torch.randn(n, 6, c) * available[:, None, :],
        "observed": available.float(),
    }
    labels = torch.bernoulli((raw[:, 0] - 0.5 * raw[:, 3]).sigmoid())
    edges = torch.linspace(-4., 4., 9)
    bins = ([edges.clone() for _ in ids], [edges.clone() for _ in range(c)])
    config = dict(k=4, embedding_dim=4, d_block=32)

    # The final 16 generated rows are held out of every update.
    imp = HeteroscedasticConceptImputer(mapping, d_model=16, n_layers=1)
    optim = torch.optim.AdamW(imp.parameters(), lr=0.003, weight_decay=1e-4)
    for _ in range(3):
        for row in torch.randperm(80).split(16):
            imputation_step(imp, inputs["summary"][row], available[row], optim)
    imp.freeze()

    for tier, frozen in (("Lite", None), ("Full", imp)):
        model = PairedPredictor(*bins, **config)
        ema = PredictorEMA(model) if frozen is not None else None
        optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=3e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=4, eta_min=0.0001)
        for epoch in range(4):
            for row in torch.randperm(80).split(16):
                batch = {key: x[row] for key, x in inputs.items()}
                loss = paired_step(model, batch, labels[row], optim, mapping, available[row],
                                   warmup=epoch < 2, imputer=frozen, ema=ema)
            scheduler.step()
        # Drop the training-only reconstruction head when exporting.
        predictor = COVAL(*bins, **config)
        predictor.load_state_dict((ema.model if ema else model).inference_state_dict())
        test = {key: x[80:] for key, x in inputs.items()}
        probs = paired_predict(predictor, test, available[80:], imputer=frozen)
        print(f"{tier}  last loss={loss:.4f}  mean test probability={probs.mean().item():.4f}")


if __name__ == "__main__":
    main()
