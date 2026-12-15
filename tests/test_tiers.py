import unittest

import torch
import torch.nn.functional as F

from coval import (
    COVAL, ConceptMap, HeteroscedasticConceptImputer, PairedPredictor, PredictorEMA,
    coval_loss, imputation_loss, imputation_step, paired_loss, paired_predict,
    paired_step, remove_concepts, sample_multiscale_mask,
)


class TierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.mapping = ConceptMap(torch.tensor([0, 1, 0]), torch.arange(2), torch.tensor([.4, -.3, .2]), 2)
        self.obs = torch.tensor([[True, False], [False, True], [True, True], [False, False]])
        self.drop = torch.tensor([[True, True], [False, False], [True, False], [False, True]])
        self.x = dict(summary=torch.randn(4, 3), clock=torch.randn(4, 3, 2), observed=self.obs.float())
        self.x = remove_concepts(self.x, ~self.obs, self.mapping)
        self.imp = HeteroscedasticConceptImputer(self.mapping, d_model=8, n_layers=1)
        self.y = torch.tensor([1., 0., 1., 0.])
        bins = [torch.linspace(-4., 4., 9) for _ in range(3)]
        self.bins = (bins, bins[:2])
        self.config = dict(embedding_dim=4, k=2, d_block=16)
        self.model = PairedPredictor(*self.bins, **self.config)

    def test_optional_finite_coordinate_supervision(self):
        x = self.x["summary"]
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[:, 2] = False
        changed = x.clone()
        changed[:, 2] = 50.
        self.imp.eval()
        # All available concept-0 tokens are dropped. Changing its excluded
        # slope must have no effect on either keys or reconstruction targets.
        drop = self.obs.clone()
        self.assertTrue(torch.equal(
            imputation_loss(self.imp, x, self.obs, drop, valid_summary=valid),
            imputation_loss(self.imp, changed, self.obs, drop, valid_summary=valid)))
        none = torch.zeros_like(valid)
        self.assertEqual(imputation_loss(self.imp, x, self.obs, self.drop, valid_summary=none).item(), 0.)
        with self.assertRaises(ValueError):
            imputation_loss(self.imp, x, self.obs, drop, valid_summary=self.obs)
        opt = torch.optim.SGD(self.model.parameters(), lr=.1)
        before = self.model.recon_head.weight.detach().clone()
        paired_step(self.model, self.x, self.y, opt, self.mapping, self.obs,
                    drop=drop, valid_summary=valid)
        after = self.model.recon_head.weight.detach()
        self.assertTrue(torch.equal(before[2], after[2]))
        self.assertFalse(torch.equal(before[0], after[0]))
        with self.assertRaises(ValueError):
            paired_step(self.model, self.x, self.y, opt, self.mapping, self.obs,
                        drop=drop, valid_summary=valid.float())

    def test_distribution_and_mask_limits(self):
        generator = torch.Generator().manual_seed(42)
        drop = sample_multiscale_mask(8000, 8, device=torch.device("cpu"), generator=generator)
        self.assertAlmostEqual(drop.float().mean().item(), .35, delta=.015)
        # E[rho^2] > E[rho]^2 when severity is shared within a stay.
        self.assertAlmostEqual((drop[:, 0] & drop[:, 1]).float().mean().item(), .7**2/3, delta=.015)
        with self.assertRaises(ValueError):
            sample_multiscale_mask(4, 2, low=.5, high=.2, device=torch.device("cpu"))

    def test_imputer_loss_and_no_hidden_value_leakage(self):
        self.imp.eval()
        s = self.x["summary"]
        kept = self.obs & ~self.drop
        mean, lv = self.imp(s, kept)
        sq = (s - mean).square().clamp_max(25.)
        masked = (self.obs & self.drop)[:, self.mapping.summary_to_concept]
        expected = (.5 * (sq * (-lv).exp() + lv))[masked].mean()
        expected += .05 * sq[kept[:, self.mapping.summary_to_concept]].mean()
        torch.testing.assert_close(imputation_loss(self.imp, s, self.obs, self.drop), expected)
        hidden = s.masked_fill(~kept[:, self.mapping.summary_to_concept], 42.)
        pred = self.imp.bayes_impute(s, kept)
        self.assertTrue(pred.isfinite().all())
        torch.testing.assert_close(pred, self.imp.bayes_impute(hidden, kept))
        gamma = 1 / (1 + lv.exp())
        fused = gamma * mean.clamp(-5, 5) + (1 - gamma) * self.mapping.missing_summary
        torch.testing.assert_close(pred, torch.where(kept[:, self.mapping.summary_to_concept], s, fused))

    def test_auxiliary_losses(self):
        z = torch.randn(8, 2, 1)
        h = torch.randn(8, 2, 16, requires_grad=True)
        mask = (self.obs & self.drop)[:, self.mapping.summary_to_concept]
        raw = self.x["summary"]
        orig, alt = h.mean(1).chunk(2)
        rec = F.smooth_l1_loss(self.model.recon_head(alt)[mask], raw[mask])
        align = (1 - F.cosine_similarity(alt, orig.detach())).mean()
        expected = coval_loss(z[:4], z[4:], self.y) + .25 * (rec + align)
        actual = paired_loss(self.model, z, h, self.y, raw, mask)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertEqual(h.grad[:4].abs().sum().item(), 0.)
        self.assertGreater(h.grad[4:].abs().sum().item(), 0.)
        empty = torch.zeros_like(mask)
        torch.testing.assert_close(paired_loss(self.model, z, h, self.y, raw, empty),
                                   coval_loss(z[:4], z[4:], self.y) + .25 * align)

    def test_frozen_imputer_ema_and_export(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=.002)
        with self.assertRaises(ValueError):
            paired_step(self.model, self.x, self.y, opt, self.mapping, self.obs, imputer=self.imp)
        imp_opt = torch.optim.AdamW(self.imp.parameters(), lr=.003)
        imputation_step(self.imp, self.x["summary"], self.obs, imp_opt, drop=self.drop)
        self.imp.freeze()
        before = {k: v.clone() for k, v in self.imp.state_dict().items()}
        ema = PredictorEMA(self.model)
        old = ema.model.head.weight.clone()
        seen = []
        hook = self.imp.register_forward_pre_hook(lambda m, args: seen.append(args[1]))
        paired_step(self.model, self.x, self.y, opt, self.mapping, self.obs,
                    imputer=self.imp, ema=ema, drop=self.drop)
        hook.remove()
        self.assertEqual(len(seen), 2)
        torch.testing.assert_close(seen[0], self.obs)
        torch.testing.assert_close(seen[1], self.obs & ~self.drop)
        torch.testing.assert_close(ema.model.head.weight, .995 * old + .005 * self.model.head.weight)
        for k, v in self.imp.state_dict().items():
            torch.testing.assert_close(v, before[k])
        export = COVAL(*self.bins, **self.config)
        export.load_state_dict(ema.model.inference_state_dict(), strict=True)
        p = paired_predict(export, self.x, self.obs, imputer=self.imp)
        torch.testing.assert_close(p, paired_predict(ema.model, self.x, self.obs, imputer=self.imp))
        self.assertTrue(p.isfinite().all())


if __name__ == "__main__":
    unittest.main()
