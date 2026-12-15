# From measurements to model inputs

[English overview](../README.md) · [中文说明](../README.zh-CN.md) · [Complete example](../examples/train_tiers.py)

## One mask, multiple columns

The example below keeps the first measurement and hides the second. Two summaries belong to each measurement. The last two summaries return to their fitted baseline values, which can be nonzero. The original record stays intact.

```python
import torch
from coval import ConceptMap, remove_concepts

mapping = ConceptMap(
    summary_to_concept=torch.tensor([0, 0, 1, 1]),
    trajectory_to_concept=torch.tensor([0, 1]),
    missing_summary=torch.tensor([0.0, 0.0, -0.2, 0.1]),
    num_concepts=2,
)
inputs = {
    "summary": torch.tensor([[0.3, 0.4, 0.8, 0.9]]),
    "clock": torch.tensor([[[0.2, 0.7], [0.4, 0.9]]]),
    "observed": torch.ones(1, 2),
}
drop = torch.tensor([[False, True]])
reduced = remove_concepts(inputs, drop, mapping)
torch.testing.assert_close(reduced["summary"], torch.tensor([[0.3, 0.4, -0.2, 0.1]]))
assert reduced["clock"][0, :, 1].tolist() == [0.0, 0.0]
assert reduced["observed"].tolist() == [[1.0, 0.0]]
assert inputs["observed"].tolist() == [[1.0, 1.0]]
```

## Tensor contract

Let `B` be the batch size, `C` the number of measurement types, `L` the number of summary columns, `J` the number of retained trajectory channels and `Q` the number of sampled points.

| Argument | Shape | Values |
| --- | --- | --- |
| `inputs["summary"]` | `[B, L]` | Finite, transformed summary statistics |
| `inputs["clock"]` | `[B, Q, J]` | Standardized measurements, with zeros for absent trajectories |
| `inputs["observed"]` | `[B, J]` | Binary gates for the retained trajectories |
| `available` | `[B, C]` | Boolean flags before synthetic removal, one per measurement type |
| `drop` | `[B, C]` | Boolean decisions, with `True` marking removal |
| `targets` | `[B]` | Binary outcomes for supervised updates |
| `valid_summary` | `[B, L]` | Optional Boolean mask for originally defined summary values |

Record availability before filling missing entries. Fit medians, transforms, retained columns and embedding bins on training data only. Fill absent summaries using the transformed training medians in `mapping.missing_summary`. Keep the same column order across splits. If a feature depends on multiple measurements, recompute it after removal.

Both index arrays use zero-based `torch.long` values. Several columns can share one concept ID. Keep all `C` flags even if a measurement has no retained trajectory. The trajectory branch averages value embeddings over sampled points, so permuting those points does not change its pooled representation.

## Training and export

1. For Full, call `imputation_step` on training summaries without outcomes. Select the imputer on validation data and call `freeze()`. Each new mask triggers a fresh completion from the remaining measurements. Only missing summaries are estimated.
2. During the first two predictor epochs, pass `warmup=True` to `train_step` or `paired_step`. Then enable paired training. Lite and Full sample a removal probability between 0 and 0.70 for each stay. For controlled comparisons, `paired_step` and `imputation_step` accept explicit `drop` masks.
3. Only newly hidden concepts contribute to reconstruction. To exclude individual undefined statistics, supply the same `valid_summary` convention to `imputation_step`, `imputation_loss` and `paired_step`.
4. Export Lite with `model.inference_state_dict()` or Full with `ema.model.inference_state_dict()`. Load the result into a `COVAL` instance with matching bins and dimensions. Retain the preprocessing and mapping. Full also needs the frozen imputer. See [the training and export loop](../examples/train_tiers.py).
5. Use `predict_proba` for Base and `paired_predict` for Lite and Full. Both return one probability per record by averaging ensemble probabilities.

The helpers update one minibatch at a time. Your training loop controls splits, learning rates and checkpoint selection. The CPU examples use deliberately small models and short schedules.

Tested locally with Python 3.12, PyTorch 2.12.0, TabM 0.0.3 and rtdl-num-embeddings 0.0.12.
