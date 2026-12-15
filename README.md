# COVAL

**Paired-view learning for clinical prediction with missing measurements**

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Model variants](#model-variants) · [Experiments](#experiments) · [Input guide](docs/inputs.md)

A model can still read a creatinine trajectory after you hide its mean and maximum. COVAL uses one decision per measurement to mask its summaries, time series and availability flag together. A shared predictor learns from the recorded and reduced views of the same stay.

[![COVAL framework showing paired-view training, the optional frozen imputer and single-view inference](assets/coval-framework.png)](assets/coval-framework.png)

**Paired-view training.** The recorded view learns from the observed outcome. The reduced view uses a [mixed target](coval/training.py) that averages the outcome with the recorded view’s predicted probability. Gradients stop at that probability, and the two predictions can differ.

**Feature fusion.** The [encoder](coval/model.py) combines summary embeddings with pooled trajectory embeddings. Lite fills missing summaries with training medians. Full uses a [frozen imputer](coval/paired.py) to estimate them separately for each view. Missing trajectories stay gated off. At inference, the predictor processes just the available record.

## Quick start

Use an activated Python environment with Python 3.9 or newer. Run these commands from the directory containing `pyproject.toml`. The examples use generated data and run on CPU.

```bash
python -m pip install -e .
python examples/mask_concept.py
python examples/train_tiers.py
```

The [masking example](examples/mask_concept.py) prints the same synthetic record twice. Heart rate stays visible. Hiding creatinine resets its two summaries, its trajectory and its flag. Lactate was already absent, so only creatinine becomes a reconstruction target.

The [training example](examples/train_tiers.py) fits Lite and Full on 80 generated records, exports the predictors and scores 16 held-out records. Each variant prints its last loss and mean test probability.

```bash
python examples/train_synthetic.py
python -m unittest discover -s tests -v
```

These commands run the Base example and the test suite. The package installs PyTorch, TabM and rtdl-num-embeddings as dependencies.

## Model variants

| Variant | What changes during training | What to keep for inference |
| --- | --- | --- |
| [Base](coval/training.py) | Fixed removal probability and paired supervision | Predictor |
| [Lite](coval/paired.py) | Vary removal by stay, align representations and reconstruct hidden summaries | Predictor with the reconstruction head removed |
| [Full](coval/imputation.py) | Recompute missing summaries in each view using a frozen imputer and maintain an exponential moving average of predictor weights | Averaged predictor and frozen imputer |

See the [input guide](docs/inputs.md) for tensor shapes, concept mappings, a runnable masking example and checkpoint export.

## Experiments

The figures summarize evaluations on MIMIC-IV, eICU-CRD, NWICU and Zhejiang eICU, with each database held out in turn. **Clean** uses the recorded view alone. **Independent** masks the three representations separately. **Hard** uses the observed outcome alone for both views. AUROC measures ranking, AP denotes average precision and pp denotes percentage points.

### Robustness to missing measurements

![Mortality AUROC under random measurement removal in three intensive care databases, with gains over the unaugmented model under three removal schemes](assets/stress.png)

At 40% random removal, the mean drop in mortality AUROC was **5.19** percentage points for Clean, **3.79** for Lite and **3.78** for Full. The curves follow the same stays as measurements are hidden. Shading spans five mask draws per nonzero rate for one trained model per setting. Panel (d) compares scores *after* removal.

### Differences across hospitals

![Hospital-level differences in mortality AUROC and average precision for Full versus seven comparators](assets/hospitals.png)

Each dot represents one of 119 eICU hospitals with at least 200 stays and 15 deaths. Full exceeded Clean in mortality AUROC at **113** hospitals and in AP at **108**. Each difference averages paired runs within the same held-out database. Diamonds mark medians and bars span the middle 50% of hospitals.

### Risk calibration

![Observed versus predicted rates of in-hospital death and stays longer than 72 hours across four databases](assets/calibration.png)

Each point summarizes a tenth of the cohort ordered by predicted risk. Points below the diagonal indicate overprediction. In Zhejiang, the mean mortality probability from Full exceeded the observed rate by **14.32 pp**. Better ranking alone does not establish accurate absolute risk.

### Which measurements are missing

![Full minus Clean by observed measurement count and by laboratory panel removed in each US cohort](assets/availability.png)

The top row groups stays by the number of available measurements within each database. The bottom row hides one laboratory panel at a time. The effect of losing renal and electrolyte tests varies across the three cohorts. These comparisons use one training run.

### Masking, supervision and imputation

![Changes in mortality AUROC under different masking, supervision and imputation choices, with equal database weights and stay-count weights](assets/mechanisms.png)

Both panels use joint masking and soft supervision without learned imputation as the reference. Each bar changes one setting in a matched run. Giving each stay equal weight reduces the apparent gain from imputation compared with giving each database equal weight.

### Inference cost

![Lite to Full changes in mortality AUROC and forward latency for TabM, a multilayer perceptron and ResNet](assets/cost.png)

Arrows go from Lite to Full. AUROC averages five runs with equal weight per database. Latency is forward time per batch on an RTX 6000 Ada using eICU input dimensions. For TabM, the single-record time increases from 0.78 to 2.35 ms.

## Data and scope

The examples generate all inputs locally. The charts show aggregate results from separate experiments. Recreating them requires authorized data access, cohort preparation and evaluation pipelines. This repository contains no patient records, individual predictions or trained weights. It provides research code for evaluating models under missing measurements.
