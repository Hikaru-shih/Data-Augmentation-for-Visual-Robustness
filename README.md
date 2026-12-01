# Data Augmentation for Visual Robustness

A controlled empirical study of data augmentation on CIFAR-10 and CIFAR-100 using a CIFAR-adapted ResNet-18. The project contains **27 completed training runs**, with three seeds per experimental condition.

**[Read the full research report (PDF)](report/report.pdf)**

## Research questions

- Does higher clean accuracy imply greater robustness to image corruptions?
- How does CutMix application probability affect this trade-off?
- Does the direction of the effect persist on CIFAR-100?

## Main results

Mean ± sample standard deviation across seeds 42, 43, and 44:

| CIFAR-10 method | Clean accuracy (%) | Mean corruption accuracy (%) |
|---|---:|---:|
| Baseline | 94.42 ± 0.39 | 73.65 ± 0.26 |
| Mixup | 95.27 ± 0.15 | 78.54 ± 0.61 |
| CutMix, p=1 | 95.77 ± 0.05 | 71.14 ± 0.46 |
| RandAugment | 95.03 ± 0.09 | 81.33 ± 0.34 |
| AugMix Transform | 94.83 ± 0.27 | 85.45 ± 0.44 |
| CutMix, p=0.5 | 95.56 ± 0.30 | 73.56 ± 0.67 |

Reducing CutMix probability from 1.0 to 0.5 improved mean corruption accuracy by **2.41 percentage points on CIFAR-10** and **1.32 points on CIFAR-100**, while reducing mean clean accuracy. The combined Gaussian/shot noise endpoint improved by 13.21 and 5.14 points, respectively, but remained below the corresponding baseline.

![Within-dataset paired effects](results/analysis/cross_dataset/paired_effects.png)

Error bars show sample standard deviations of within-seed differences, not confidence intervals. Results are summarized separately for each dataset.

![Noise effects by severity](results/analysis/cross_dataset/noise_effects.png)

Effects vary across corruption types and severity levels. This is a controlled comparison and sensitivity analysis, not a new augmentation algorithm or a causal explanation of model behavior.

## Experimental design

- **27 runs:** 15 CIFAR-10 five-method runs, three additional CutMix p=0.5 runs, and nine CIFAR-100 runs.
- **Architecture:** ResNet-18 with a 3×3 stride-1 initial convolution and no initial max pooling.
- **Training:** 100 epochs, batch size 128, SGD, cosine learning-rate schedule.
- **Selection:** fixed 45,000/5,000 training/validation split (split seed 2026); checkpoint selected by validation accuracy, with earliest-epoch tie breaking.
- **Evaluation:** clean test accuracy and mean accuracy over 15 corruptions × five severities.
- **AugMix:** torchvision transform only, without JSD consistency loss.

The CIFAR-10 ablation was motivated by observed corruption results and is exploratory. Three seeds, one architecture, and two datasets from the CIFAR family limit generalization. Historical controls lack complete snapshots of uncommitted training source; later Git commits must not be treated as their exact training versions.

## Repository contents

| Path | Purpose |
|---|---|
| `src/` | Models, augmentation, training, evaluation, and reproducibility utilities |
| `configs/` | Experimental configurations |
| `scripts/` | Training, evaluation, plotting, and comparison entry points |
| `tests/` | Pipeline and analysis checks |
| `results/` | Curated summary tables, per-seed evidence, and two comparison figures |
| `report/report.pdf` | Final English report including the research workflow |

Dataset files, checkpoints, full run outputs, source archives, local notes, report drafts, and temporary files are intentionally excluded from the published tree. The curated tables can be inspected without training; strict analysis regeneration requires the full local run artifacts and checkpoints.

## Setup and reproduction

Use Python 3.10 or 3.11. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m scripts.check_environment
python3 -m unittest discover -s tests -v
```

The requirements pin PyTorch 2.6.0 and torchvision 0.21.0. GPU availability depends on the installed build and driver.

CIFAR-10 is downloaded by the data loader. Obtain CIFAR-10-C from the [benchmark repository](https://github.com/hendrycks/robustness) and place its `.npy` files in `data/CIFAR-10-C`. Prepare CIFAR-100 and CIFAR-100-C using `bash scripts/prepare_cifar100.sh` in WSL/Linux.

Example for one fresh run:

```bash
python3 -m scripts.train --config configs/cutmix_p05.yaml --seed 42 --run-id reproduction-v1
python3 -m scripts.evaluate_corruptions cutmix_p05_resnet18/seed_42/reproduction-v1
python3 -m scripts.plot_history cutmix_p05_resnet18/seed_42/reproduction-v1
python3 -m scripts.plot_robustness cutmix_p05_resnet18/seed_42/reproduction-v1
```

Repeat with the desired configurations and seeds. Use a new run ID for a new run; existing directories are rejected, and interrupted training is not resumable. Training records effective configuration, split indices, environment, and applicable source provenance.

With the complete original local artifacts available:

```bash
python3 -m scripts.summarize_multiseed --check-only
python3 -m scripts.compare_transfer
```

These aggregation commands expect the original run keys (`validation-v1`, except CIFAR-10 AugMix seed 42 uses `validation-v2`). They verify provenance and rebuild statistics; they do not train models. A fresh clone with only curated evidence cannot execute these checks until the required run artifacts are supplied.

## Result tables

- [Five-method means and standard deviations](results/comparisons/multiseed-42-43-44/mean_std.csv)
- [Five-method per-seed results](results/comparisons/multiseed-42-43-44/per_seed.csv)
- [CIFAR-10 probability ablation](results/analysis/cutmix-probability/mean_std.csv)
- [CIFAR-100 probability ablation](results/analysis/cifar100_cutmix-probability/mean_std.csv)
- [Within-dataset paired effects](results/analysis/cross_dataset/paired_effects.csv)

Method references and detailed results are included in the report.
