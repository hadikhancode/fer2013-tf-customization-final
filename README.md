# FER-2013 Facial Expression Recognition — Practical Customization in TensorFlow/Keras

DSCI 419 Deep Learning, Final Project — Hadi Khan

An on-device facial expression recognizer for the 7 FER-2013 emotions (angry, disgust, fear, happy, neutral, sad, surprise), built from custom Keras components (Swish/HardSwish activations, ResidualConv and Squeeze-Excite layers, label-smoothing and focal losses, streaming macro-F1 and top-k metrics) and benchmarked against baseline, augmented and MobileNetV2 transfer-learning models.

**Submission commit:** `489a9a0121fac88f8b503ab11e5fa310fe147d8f` (tag `v1.0-submission`)
**Report:** [report.md](report.md)

## Repository layout

```
src/data.py          data loading, stratified val split, standardization, augmentation, tf.data pipelines, set_seed
src/components.py    Swish, HardSwish (custom gradient), ResidualConv, SqueezeExcite2D,
                     LabelSmoothingCrossEntropy, FocalLossMulticlass, MacroF1, TopKAccuracy
src/models.py        baseline / augmented / custom CNNs (48x48x1), MobileNetV2 transfer model (224x224x3)
src/train.py         trains any model or the full ablation suite; appends every run to results/results.csv
src/evaluate.py      ablation tables, plots, error analysis, best-model recommendation
tests/               unit tests (components) and smoke tests (models train one step)
notebooks/           Colab notebook used for GPU training
results/             plots, tables and results.csv (committed)
.vscode/launch.json  VS Code run targets: train baseline/augmented/transfer/custom, evaluate
.github/workflows/   CI: runs the test suite on every push and pull request
```

## Environment setup

```bash
conda create -n fer python=3.11 -y
conda activate fer
pip install -r requirements.txt
```

`tensorflow-addons` from the assignment's package list is intentionally omitted: it reached end-of-life in 2024 and does not install on current TensorFlow/Python versions. Nothing in the project depends on it; all augmentations use built-in Keras preprocessing layers.

**Data:** download FER-2013 from Kaggle (https://www.kaggle.com/datasets/msambare/fer2013) and unzip it so that `data/fer2013/train/<class>/` and `data/fer2013/test/<class>/` exist. The `data/` folder is gitignored.

## Run commands

```bash
python -m src.train --model baseline      # Baseline CNN, no augmentation
python -m src.train --model augmented     # same backbone + augmentation
python -m src.train --model transfer      # MobileNetV2: frozen, then fine-tuned
python -m src.train --model custom        # CustomNet: Swish + ResidualConv + SE
python -m src.train --model ablations     # activation, loss and layer ablations
python -m src.train --model all           # everything above
python -m src.evaluate                    # tables, plots, recommendation -> results/
pytest -q                                 # unit + smoke tests
```

Training was run on a Colab T4 GPU with mixed precision (`notebooks/colab_train.ipynb`). Runs already in `results/results.csv` are skipped, so an interrupted job can be resumed.

## Results

### Main models

Selected by validation macro-F1; test reported for reference.

| Model | Params | Val macro-F1 | Test macro-F1 | Test acc | Test top-5 | Latency |
|---|---|---|---|---|---|---|
| Baseline CNN (no aug) | 1.18M | 0.6263 | 0.6214 | 0.6358 | 0.9804 | 2.23 ms |
| Augmented CNN | 1.18M | 0.6017 | 0.6121 | 0.6509 | 0.9889 | 2.30 ms |
| CustomNet (Swish + ResConv/SE) | 1.19M | 0.6154 | 0.6172 | 0.6521 | 0.9894 | 3.99 ms |
| MobileNetV2, frozen | 2.27M | 0.3717 | 0.3737 | 0.4603 | 0.9583 | 7.24 ms |
| MobileNetV2, fine-tuned | 2.27M | 0.5096 | 0.5093 | 0.5861 | 0.9827 | 7.94 ms |

### Ablations

All with augmentation, same seed, data and optimizer.

| Ablation | Variant | Val macro-F1 | Test macro-F1 | Test acc | Latency |
|---|---|---|---|---|---|
| Activation | ReLU | 0.6148 | 0.6272 | 0.6573 | 3.21 ms |
| | Swish | 0.6154 | 0.6172 | 0.6521 | 3.99 ms |
| | HardSwish | 0.6048 | 0.6224 | 0.6571 | 3.59 ms |
| Loss | Cross-entropy | 0.6154 | 0.6172 | 0.6521 | 3.99 ms |
| | Label smoothing (ε=0.1) | 0.6076 | 0.6220 | 0.6609 | 2.95 ms |
| | Focal (γ=2) | 0.6041 | 0.5998 | 0.6395 | 3.23 ms |
| Layer | Without ResConv + SE | 0.6223 | 0.6001 | 0.6438 | 2.17 ms |
| | With ResConv + SE | 0.6154 | 0.6172 | 0.6521 | 3.99 ms |

Latency: single image on a Colab T4 GPU. Full per-run metrics are in `results/results.csv`; per-class F1 and the recommendation are in `results/summary.md` and `report.md`.

## Artifacts

| What | Where |
|---|---|
| All run metrics (val/test macro-F1, accuracy, top-5, latency, size) | `results/results.csv` |
| Ablation, trade-off and training-curve plots | `results/ablations.png`, `results/tradeoff.png`, `results/curves.png` |
| Confusion matrix, per-class F1, misclassified faces | `results/confusion_matrix.png`, `results/per_class_f1.csv`, `results/misclassified.png` |
| Summary tables and recommendation | `results/summary.md` |
| Per-epoch training logs | `logs/` (CSV and TensorBoard; included in the release zip) |
| Best model checkpoint (`.keras`) and all run checkpoints/logs (`outputs.zip`) | attached to the [`v1.0-submission` release](../../releases/tag/v1.0-submission) |

## Reproducibility

All runs use seed 42 (`set_seed` seeds Python, NumPy and TensorFlow), the same stratified train/validation split, and the same optimizer (AdamW, cosine decay, clipnorm 1.0). `set_seed(seed, deterministic=True)` additionally enables deterministic TensorFlow ops; it is off by default because some GPU kernels do not support determinism and it slows training.

## AI assistance

Clause was used to modify code and aid in Repo setup; any and all generated code was reviewed, adapted and run by me.
