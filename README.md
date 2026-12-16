# Typed Signal Networks

Typed Signal Networks is a small research codebase built around a simple question: can a neural signal carry more than magnitude?

The idea behind the project was to ask whether a signal could also carry identity, phase, or type, so the next layer would treat the same value differently depending on what kind of signal it was. That line of thinking led to capsule networks, complex-valued activations, and routing mechanisms that preserve more structure than a standard scalar pipeline.

The repository tests that idea in a controlled way. The core experiments compare learned-phase complex capsules against real-valued capsule controls, parameter-matched CNN and ViT baselines, and a stronger residual CNN baseline on synthetic affine MNIST and AffNIST. The result is nuanced: learned phase helps within the capsule family, but stronger conventional models do better overall, and the broad robustness claim does not hold up. That makes the project a diagnostic study of what learned phase can and cannot do.

## Conference Paper

James Dawdy. *When Learned Phase Is Not Enough: A Diagnostic Evaluation of Typed Neural Signals for Affine Robustness*. Accepted for publication at the 7th International Conference on Image Processing and Capsule Networks (ICIPCN 2027), paper ICIPCN-135. [Conference website](https://icipcn.com/2027/) · [Conference program](https://icipcn.com/2027/program-schedule.html)

The manuscript has been removed from this repository pursuant to the IEEE copyright agreement. To request a copy of the paper, contact the author directly at [jim@freecase.ai](mailto:jim@freecase.ai).

- [Conference experiment outputs](results/icipcn_camera_ready_20261211/)

## What’s Here

- Capsule models with real and complex-valued routing
- A parameter-matched CNN baseline
- A parameter-matched Vision Transformer baseline
- A stronger residual CNN baseline
- Training and evaluation scripts for MNIST-derived affine experiments
- AffNIST evaluation support
- Probe scripts that ask whether learned phase actually stores pose-like information
- Experiment logs and summaries

## What The Experiments Say

At a high level:

1. `ComplexCapsuleB` is better than `RealCapsuleLarge` on synthetic affine data.
2. A normal CNN does better than `ComplexCapsuleB` on sampled synthetic affine tests.
3. A residual CNN does better than everything else on both synthetic affine tests and AffNIST.
4. AffNIST shows that the complex capsule is not the robust winner we hoped for.
5. Learned phase still seems to encode some affine information, but not enough to beat stronger models.

If you want the detailed numbers, start with [FINDINGS_SUMMARY.md](FINDINGS_SUMMARY.md) and then read the latest notebook section in [UNITY_NOTEBOOK.md](UNITY_NOTEBOOK.md).

## Foundations

This project is built on ideas that came from earlier work:

- Capsules and routing by agreement: Hinton et al. on transforming auto-encoders, then Sabour, Frosst, and Hinton on dynamic routing, and Hinton et al. on matrix capsules.
- Mixture of experts: Jacobs, Jordan, Nowlan, and Hinton on adaptive mixtures of local experts, then Shazeer et al. on sparsely-gated MoE.
- Ternary weights: Li et al. on ternary weight networks.
- Complex-valued networks: Trabelsi et al. on deep complex networks.
- Residual networks: He et al. on deep residual learning.
- Vision Transformers: Dosovitskiy et al. on ViT.

Those ideas inform the experiments here.

## Repo Layout

- `paper/icipcn2027/` - conference figure data, plots, and plotting script
- `ai_unity/` - shared training, evaluation, and model code
- `complex-capsules/` - the capsule experiment entry points
- `ternary-moe/` - the ternary/MoE experiment entry points
- `tests/` - smoke tests and parser coverage
- `results/` - saved logs, metrics, plots, and evaluation JSON/CSV outputs (including `results/icipcn_camera_ready_20261211/`)
- `UNITY_NOTEBOOK.md` - running experiment notes
- `FINDINGS_SUMMARY.md` - distilled conclusions and tables
- `CONTROL_RERUN_FINDINGS.md` - confound-fixed control rerun notes

## Data Policy

The repository does not include datasets or checkpoints.

- Datasets are expected to be downloaded locally when needed.
- If derived datasets need to be shared, a separate Hugging Face dataset or equivalent is a better place for them than this repo.
- Checkpoints are intentionally left out of the public repository.

## Environment

This codebase was developed with Python 3.12 and PyTorch on CUDA-enabled hardware.

Create a local environment and install dependencies:

```bash
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Smoke Tests

Run the test suite:

```bash
source .venv/bin/activate
pytest
```

The tests cover:

- model forward/backward smoke checks
- ternary weight constraints
- router and phase diagnostics
- training resume and logging
- AffNIST parser and dataset loading

## Training

The main training entry points are:

```bash
CUDA_VISIBLE_DEVICES=0 python complex-capsules/train.py --epochs 5 --device auto --output-dir results/complex
CUDA_VISIBLE_DEVICES=0 python ternary-moe/train.py --epochs 5 --device auto --output-dir results/ternary
```

Useful flags:

- `--device auto|cpu|cuda`
- `--gpu-index 0`
- `--seed 123`
- `--amp`
- `--compile`
- `--limit-train-batches`
- `--limit-test-batches`
- `--train-subset`
- `--test-subset`

The training harness writes history CSVs, confusion matrices, checkpoints, and accuracy plots when enabled.

## Evaluation

Relevant evaluators:

- `ai_unity.evaluate_complex_rotations`
- `ai_unity.evaluate_complex_affines`
- `ai_unity.evaluate_affine_probes`
- `ai_unity.evaluate_affnist`

The current paper draft argues for a cautious interpretation:

> Learned phase is a useful capsule-family mechanism, but it is not enough on its own to beat stronger conventional architectures on affine robustness.

## Research Findings

The strongest result is diagnostic:

- synthetic within-family affine gains exist (+2.22 to +2.56 pp over `RealCapsuleControlV2`, $p < 0.01$), halved after removing control confounds
- AffNIST reverses the capsule ranking (-10.86 pp resized, -17.06 pp native, $p \le 0.0013$) and stronger CNN/ResNet baselines dominate overall accuracy
- `ResidualCNNBaseline` achieves the highest accuracy across all regimes despite 31% fewer parameters, at 8.6× the MACs and 3.1× the batch CPU latency of `ComplexCapsuleB`
- `RidgeCV` linear probes show complex digit capsules retain more translation signal than real digit capsules ($R^2 = 0.221$ vs. $0.141$), while real primary capsules ($0.330$), ResNet ($0.404$), and ViT ($0.369$) encode affine factors more strongly
