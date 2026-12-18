# Numerical checks for comprisk

How much can two fits agree while their uncertainty estimates differ? In the [ten-person comparison](round-03-v0.11.0/fine-gray-robust-se.md), Python and R coefficients agreed within 6e-16. With three censored observations, the second robust standard error was 0.53936 in Python and 0.54609 in R.

This collection helps statistical software developers and researchers inspect competing-risk estimators using synthetic cohorts from [pyOpenSci review #340](https://github.com/pyOpenSci/software-submission/issues/340).

- [Statistical review guide](docs/statistical-review-guide.md) explains risk sets, censoring weights and penalized fits. The [coverage map](docs/statistical-review-guide.md#coverage-map) links each question to its inputs, comparison and evidence.
- [Review methodology and worksheet](docs/review-methodology.md) walks through an independent calculation and shows how to record a new comparison.

## Choose a version

| Round | Evidence and scope |
|---|---|
| [01 · 0.8.0](round-01-v0.8.0/README.md) | Hand calculations, Python and R scripts, frozen cohorts, selected logs and checksums. The [initial review](https://github.com/pyOpenSci/software-submission/issues/340#issuecomment-7342249166) also reports suite and CI observations. |
| [02 · 0.9.0 and 0.10.0](round-02-v0.9.0-v0.10.0/README.md) | Published follow-up with version-specific findings and source links. This round has no local runner. |
| [03 · 0.11.0](round-03-v0.11.0/README.md) | [Executed notebook](round-03-v0.11.0/review-checks.ipynb), [four published findings](https://github.com/pyOpenSci/software-submission/issues/340#issuecomment-7541293629) and an R comparison. |
| [04 · 0.12.0](round-04-v0.12.0/README.md) | [Worked examples](round-04-v0.12.0/follow-up-reproductions.md) and a [replay notebook](round-04-v0.12.0/review-checks.ipynb) for event encoding, forest splits, calibration and prediction boundaries. |

## Replay selected checks

Use separate environments for each release. For Round 01, put Python 3.11 with `comprisk==0.8.0`, NumPy and pandas on PATH as `python`. Install Rscript and the [recorded R packages](round-01-v0.8.0/README.md#run). From the repository root run

```sh
cd round-01-v0.8.0
shasum -a 256 -c SHA256SUMS
bash reproduce.sh
```

Compare the printed values with the [archived comparison table](round-01-v0.8.0/logs/model_outputs_python_vs_r.log). All 42 comparisons met their specified tolerances. The [version assertion failure](round-01-v0.8.0/logs/package_version_smoke_test.log) came from a separate development checkout. The manifest covers Round 01 only.

For Round 03, use Jupyter, pandas and `comprisk==0.11.0` with Rscript and cmprsk 2.2-12. Follow the [notebook instructions](round-03-v0.11.0/README.md#run-the-checks) in a disposable checkout to preserve the saved outputs. For just the R side, start at the repository root and run

```sh
cd round-03-v0.11.0
Rscript --vanilla compare_robust_se.R
```

For Round 04, see the [environment and replay instructions](round-04-v0.12.0/README.md#run-the-checks). Each example includes its own synthetic inputs.

Some checks deliberately reproduce adverse results. These examples cover the named inputs and releases. The [reviewer's disclosure](https://github.com/pyOpenSci/software-submission/issues/340#issuecomment-7342249166) describes AI assistance and human scientific judgment. AI also assisted with these guides.
