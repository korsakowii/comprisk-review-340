# Round 04 · comprisk 0.12.0

[PyPI release](https://pypi.org/project/comprisk/0.12.0/) · [Source at 56dcdf0](https://github.com/sunnyadn/comprisk/tree/56dcdf01c9852b3d1f368929fae8df3bb1fc831d) · [Worked examples](follow-up-reproductions.md) · [Replay notebook](review-checks.ipynb)

| Finding | Observed in the fixture | Reproduction |
|---|---|---|
| Event encoding | Two large integer labels merge under certain scalar conversions. The four-person Cox hazard ratio changes from 1.414 to 0.618. | [Analytical scores](follow-up-reproductions.md#event-recoding) · [Invalid censoring codes](follow-up-reproductions.md#censoring-codes) |
| Weighted log-rank splitting | A common positive rescaling suppresses splits in reference mode. | [Six people](follow-up-reproductions.md#weighted-log-rank-splitting) · [31 trees](follow-up-reproductions.md#multitree-comparison) |
| Calibration | An off-grid time can pair a later prediction with an earlier observed proportion. | [Time matching](follow-up-reproductions.md#calibration-time-matching) |
| Input handling | A missing feature changes leaves under sign reversal. Risk scores can pass as probabilities. | [Prediction and scoring](follow-up-reproductions.md#prediction-and-evaluation-inputs) · [Missing times](follow-up-reproductions.md#missing-prediction-times) |
| Integration endpoint | Risk order depends on the horizon. Two feature ranks switch under a manual extension of the same curves. | [Two groups](follow-up-reproductions.md#integration-horizon) · [Fixed trees](follow-up-reproductions.md#permutation-importance) |
| Boundary cases | Adjacent floats, custom field names and incomplete archives have distinct failure modes. | [Midpoints](follow-up-reproductions.md#floating-point-split-boundaries) · [Surv](follow-up-reproductions.md#structured-outcomes) · [Persistence](follow-up-reproductions.md#model-archive-completeness) |

## Run the checks

Use Python 3.11 in an isolated environment. The original CPU checks used CPython 3.11.13 on macOS arm64, with the following package versions.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install comprisk==0.12.0 numpy==2.4.6 pandas==3.0.5 scipy==1.17.1 scikit-learn==1.9.0 numba==0.65.1
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
```

Run any Python block in [the examples](follow-up-reproductions.md) or use the environment as a Jupyter kernel and choose **Restart Kernel and Run All Cells** in [review-checks.ipynb](review-checks.ipynb). The notebook contains the same examples and starts with a version check. Its code cells are unexecuted. The observations in the text come from the original checks. The examples have been edited for standalone use.

All inputs are synthetic. These checks establish behavior for specific inputs. They do not estimate prevalence or establish when a behavior first appeared. The permutation example reads version-specific tree arrays. The archive example only alters an in-memory copy of a model it generates. AI tools assisted with test development, numerical checks, evidence review and writing.
