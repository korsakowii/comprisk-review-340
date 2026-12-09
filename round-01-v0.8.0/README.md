# Numerical checks for the comprisk v0.8.0 peer review

These checks compare comprisk outputs with hand-calculated values and R reference implementations using synthetic data.

Review materials for [pyOpenSci submission 340](https://github.com/pyOpenSci/software-submission/issues/340), tested against [b6bf610](https://github.com/sunnyadn/comprisk/tree/b6bf61040c3083babcb7d52ce6d673e5662dcbe2).

## Run

Use Python 3.11 with comprisk==0.8.0, NumPy and pandas, and make Rscript available on PATH. The reference run used arm64 Python 3.11.13 and x86_64 R 4.3.3 on macOS with cmprsk 2.2-12, riskRegression 2025.5.20, survival 3.5-8 and prodlim 2025.4.28. From this directory run:

```sh
shasum -a 256 -c SHA256SUMS
bash reproduce.sh
```

| Review evidence | Scripts and inputs |
|---|---|
| Hand-calculated six-person cumulative incidences and single-leaf forest | compute_exact_reference_values.py, check_cumulative_incidence.py and check_cumulative_incidence.R use the AJ example. check_cumulative_incidence.py tests permutations and cause relabeling. |
| Censoring-weighted AUC and Brier scores | check_ipcw_scores.py and check_ipcw_scores.R use fixed predictions and hand-calculated values. |
| 42 Python–R comparisons | fit_competing_risk_models.py, fit_competing_risk_models.R and compare_model_outputs.py use the frozen continuous and tied cohorts. Absolute tolerances are 1e-6 for regression outputs, 1e-7 for Gray outputs and zero for degrees of freedom. generate_model_cohort.py records the generator. |
| Calibration intervals | check_calibration_intervals.py reconstructs both 100-person bins of interest and prints the intervals. |
| Gray precision | check_gray_test_precision.py calls compute_gray_test_subsets.R. Use model_cohort_tied_times.csv for the 400-person finding, gray_test_reduced_cohort.csv for a reduced example and gray_test_control_cohort.csv for its control. |
| Version assertion | In a development checkout at the reviewed commit run python -m pytest -vv tests/test_smoke.py. The expected outcome is one pass and one failure (0.8.0 versus 0.7.0). |

The logs directory contains selected results from the original runs with local directory prefixes replaced. Command headers in archived logs retain the original script and input filenames. The manifest covers the distributed files. The forest CI observation comes from reading the upstream workflow and tests.
