#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python compute_exact_reference_values.py
python check_cumulative_incidence.py
Rscript --vanilla check_cumulative_incidence.R inputs
python check_ipcw_scores.py
Rscript --vanilla check_ipcw_scores.R inputs
python fit_competing_risk_models.py > "$tmp/python"
Rscript --vanilla fit_competing_risk_models.R inputs > "$tmp/r"
for log in "$tmp/python" "$tmp/r"; do printf '\nexit=0\n' >> "$log"; done
python compare_model_outputs.py "$tmp/python" "$tmp/r"
Rscript --vanilla check_cox_tie_methods.R inputs
for cohort in model_cohort_tied_times gray_test_reduced_cohort gray_test_control_cohort; do python check_gray_test_precision.py "inputs/$cohort.csv"; done
python check_calibration_intervals.py
