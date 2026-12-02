"""Emit machine-readable point estimates and solver diagnostics for the frozen cohorts."""
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from comprisk import CauseSpecificCox, FineGrayRegression, gray_test

inputs = Path(__file__).resolve().parent / "inputs"
strict = "--strict" in sys.argv
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["cohort", "cause", "model", "term", "value", "converged", "iterations"])
for cohort in ("continuous", "tied"):
    rows = pd.read_csv(inputs / f"model_cohort_{cohort}_times.csv", float_precision="round_trip")
    assert np.array_equal(rows.id, np.arange(1, 401))
    X = rows[["x"]].to_numpy()
    for cause in (1, 2):
        if cohort == "continuous":
            settings = {"gtol": 1e-12, "max_iter": 100} if strict else {}
            fit = FineGrayRegression(cause=cause, **settings).fit(X, time=rows.time, event=rows.event)
            prefix = [cohort, cause, "Fine-Gray"]
            results = {"beta": fit.coef_[0]}
            for x, curve in enumerate(fit.predict_cumulative_incidence([[0], [1]], times=[1, 3, 5])):
                results.update({f"x={x} t={t}": value for t, value in zip([1, 3, 5], curve)})
            for term, value in results.items():
                writer.writerow([*prefix, term, value, fit.converged_, fit.n_iter_])
        settings = {"gtol": 1e-12, "max_iter": 100} if strict else {}
        cox = CauseSpecificCox(cause=cause, **settings).fit(X, time=rows.time, event=rows.event)
        writer.writerow([cohort, cause, "Cox", "beta", cox.coef_[0], cox.converged_, cox.n_iter_])
        for name, group in (("Gray", rows.x), ("Gray swapped", 1 - rows.x)):
            gray = gray_test(rows.time, rows.event, group, cause=cause, rho=0)
            for term, value in (("stat", gray.stat), ("df", gray.df), ("p", gray.pvalue)):
                writer.writerow([cohort, cause, name, term, value, "", ""])
