"""B: exercise the published Score API with fixed per-subject risk."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from comprisk import score_cr

inputs = Path(__file__).resolve().parent / "inputs"
five = pd.read_csv(inputs / "ipcw_scores_cohort.csv")
four = five.iloc[:4]
expected = pd.read_csv(inputs / "ipcw_scores_expected.csv").set_index("case")
cases = {
    "four": four,
    "five": five,
    "five-change-E": five.assign(risk=five.risk.mask(five.id == "E", 1.0)),
    "constant": four.assign(risk=0.5),
    "no-cases": four.assign(event=four.event.mask(four.id == "A", 2)),
    "no-controls": four.assign(time=1.0, event=1),
}
results = []
for name, rows in cases.items():
    result = score_cr({"fixed": rows[["risk"]].to_numpy()}, rows.time, rows.event,
                      [2], cause=1, n_bootstrap=0, n_jobs=1)
    actual = np.array([result.auc.AUC.iloc[0], result.brier.Brier.iloc[0]])
    print(name, "AUC/Brier actual", actual.tolist())
    if name in expected.index:
        target = np.array([float(Fraction(str(value))) for value in expected.loc[name]])
        error = actual - target
        print("expected", target.tolist(), "signed error", error.tolist())
        results.append(np.all(np.abs(error) <= 1e-12))
assert all(results)
