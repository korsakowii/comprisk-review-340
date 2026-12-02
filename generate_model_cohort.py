"""Freeze a balanced synthetic cohort before running either model implementation."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(340)
x = np.repeat([0, 1], 200)
durations = np.column_stack([
    rng.exponential(1 / (0.12 * np.exp(0.5 * x))),
    rng.exponential(1 / (0.08 * np.exp(-0.4 * x))),
    rng.exponential(1 / 0.06, len(x)),
])
cohort = pd.DataFrame({
    "id": np.arange(1, len(x) + 1), "x": x, "time": durations.min(axis=1),
    "event": np.array([1, 2, 0])[durations.argmin(axis=1)],
})
inputs = Path(__file__).resolve().parent / "inputs"
for name, rows in (
    ("continuous", cohort), ("tied", cohort.assign(time=np.ceil(cohort.time * 4) / 4)),
):
    with (inputs / f"model_cohort_{name}_times.csv").open("x") as stream:
        rows.to_csv(stream, index=False, float_format="%.17g")
    print(name, "distinct times", rows.time.nunique())
    print(pd.crosstab(rows.x, rows.event))
