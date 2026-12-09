"""A: all six permutations of the three tied records, plus cause relabeling."""
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from comprisk import CompetingRiskForest, CumulativeIncidence

inputs = Path(__file__).resolve().parent / "inputs"
cohort = pd.read_csv(inputs / "cumulative_incidence_cohort.csv")
expected = pd.read_csv(inputs / "cumulative_incidence_expected.csv")
times = expected.time.to_numpy()
probabilities = np.array([
    [float(Fraction(value)) for value in expected[column]]
    for column in ("cause1", "cause2", "survival")
])
cif, survival = probabilities[:2], probabilities[2]
X = np.zeros((len(cohort), 1))
np.set_printoptions(precision=17)


def check(label, observed, target):
    error = np.max(np.abs(observed - target))
    print(label, "shape", observed.shape, "max abs error", error, "status", error <= 1e-12)
    print(observed)
    return error <= 1e-12


results = []
print("times", times, "expected", cif, "survival", survival, "1-KM control day 4", 3/5)
for tied in permutations([1, 2, 3]):
    rows = cohort.iloc[[0, *tied, 4, 5]]
    for swap in (False, True):
        event = rows.event.to_numpy()
        if swap:
            event = np.where(event > 0, 3 - event, 0)
        aj = CumulativeIncidence().fit(rows.time, event)
        estimates, _ = aj.timepoints(times)
        target = cif[::-1] if swap else cif
        print("order", rows.id.tolist(), "swap causes", swap)
        results.append(check("AJ", estimates, target))
        results.append(check("AJ mass", estimates.sum(axis=0) + survival, np.ones(len(times))))
        forest = CompetingRiskForest(
            n_estimators=1, samptype="swor", sampsize=1.0, min_samples_split=7,
            n_jobs=1, random_state=340,
        ).fit(X, rows.time, event)
        prediction = forest.predict_cif(X, times=times)
        print("forest grid", forest.unique_times_, "one tree root nodes", len(forest.trees_[0].left_children))
        assert prediction.shape == (6, 2, 6)
        results.append(check("forest (sample, cause, time)", prediction, target))
        for values in (estimates, prediction):
            assert np.all(np.diff(values, axis=-1) >= -1e-12)
            assert np.all((values >= -1e-12) & (values <= 1 + 1e-12))
assert all(results)
