# Follow-up review reproductions for comprisk 0.11.0

Run each Python block independently in an environment with `pip install comprisk==0.11.0`. All observations are synthetic, and each block includes its inputs. The links below cover the four findings in the follow-up review.

## Cross-validation criterion

The public estimator selects λ from three candidates on three folds (seed 11). The fold IDs in row order are 2, 2, 0, 1, 0, 0, 1, 2, 1, 0. Both comparisons use the same training estimates, obtained with the public elastic-net fitter, no standardization, and mixing parameter 0.4. The scoring function below computes the risk-set sums independently of comprisk. It is specific to this single-stratum fixture with distinct times.

| λ | Package CV deviance | Held-out events, full risk sets | Full minus training |
|---:|---:|---:|---:|
| 0.30 | 16.259529 | 16.259529 | 24.434000 |
| 0.10 | 16.220948 | 16.220948 | 25.214200 |
| 0.02 | 16.774470 | 16.774470 | 25.478588 |

The minimum switches from 0.10 to 0.30. The difference merits clarification of the intended Fine–Gray scoring criterion and its attribution to [Verweij and van Houwelingen](https://doi.org/10.1002/sim.4780122407). It does not determine which criterion predicts better.

```python
import numpy as np
from comprisk import PenalizedFineGrayRegression

time = np.arange(1, 11)
event = np.array([1, 2, 0, 1, 0, 1, 2, 1, 0, 1])
x = np.array([[2, 0], [-1, 2], [0, -1], [1, -1], [-2, 0],
              [0, 1], [2, -2], [-1, 1], [0, 2], [1, 0]])
grid = np.array([0.3, 0.1, 0.02])
settings = dict(penalty="elasticnet", l1_ratio=0.4, standardize=False,
                lambdas=grid, max_iter=5000, tol=1e-9)
public = PenalizedFineGrayRegression(**settings, cv=3, cv_random_state=11)
public.fit(x, time=time, event=event)
fold = np.resize(np.arange(3), len(time))
np.random.default_rng(11).shuffle(fold)

def loss(t, e, design, beta, include):
    # Single censoring stratum and distinct observation times in this fixture.
    def censor_survival_before(at):
        censor_times = t[(e == 0) & (t < at)]
        return np.prod([1 - 1 / np.sum(t >= c) for c in censor_times])

    eta = design @ beta
    total = 0.0
    for i in np.flatnonzero((e == 1) & include):
        weights = (t >= t[i]).astype(float)
        for j in np.flatnonzero((t < t[i]) & (e == 2)):
            weights[j] = censor_survival_before(t[i]) / censor_survival_before(t[j])
        total += np.log(weights @ np.exp(eta)) - eta[i]
    return total

held = np.zeros(len(grid))
difference = np.zeros(len(grid))
all_rows = np.ones(len(time), dtype=bool)
for k in range(3):
    train = fold != k
    model = PenalizedFineGrayRegression(**settings)
    model.fit(x[train], time=time[train], event=event[train])
    assert model.converged_path_.all()
    for j, beta in enumerate(model.coef_path_.T):
        held[j] += 2 * loss(time, event, x, beta, ~train)
        full = loss(time, event, x, beta, all_rows)
        training = loss(time[train], event[train], x[train], beta, all_rows[train])
        difference[j] += 2 * (full - training)

print("folds", fold)
print("lambda, package, held-out, full-minus-training")
print(np.column_stack((grid, public.cv_deviance_, held, difference)))
np.testing.assert_allclose(public.cv_deviance_, held, rtol=0, atol=1e-7)
assert public.lambda_min_ == grid[held.argmin()] == 0.1
assert grid[difference.argmin()] == 0.3
```

## Input validation

The first cause-1 event encoded as 1, 1.0 or 1.5 gives identical cumulative incidence at times 0 and 2: [0, 0.5]. A negative event code is also accepted. Moving the first event from time 1 to time −1 produces cumulative incidence 0.25 at time zero. Time zero itself and whole-number floats are valid controls. Assertions below document the observed **0.11.0** behavior, including the unintended acceptance.

```python
import numpy as np
from comprisk import CumulativeIncidence

def cif(times, codes):
    fit = CumulativeIncidence().fit(times, codes)
    return fit.timepoints([0, 2])[0][0]  # first cause (code 1)

times = [1, 2, 3, 4]
for code in [1, 1.0, 1.5, -1]:
    print(code, cif(times, [code, 1, 2, 0]))
np.testing.assert_allclose(cif(times, [1.5, 1, 2, 0]), [0, 0.5])
np.testing.assert_allclose(cif(times, [-1, 1, 2, 0]), [0, 1/3])
for first in [-1, 0, 1]:
    print("first time", first, cif([first, 2, 3, 4], [1, 1, 2, 0]))
np.testing.assert_allclose(cif([-1, 2, 3, 4], [1, 1, 2, 0]), [0.25, 0.5])
```

## MCP and SCAD coordinate update

The [40-subject cohort and independent full-objective check](low-curvature-mcp-scad.md) compare the returned coefficient with a feasible alternative. The following additional run generates the alternative coefficient by changing only the scalar update in memory. It considers the finite endpoints and feasible stationary points of each penalty segment. Both methods converge. At λ = 0.03 the released fit gives zero and the alternative gives 0.3728366973 for MCP and SCAD. At λ = 0.30 all four fits give zero. This diagnostic uses the internal function names in version 0.11.0.

```python
from unittest.mock import patch
import numpy as np
import comprisk.penalized_fine_gray as fg

x = np.tile([1., 1., -1., -1.], 10)[:, None]
time = np.arange(1., 41.)
event = np.repeat([1, 2, 0], [3, 18, 19])

def scalar_update(family, z, lam, ridge, gamma, curvature):
    # Quadratic derivative of the scalar loss plus each penalty segment's derivative.
    if family == "mcp":
        segments = [(0, gamma*lam, lam, -1/gamma),
                    (gamma*lam, np.inf, 0, 0)]
    else:
        segments = [(0, lam, lam, 0),
                    (lam, gamma*lam, gamma*lam/(gamma-1), -1/(gamma-1)),
                    (gamma*lam, np.inf, 0, 0)]
    candidates = []
    penalty_at_left = 0.
    for left, right, intercept, slope in segments:
        points = [left]
        if np.isfinite(right):
            points.append(right)
        denom = curvature + ridge + slope
        if denom != 0:
            stationary = (abs(z) - intercept) / denom
            if left <= stationary <= right:
                points.append(stationary)
        def penalty_at(value):
            return penalty_at_left + intercept*(value-left) + slope*(value**2-left**2)/2
        for value in points:
            objective = (curvature+ridge)*value**2/2 - abs(z)*value + penalty_at(value)
            candidates.append((objective, value))
        if np.isfinite(right):
            penalty_at_left = penalty_at(right)
    return np.sign(z) * min(candidates)[1]

for family in ["mcp", "scad"]:
    for lam in [0.03, 0.30]:
        def fit():
            return fg.PenalizedFineGrayRegression(
                penalty=family, lambdas=[lam], tol=1e-9
            ).fit(x, time=time, event=event)
        original = fit()
        def update(z, l1, l2, gamma, v):
            return scalar_update(family, z, l1, l2, gamma, v)
        with patch.object(fg, "_prox_" + family, update):
            alternative = fit()
        assert original.converged_ and alternative.converged_
        expected = 0.3728367 if lam == 0.03 else 0.
        np.testing.assert_allclose(original.coef_[0], 0., atol=1e-9)
        np.testing.assert_allclose(alternative.coef_[0], expected, atol=1e-7)
        print(family, lam, original.coef_[0], alternative.coef_[0])
```

## Fine-Gray robust standard errors

The [Python/R comparison](fine-gray-robust-se.md) includes the ten observations, code for both packages and the no-censoring control.
