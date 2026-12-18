# Follow-up reproductions · comprisk 0.12.0

[Environment and version](README.md#run-the-checks) · [Notebook](review-checks.ipynb)

Each block is self-contained. The tables report the observed 0.12.0 results on synthetic inputs. The code includes adverse cases to help distinguish a change in the calculation from a change in the input contract.

## Event recoding

**Four-person Cox calculation.** Only the first two people have the target event. The third has a competing event and the fourth is censored. Write r = exp(β). At times 1 and 2 the risk sets have covariates [1, 0, 0, 1] and [0, 0, 1]. The score 1/(1+r) − r/(2+r) vanishes at r = √2. Counting the third event as a target adds −r/(1+r), giving r = (√5−1)/2.

| Type of censoring code 7 | HR at k = 2⁵³ | Converged |
|---|---:|---|
| Python int or NumPy int64 | 1.414214 | Yes |
| NumPy uint64 or Python float | 0.618034 | Yes |

The [nested selection](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_validation.py#L205-L231) can promote the entire array to float64, even when no original code is zero. This merges k and k+1 in the middle example. The other starting labels below retain two distinct causes. The reversal concerns a fitted point estimate in an unusual encoding. It says nothing about statistical significance.

```python
from comprisk import CauseSpecificCox
import numpy as np

X = np.array([[1.], [0.], [0.], [1.]])
k = 2**53
for j in [1, k - 1, k, k + 2]:
    y = np.array([j, j, j + 1, 7], dtype=np.int64)
    for code in [7, np.int64(7), np.uint64(7), 7.0]:
        fit = CauseSpecificCox(cause=j, cencode=code, max_iter=80, gtol=1e-10)
        fit.fit(X, np.arange(1, 5), y)
        r = np.exp(fit.coef_[0])
        target = 1 / (1 + r) - r / (2 + r)
        pooled = target - r / (1 + r)
        print(j, repr(code), fit.converged_, r, "scores", target, pooled)
```

## Censoring codes

**Separate fitting from scoring.** In the first three runs the data and censoring code change together. The other runs leave the original zeros in place and intentionally supply invalid parameters. All five invalid settings returned a converged fit. With NaN the three censored rows become competing events, reproducing the coefficients obtained by explicitly coding them as a third cause.

| Model | CIF at t = 10, code 0 | CIF with NaN | Other change |
|---|---:|---:|---|
| Fine–Gray | 0.737928 | 0.641554 | First coefficient 0.476 → 0.815 |
| Penalized Fine–Gray, λ = 0.04 | 0.704124 | 0.603374 | Second coefficient 0 → 0.204 |
| Cause-specific Cox | — | — | Same coefficients, C 0.62963 → 0.68571 |

[Scoring](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_sklearn_compat.py#L154-L163) calls a [second event check](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/metrics.py#L380-L388) after recoding. In 0.12.0 only 0.2 and positive infinity raised here. Both had already passed fitting. A valid negative integer used consistently for censoring is a positive control.

```python
import numpy as np
import comprisk as cr

X = np.array([[2, 0], [-1, 2], [0, -1], [1, -1], [-2, 0],
              [0, 1], [2, -2], [-1, 1], [0, 2], [1, 0]], dtype=float)
t = np.arange(1, 11)
y = np.array([1, 2, 0, 1, 0, 1, 2, 1, 0, 1])
for cls in (cr.FineGrayRegression, cr.PenalizedFineGrayRegression, cr.CauseSpecificCox):
    kw = dict(lambdas=[0.04], n_jobs=1) if cls is cr.PenalizedFineGrayRegression else {}
    for code in [0, -1, 3, 0.2, -0.2, np.nan, np.inf, -np.inf]:
        labels = np.where(y == 0, code, y) if code in (-1, 3) else y
        model = cls(cencode=code, **kw)
        try:
            model.fit(X, t, labels)
        except ValueError as err:
            print(cls.__name__, code, "fit rejected", err)
            continue
        print(cls.__name__, code, "fit", model.converged_, model.coef_)
        if cls is not cr.CauseSpecificCox:
            print("CIF", model.predict_cumulative_incidence([[1., 0.]], [10]))
        try:
            print("score", model.score(X, t, labels))
        except ValueError as err:
            print("score rejected", err)
    control = cls(cencode=0, **kw).fit(X, t, np.where(y == 0, 3, y))
    print("Explicit third cause", control.coef_)
```

## Weighted log-rank splitting

**Six-person calculation.** The only split separates the first three rows from the last three. For cause 1 the observed minus expected counts sum to 0.5 + 0.6 + 0.75 = 1.85 and the variances sum to 0.25 + 0.24 + 0.1875 = 0.6775. Cause 2 contributes zero to both. For any positive common weight w, the statistic (1.85w)²/(0.6775w²) is 5.05166.

The [absolute cutoff](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_splits.py#L194-L210) discards the split when 0.6775w² < 10⁻¹², or w below about 1.215 × 10⁻⁶. At w = 1 the cause-1 CIFs at time 3 are [1, 0]. At w = 10⁻⁷ the root stays a leaf and both predictions are 0.5. This check concerns reference mode with weighted log-rank splitting.

```python
import numpy as np
from comprisk import CompetingRiskForest

X = np.repeat([0., 10.], 3)[:, None]
for w in [1., 0.1, 1e-5, 1e-7, 1e-8]:
    forest = CompetingRiskForest(
        mode="reference", splitrule="logrank", cause_weights=[w, w],
        n_estimators=1, sampsize=1., nsplit=0, n_jobs=1, random_state=2,
    ).fit(X, np.arange(1, 7), [1, 1, 1, 2, 2, 2])
    print(w, forest.trees_[0].is_leaf, forest.predict_cif([[0.], [10.]], [3])[:, 0, 0])
```

## Multitree comparison

Use the first 240 synthetic subjects for training and the remaining 160 for evaluation. Only the multiplier on [2, 1] changes. The code checks the out-of-bag indices tree by tree. The absolute differences compare cause-1 CIFs at 0.5 and 1 against the unscaled model. The C-index uses the forest's integrated risk score.

| Multiplier | Trees with a split | Max absolute difference | Mean absolute difference | Held-out C |
|---|---:|---:|---:|---:|
| 1, 0.001 or 10⁻⁵ | 31 | 0 | 0 | 0.722105 |
| 10⁻⁶ | 31 | 0.009677 | 0.000681 | 0.722851 |
| 3 × 10⁻⁷ | 31 | 0.176069 | 0.040458 | 0.721980 |
| 10⁻⁷ or 10⁻⁸ | 0 | 0.583121 | 0.170903 | 0.500000 |

Nearly identical discrimination can coexist with an individual absolute risk difference of 17.6 percentage points.

```python
import numpy as np
from comprisk import CompetingRiskForest

rng = np.random.default_rng(242012)
X = rng.normal(size=(400, 4))
t1 = rng.exponential(np.exp(-1.1 * X[:, 0] - 0.4 * X[:, 2]))
t2 = rng.exponential(2 * np.exp(0.2 * X[:, 1]))
censor = rng.exponential(2., size=400)
t = np.minimum(np.minimum(t1, t2), censor)
y = np.where(t == censor, 0, np.where(t == t1, 1, 2))
n = 240
for f in [1., 0.001, 1e-5, 1e-6, 3e-7, 1e-7, 1e-8]:
    forest = CompetingRiskForest(
        mode="reference", splitrule="logrank", cause_weights=[2*f, f],
        random_state=242012, n_jobs=1, nsplit=0, n_estimators=31,
        max_depth=5, min_samples_leaf=5, max_features=2,
    ).fit(X[:n], t[:n], y[:n])
    cif = forest.predict_cif(X[n:], times=[0.5, 1.])[:, 0, :]
    if f == 1:
        original, oob = cif.copy(), forest.oob_indices_
    assert all(np.array_equal(a, b) for a, b in zip(oob, forest.oob_indices_, strict=True))
    delta = np.abs(cif - original)
    trees = sum(not tree.is_leaf for tree in forest.trees_)
    print(f, trees, delta.max(), delta.mean(), forest.score(X[n:], t[n:], y[n:], cause=1))
```

## Calibration time matching

Three of six subjects have the target event at the second grid point. The remaining three have a competing event later. There is no censoring. The two prediction columns match the observed proportions exactly at the two grid points.

| Requested time | Predicted | Observed |
|---|---:|---:|
| 0.3 | 0 | 0 |
| 0.1 + 0.2 | 0.5 | 0 |
| 0.300001 | 0.5 | 0.5 |

The API requires the requested time to be on the grid. The sum is one representable step above 0.3. [The lookup](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/evaluation.py#L759-L778) checks only the insertion point to the right. The later column passes the closeness test while the original request determines the observed proportion. The last two calls also show how the absolute tolerance changes acceptance when time units change.

```python
import numpy as np
from comprisk import score_cr

def probe(grid, query):
    t = np.repeat([grid[1], 3 * grid[1]], 3)
    y = np.array([1, 1, 1, 2, 2, 2])
    pred = {"model": np.tile([0., 0.5], (6, 1))}
    try:
        result = score_cr(pred, t, y, grid, metrics=("brier",), n_jobs=1,
                          calibration_at=[query], calibration_n_bins=2)
    except ValueError as err:
        print(grid, repr(query), "rejected", err)
        return
    cols = ["times", "predicted_decile", "observed_freq"]
    print(grid, repr(query), result.calibration[cols].values.tolist())

for query in [0.3, 0.1 + 0.2, 0.300001]:
    probe([0.3, 0.300001], query)
for unit in [1., 1e-9]:
    probe([unit, 2 * unit], 1.1 * unit)
```

## Prediction and evaluation inputs

**Missing covariate.** Reverse the sign of one feature in both training and prediction. In both modes the two complete rows retain their cause-1 CIFs at time 2, [0.25, 0.75]. The row with NaN changes from 0.75 to 0.25. The [prediction input check](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_validation.py#L66-L81) allows NaN. The direction of the split determines which group receives the missing row.

**Probability scale.** The reference forest below produces integrated risk values of 2.25 and 6. Feeding them into a probability interface is deliberate misuse. The same AUC can conceal the mistake.

| Input at time 2 | AUC | Brier |
|---|---:|---:|
| CIF | 0.75 | 0.1875 |
| Integrated risk | 0.75 | 15.96875 |
| CIF as percentages | 0.75 | 3063 |

At time 2 all eight outcomes are known. The Brier score can be checked directly as the mean squared error against the indicator for cause 1 by that time.

```python
import numpy as np
from comprisk import CompetingRiskForest, score_cr

X = np.repeat([0., 10.], 4)[:, None]
t = np.array([1, 2, 2, 2, 2, 2, 2, 10.])
y = np.array([1, 2, 2, 2, 1, 1, 1, 0])
settings = dict(splitrule="logrank", n_estimators=1, sampsize=1.,
                nsplit=0, n_jobs=1, random_state=242012)
for mode in ["default", "reference"]:
    for sign in [1, -1]:
        model = CompetingRiskForest(mode=mode, **settings).fit(sign * X, t, y)
        query = sign * np.array([[0.], [10.], [np.nan]])
        print(mode, sign, model.predict_cif(query, [1, 2])[:, 0, :])
        if mode == "reference" and sign == 1:
            cif = model.predict_cif(X, [2])[:, 0, 0]
            area = model.predict_risk(X)
            for name, p in [("CIF", cif), ("area", area), ("percent", 100*cif)]:
                scores = score_cr({name: p[:, None]}, t, y, [2.], n_jobs=1,
                                  metrics=("brier", "auc"), calibration_at=[2.],
                                  calibration_n_bins=2)
                observed = (t <= 2) & (y == 1)
                print(name, scores.auc["AUC"].tolist(), scores.brier["Brier"].tolist(),
                      "hand calculation", np.mean((p - observed)**2))
```

## Missing prediction times

The middle column queries a missing time. In these examples it returns the same finite value as the final query. For instance, the first row of the Fine–Gray fit returns [0.181498, 0.884148, 0.884148]. This observation concerns a missing query, separate from the conventions for finite times beyond follow-up.

```python
import numpy as np
import comprisk as cr

X = np.repeat([0., 10.], 4)[:, None]
t = np.array([1, 2, 2, 2, 2, 2, 2, 10.])
y = np.array([1, 2, 2, 2, 1, 1, 1, 0])
settings = dict(splitrule="logrank", n_estimators=1, sampsize=1.,
                nsplit=0, n_jobs=1, random_state=242012)
for mode in ["reference", "default"]:
    model = cr.CompetingRiskForest(mode=mode, **settings).fit(X, t, y)
    print(mode, model.predict_cif(X[[0, -1]], [1., 2., np.nan, -np.inf, np.inf])[:, 0, :])

X = np.array([[2, 0], [-1, 2], [0, -1], [1, -1], [-2, 0],
              [0, 1], [2, -2], [-1, 1], [0, 2], [1, 0]], dtype=float)
t = np.arange(1, 11)
y = np.array([1, 2, 0, 1, 0, 1, 2, 1, 0, 1])
times = [1., np.nan, 10.]
print("AJ", cr.CumulativeIncidence().fit(t, y).timepoints(times)[0])
for model in [cr.FineGrayRegression(),
              cr.PenalizedFineGrayRegression(lambdas=[0.04], n_jobs=1)]:
    model.fit(X, t, y)
    print(type(model).__name__, model.predict_cumulative_incidence(X[:1], times))
```

## Integration horizon

**Eight subjects.** Vary only the last censoring time H. Group A has a cause-1 CIF of 0.25 from time 1 onward. Group B has zero until time 2, then 0.75. Integrated to H ≥ 2, the areas are 0.25(H−1) and 0.75(H−2). The groups tie at 2.5 and reverse order above it.

The [reference grid](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/forest.py#L357-L361) includes the last observation. The [default grid](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/forest.py#L403-L408) ends at the last event in this example. The default areas remain [0.25, 0] throughout. Both calculations follow their respective definitions. For comparisons, specify the integration endpoint as well as the forest mode.

```python
import numpy as np
from comprisk import CompetingRiskForest

X = np.repeat([0., 10.], 4)[:, None]
t = np.array([1, 2, 2, 2, 2, 2, 2, 10.])
y = np.array([1, 2, 2, 2, 1, 1, 1, 0])
settings = dict(splitrule="logrank", n_estimators=1, sampsize=1.,
                nsplit=0, n_jobs=1, random_state=242012)
for mode in ["reference", "default"]:
    for end in [2., 2.5, 3., 10.]:
        t[-1] = end
        model = CompetingRiskForest(mode=mode, **settings).fit(X, t, y)
        H = model.unique_times_[-1]
        expected = np.array([0.25 * (H - 1), 0.75 * (H - 2)])
        rows = X[[0, -1]]
        print(mode, end, "grid", model.unique_times_, "areas", model.predict_risk(rows),
              "expected", expected, "CIF", model.predict_cif(rows, [1, 2, 10])[:, 0, :])
```

## Permutation importance

**Seven fixed trees.** This sensitivity check changes only the integration endpoint in a manual reconstruction. At 4.58 the reconstruction agrees with the public importance calculation. At 38 it extends the last CIF value without adding events or growing new trees. Only the first row below is the default package result.

| Endpoint | Column 1 | Column 2 | Column 3 | Column 4 |
|---|---:|---:|---:|---:|
| 4.58 | −0.011152 | 0.006443 | 0.115788 | 0.085917 |
| 38 | −0.021702 | 0.037989 | 0.107831 | 0.024062 |

Columns 2 and 4 exchange ranks. The reconstruction uses the fitted default-mode tree arrays in 0.12.0, the same out-of-bag rows and the same permutation seeds for both endpoints. It enumerates weighted pairs for cause 1 with one competing cause. Two rows never appear out of bag and are excluded.

```python
import numpy as np
from comprisk import CompetingRiskForest

rng = np.random.default_rng(242012)
X = rng.normal(size=(48, 4))
t = np.round(rng.exponential(np.exp(-X[:, 0])), 2) + 1
y = rng.choice([0, 1, 2], 48)
t[-2:], y[-2:] = [25, 38], 0
forest = CompetingRiskForest(
    mode="default", n_estimators=7, random_state=8, n_jobs=1,
    max_depth=5, nsplit=0, split_ntime=None,
).fit(X, t, y)
grid = forest.unique_times_
seeds = np.random.RandomState(242012).randint(0, 2**31 - 1, size=(7, 4), dtype=np.int64)

def concordance(time, event, risk):
    # Censoring KM just before and just after each observation.
    left = np.ones(len(time))
    right = left.copy()
    for u in np.unique(time[event == 0]):
        later = np.sum(time > u)
        censored = np.sum((time == u) & (event == 0))
        jump = later / (later + censored)
        left[time > u] *= jump
        right[time >= u] *= jump
    num = den = 0.
    for i in np.flatnonzero((event == 1) & (right > 0)):
        for j in range(len(time)):
            if time[j] > time[i] or (time[j] == time[i] and event[j] == 0):
                other = right[i]
            elif event[j] == 2:
                other = left[j]
            else:
                continue
            weight = 1 / (left[i] * other)
            den += weight
            num += weight * (1 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0)
    return num / den

def oob_c(column, end):
    area, count = np.zeros(len(X)), np.zeros(len(X))
    for k, (tree, ids) in enumerate(zip(forest.trees_, forest.oob_indices_, strict=True)):
        rows = X[ids].copy()
        if column is not None:
            order = np.random.RandomState(seeds[k, column]).permutation(len(ids))
            rows[:, column] = rows[order, column]
        for row, i in zip(rows, ids, strict=True):
            node = 0
            while not tree.is_leaf_flags[node]:
                j = tree.features[node]
                edge = forest.bin_edges_[j][int(tree.split_values[node])]
                node = tree.left_children[node] if row[j] < edge else tree.right_children[node]
            curve = tree.leaf_table[tree.leaf_idx_of_node[node], 0]
            area[i] += curve @ np.diff(np.r_[grid, end])
            count[i] += 1
    keep = count > 0
    return concordance(t[keep], y[keep], area[keep] / count[keep])

reported = forest.compute_importance(random_state=242012, n_jobs=1).cause_1_vimp.values
print("package", reported)
for end in [grid[-1], 38.]:
    vimp = oob_c(None, end) - np.array([oob_c(j, end) for j in range(4)])
    print(end, vimp)
    if end == grid[-1]:
        np.testing.assert_allclose(vimp, reported, atol=1e-10, rtol=0)
```

## Floating-point split boundaries

Two distinct floating-point values can share a bin when their midpoint rounds to an endpoint. For 1 and 1 + 2⁻⁵² the default mode gives [0.5, 0.5] at time 3 while reference gives [1, 0]. For 2⁵²+1 and 2⁵²+2, the results switch. The [binning rule](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_binning.py#L41-L76) and [reference split](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_splits.py#L288-L315) treat equality differently. No cause weights are used here.

```python
import numpy as np
from comprisk import CompetingRiskForest

for base, step in [(0., 1.), (1., 2.**-52), (1., 2.**-51), (2.**52 + 1, 1.)]:
    X = np.repeat([base, base + step], 3)[:, None]
    assert len(np.unique(X)) == 2
    for mode in ["default", "reference"]:
        model = CompetingRiskForest(
            mode=mode, splitrule="logrank", n_estimators=1,
            sampsize=1., nsplit=0, n_jobs=1, random_state=242012,
        ).fit(X, np.arange(1, 7), [1, 1, 1, 2, 2, 2])
        print(base, step, mode, model.predict_cif(X[[0, -1]], [3])[:, 0, 0])
```

## Structured outcomes

The [Surv constructor](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_sklearn_compat.py#L48-L115) accepts custom names. The estimator looks up the literal names event and time. The pair status/days fails at fit. Deliberately reversing the names to time/event can pass here because the times are integers. For the second group the cause-1 CIF at time 2 then changes from 0.75 to 0. This is a misuse example. Reordering correctly named fields is a different operation.

```python
import numpy as np
from comprisk import CompetingRiskForest, Surv

X = np.repeat([0., 10.], 4)[:, None]
t = np.array([1, 2, 2, 2, 2, 2, 2, 10.])
y = np.array([1, 2, 2, 2, 1, 1, 1, 0])
settings = dict(splitrule="logrank", n_estimators=1, sampsize=1.,
                nsplit=0, n_jobs=1, random_state=242012)
t[-1] = 2.
for names in [("event", "time"), ("status", "days"), ("time", "event")]:
    packed = Surv.from_arrays(y, t, name_event=names[0], name_time=names[1])
    for mode in ["default", "reference"]:
        try:
            model = CompetingRiskForest(mode=mode, **settings).fit(X, packed)
        except TypeError as err:
            print(names, mode, err)
            continue
        print(names, mode, model.predict_cif(X[[0, -1]], [2])[:, 0, 0])
```

## Model archive completeness

This stress case uses an extreme covariate design from the [package test suite](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/tests/test_far_covariates.py). Two subjects with identical extreme values dominate the risk set at time zero and one has the target event. The expected CIF is 1 − exp(−0.5) ≈ 0.393469. The complete format-3 archive preserves it.

The second copy below deliberately omits one offset array. It still loads and returns 0.632121. The [loader](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/_serialize.py#L303-L324) allows optional fields across versions. The [prediction path](https://github.com/sunnyadn/comprisk/blob/56dcdf01c9852b3d1f368929fae8df3bb1fc831d/src/comprisk/fine_gray.py#L872-L883) suggests loss of the log(2) adjustment when the split representation is unavailable. This example concerns an incomplete archive. There was no observed error in the intact round trip.

```python
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import comprisk as cr

X = np.array([2.**53, 2.**53, 1, 0, 1, 0, 0, 0, 0, 0])[:, None]
t = [0, 0, 1, 1, 2, 2, 2, 2, 2, 2]
y = [1, 0, 1, 1, 2, 0, 0, 2, 0, 0]
model = cr.FineGrayRegression(gtol=1e-8, max_iter=100).fit(X, t, y)
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "synthetic.zip"
    model.save(str(path))
    print("complete", cr.load(str(path)).predict_cumulative_incidence(X[:1], [0]))
    altered = BytesIO()
    omit = "arrays/state_baseline_log_cum_hazard_offset.npy"
    with ZipFile(path) as src, ZipFile(altered, "w") as dst:
        assert json.loads(src.read("meta.json"))["format_version"] == 3
        assert omit in src.namelist()
        for key in src.namelist():
            if key != omit:
                dst.writestr(key, src.read(key))
    altered.seek(0)
    print("offset omitted", cr.load(altered).predict_cumulative_incidence(X[:1], [0]))
```
