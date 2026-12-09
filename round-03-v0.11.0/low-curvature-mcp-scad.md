# Low-curvature MCP and SCAD updates in comprisk 0.11.0

The question is whether a routine public fit can drop a predictor because of the coordinate update it uses. Two checks connect the update rule to the fitted model.

## Why check curvature as well as signal?

MCP and SCAD shrink small coefficients toward zero. For sufficiently large coefficients the penalty stops increasing. When updating one coefficient, the solver balances the change in model fit against that penalty. The code returns zero as soon as `abs(z) <= l1`, where `z` measures the pull away from zero and `l1` is the penalty threshold. This check tells us about small moves near zero. Whether a larger move can do better also depends on how sharply the working loss curves upward.

A scalar example makes the distinction visible. Take the one-coordinate objective `Q(b) = v*b²/2 − z*b + penalty(|b|)`, with no ridge component, curvature `v = 0.10`, signal `z = 0.18` and penalty threshold `l1 = 0.20`. Moving a little to the right of zero increases the objective (the initial slope is 0.02). Yet at `b = 1.8`, the loss term is −0.162 and both penalties have reached their flat tails:

| Penalty | Q(0) | Q(1.8) |
|---|---:|---:|
| MCP (γ = 2.7) | 0 | −0.108 |
| SCAD (γ = 3.7) | 0 | −0.068 |

The usual strictly convex coordinate regime requires effective curvature above `1/γ` for MCP or `1/(γ−1)` for SCAD. The thresholds coincide at about 0.37037 for these particular choices of γ. Below the threshold, zero can still win; the signal check alone cannot settle that comparison. [Released update functions](https://github.com/sunnyadn/comprisk/blob/6ebf90f5fb0690dc296788d9dff8e86ed433375b/src/comprisk/penalized_fine_gray.py#L124-L145)

The scalar example establishes what can happen inside an update. The separate 40-person example below asks whether the public estimator actually reaches this regime and whether the final coefficient changes.

## Synthetic cohort

Each participant contributes one observation. Follow-up times are the integers 1 through 40. In time order, the predictor repeats (+1, +1, −1, −1) ten times. All target events precede competing events and censoring so each target-event risk set can be reconstructed by hand.

| Follow-up time | Observed outcome | Group A (+1) | Group B (−1) |
|---|---|---:|---:|
| 1–3 | Target event (code 1), in order A, A, B | 2 | 1 |
| 4–21 | Competing event (code 2) | 9 | 9 |
| 22–40 | Censored (code 0) | 9 | 10 |
| Total | | 20 | 20 |

## Public fit and objective check

With default standardization and a single supplied λ of 0.03, both released fits report convergence at zero. The first coordinate update has signal 0.02695682 and effective curvature 0.07307608. The curvature thresholds for MCP (γ = 2.7) and SCAD (γ = 3.7) are both about 0.37037. Comparing the knots and feasible stationary points of the scalar objective in each update gave a final coefficient of 0.3728367 for both penalties. At λ = 0.30 both update methods retained zero.

| Penalty | Objective at released coefficient 0 | Objective at 0.3728367 (λ = 0.03) |
|---|---:|---:|
| MCP | 0.27475068 | 0.27103801 |
| SCAD | 0.27475068 | 0.27193801 |

With only one predictor, a zero coefficient gives the two groups identical fitted risk curves. A nonzero coefficient distinguishes them. The λ = 0.30 control shows that comparing candidates can still drop the predictor. These comparisons hold the cohort and penalty strength fixed within each run.

To reproduce where 0.3728367 comes from, run the [coordinate-update comparison](follow-up-reproductions.md#mcp-and-scad-coordinate-update) or the first section of the [executed notebook](review-checks.ipynb). It generates the coefficient by comparing candidate values on each penalty segment. The following standalone check uses the released package and independently evaluates the full penalized objective at both coefficients. The predictor already has mean zero and unit population variance. Nobody has been censored or experienced a competing event before any target event, so the risk set for each event is the remaining suffix of the cohort. The alternative coefficient lies in the flat tail of both penalties at λ = 0.03.

```python
from importlib.metadata import version
import numpy as np
from comprisk import PenalizedFineGrayRegression

assert version("comprisk") == "0.11.0"
x = np.tile([1., 1., -1., -1.], 10)
time = np.arange(1., 41.)
event = np.repeat([1, 2, 0], [3, 18, 19])
lam = 0.03
b = 0.3728367

def loss(beta):
    eta = x * beta
    return sum(np.logaddexp.reduce(eta[i:]) - eta[i] for i in range(3)) / len(x)

for kind, gamma in [("mcp", 2.7), ("scad", 3.7)]:
    model = PenalizedFineGrayRegression(
        penalty=kind, gamma=gamma, lambdas=[lam], tol=1e-9
    ).fit(x[:, None], time=time, event=event)
    assert model.converged_ and model.coef_[0] == 0
    assert b > gamma * lam
    tail_penalty = (gamma if kind == "mcp" else gamma + 1) * lam**2 / 2
    alternative = loss(b) + tail_penalty
    assert alternative < loss(0)
    print(kind, model.coef_[0], loss(0), alternative)
```

This fixture demonstrates a change in variable selection on one valid input. Three target events provide little information about the underlying group effect. The comparison concerns solver behavior at a fixed penalty, and does not establish which fitted risk curve predicts better in a population.
