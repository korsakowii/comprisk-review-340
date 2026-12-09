# Low-curvature MCP and SCAD updates in comprisk 0.11.0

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

The following standalone check uses the released package and independently evaluates the full penalized objective at both coefficients. The predictor already has mean zero and unit population variance. Nobody has been censored or experienced a competing event before any target event, so the risk set for each event is the remaining suffix of the cohort. The alternative coefficient lies in the flat tail of both penalties at λ = 0.03.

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
