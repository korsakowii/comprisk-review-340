# Fine–Gray robust standard errors in comprisk and cmprsk

Tested with comprisk 0.11.0, R 4.5.0 and cmprsk 2.2-12. Both programs fit the same ten synthetic observations with cause 1 as the target and 0 as censoring. For the control, change the three censored observations to competing events (code 2), retaining their follow-up times and covariates.

| Fixture | Variable | Python robust SE | R SE |
|---|---|---:|---:|
| Three censored | x1 | 0.73154204 | 0.72730747 |
| Three censored | x2 | 0.53935551 | 0.54609358 |
| No censoring | x1 | 0.56704611 | 0.56704611 |
| No censoring | x2 | 0.41815781 | 0.41815781 |

Both fits converged on each fixture. The largest absolute coefficient difference was below 6e-16. The maximum absolute difference across covariance matrix entries was 0.00731382 with censoring and below 8e-16 in the control. This checks numerical agreement on two inputs. It does not measure confidence interval coverage.

## Reproduce

Save the following as `fixture.csv` in the working directory used by both programs.

```csv
time,event,x1,x2
1,1,2,0
2,2,-1,2
3,0,0,-1
4,1,1,-1
5,0,-2,0
6,1,0,1
7,2,2,-2
8,1,-1,1
9,0,0,2
10,1,1,0
```

Run in R with cmprsk installed:

```r
library(cmprsk)
d <- read.csv("fixture.csv")
for (control in c(FALSE, TRUE)) {
  event <- d$event
  if (control) event[event == 0] <- 2
  fit <- crr(d$time, event, as.matrix(d[c("x1", "x2")]),
             gtol = 1e-10, maxiter = 100)
  stopifnot(fit$converged)
  print(list(no_censoring = control, beta = fit$coef,
             se = sqrt(diag(fit$var)), covariance = fit$var), digits = 10)
}
```

Run in Python with comprisk 0.11.0 installed:

```python
import pandas as pd
from comprisk import FineGrayRegression

data = pd.read_csv("fixture.csv")
for control in (False, True):
    event = data.event.replace(0, 2) if control else data.event
    fit = FineGrayRegression(robust_se=True, gtol=1e-10, max_iter=100)
    fit.fit(data[["x1", "x2"]], time=data.time, event=event)
    assert fit.converged_
    print("no_censoring", control, "beta", fit.coef_, "SE", fit.se_, "covariance", fit.var_)
```
