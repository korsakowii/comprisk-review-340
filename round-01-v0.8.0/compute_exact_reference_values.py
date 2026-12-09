"""Independent rational-arithmetic checks for the synthetic examples."""
from fractions import Fraction as F
from itertools import groupby

cohort = [(1, 2), (2, 1), (2, 2), (2, 0), (4, 1), (5, 0)]
survival = F(1)
incidence = {1: F(0), 2: F(0)}
for t, rows in groupby(sorted(cohort), key=lambda x: x[0]):
    events = [code for _, code in rows]
    risk_set = sum(obs >= t for obs, _ in cohort)
    for cause in (1, 2):
        incidence[cause] += survival * F(events.count(cause), risk_set)
    survival *= 1 - F(sum(code != 0 for code in events), risk_set)
    print("AJ", t, incidence[1], incidence[2], survival)
    assert sum(incidence.values()) + survival == 1

def metrics(rows, horizon):
    # Compute the censoring-survival steps from the observation times.
    before, after = {}, {}
    g = F(1)
    for t in sorted({r[0] for r in rows}):
        before[t] = g
        n = sum(time >= t for time, _, _ in rows)
        censored = sum(time == t and code == 0 for time, code, _ in rows)
        g *= 1 - F(censored, n)
        after[t] = g

    g_horizon = next((after[t] for t in sorted(after, reverse=True) if t <= horizon), F(1))
    known = []
    for t, code, p in rows:
        if t <= horizon and code == 0:
            continue
        outcome = int(t <= horizon and code == 1)
        weight = 1 / (before[t] if t <= horizon else g_horizon)
        known.append((outcome, p, weight))

    brier = sum(w * (y - p)**2 for y, p, w in known) / len(rows)
    correct = total = F(0)
    for case, cp, cw in known:
        for other, op, ow in known:
            if case and not other:
                correct += cw * ow * (int(cp > op) + F(cp == op, 2))
                total += cw * ow
    return correct / total, brier

four = [(F(1), 1, F(6,10)), (F(3,2), 2, F(9,10)), (F(3), 1, F(3,10)), (F(4), 0, F(1,10))]
for label, rows in [("four", four), ("five", four + [(F(7,4), 0, F(1,2))])]:
    auc, brier = metrics(rows, F(2))
    print(label, "AUC", auc, "Brier", brier, float(brier))
