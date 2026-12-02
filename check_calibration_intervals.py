from math import comb
import numpy as np
import comprisk
from comprisk import calibration_cr

print("comprisk", comprisk.__version__)
for observed in (100, 10):
    covered = []
    for k in range(observed + 1):
        # First bin: fixed follow-up independent of cause. Both causes occur at day 2.
        # Second bin: 100 fully observed controls for the two-bin API.
        time = np.r_[np.ones(100-observed), np.full(observed+100, 2.)]
        event = np.r_[np.zeros(100-observed, int), np.ones(k, int),
                      np.full(observed-k, 2), np.tile([1, 2], 50)]
        pred = np.repeat([.5, .8], 100)[:, None]
        row = calibration_cr({"m": pred}, test_time=time, test_event=event,
                             eval_times=np.array([2.]), cause=1, n_bins=2).iloc[0]
        if row.lower_ci <= .5 <= row.upper_ci:
            covered.append(k)
        if k == observed // 2:
            print(observed, k, row.observed_freq, row.lower_ci, row.upper_ci)
    numerator = sum(comb(observed, k) for k in covered)
    print("accepted k", min(covered), max(covered), "exact coverage", numerator / 2**observed)
