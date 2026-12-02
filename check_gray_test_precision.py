"""Reduce and replay the README's Gray statistic precision discrepancy."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from comprisk import gray_test

archive = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("--reduce-to", type=Path)
args = parser.parse_args()
data = pd.read_csv(args.input)
threshold = 1e-14


def compare(subsets):
    with tempfile.TemporaryDirectory() as tmp:
        cases = Path(tmp) / "rows.txt"
        cases.write_text("".join(" ".join(str(i + 1) for i in rows) + "\n" for rows in subsets))
        output = subprocess.check_output([
            "Rscript", "--vanilla", str(archive / "compute_gray_test_subsets.R"), str(args.input), str(cases),
        ], text=True)
    ref = np.array([[float(value) for value in line.split()] for line in output.splitlines()])
    assert len(ref) == len(subsets)
    result = []
    for indices, r in zip(subsets, ref):
        d = data.iloc[indices]
        fits = [gray_test(d.time, d.event, d.x, cause=k, rho=0) for k in (1, 2)]
        python = np.array([value for fit in fits for value in (fit.stat, fit.pvalue)])
        assert all(fit.df == 1 for fit in fits)
        result.append((python, r, np.abs(python - r)))
    return result


def present(label, rows, result):
    python, r, error = result
    print(label, "n", len(rows), "ids", data.iloc[rows].id.tolist())
    for cause, i in enumerate((0, 2), start=1):
        print(f"cause={cause}, df=1, Python stat/p={python[i:i+2].tolist()}, "
              f"R stat/p={r[i:i+2].tolist()}, absolute errors={error[i:i+2].tolist()}")


rows = list(range(len(data)))
if args.reduce_to is None:
    present("replay", rows, compare([rows])[0])
else:
    # Preserve each observed group-by-event stratum while reducing.
    present("frozen original", rows, compare([rows])[0])
    for chunk in (len(rows) // 2, len(rows) // 4, len(rows) // 8, 16, 8, 4, 2, 1):
        while True:
            subsets = [rows[:i] + rows[i + chunk:] for i in range(0, len(rows), chunk)]
            subsets = [part for part in subsets if len(data.iloc[part].groupby(["x", "event"])) == 6]
            if not subsets:
                break
            results = compare(subsets)
            matches = [i for i, (_, _, error) in enumerate(results) if error[0] > threshold]
            if not matches:
                break
            choice = min(matches, key=lambda i: (len(subsets[i]), -results[i][2][0]))
            rows = subsets[choice]
            print("retained", len(rows), "rows, cause-1 error", results[choice][2][0], flush=True)
    present("reduced", rows, compare([rows])[0])
    control = []
    for i in range(len(rows)):
        subset = rows[:i] + rows[i + 1:]
        if len(data.iloc[subset].groupby(["x", "event"])) == 6:
            control.append(subset)
    if control:
        results = compare(control)
        assert all(error[0] <= threshold for _, _, error in results)
        choice = min(range(len(control)), key=lambda i: results[i][2][0])
        present("one-row removal control", control[choice], results[choice])
        control_path = args.reduce_to.with_name("gray_test_control_cohort.csv")
        with control_path.open("x") as stream:
            data.iloc[control[choice]].to_csv(stream, index=False)
    with args.reduce_to.open("x") as stream:
        data.iloc[rows].to_csv(stream, index=False)
