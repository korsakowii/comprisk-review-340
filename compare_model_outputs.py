"""Compare the machine-readable tables from the Python and R model runs."""
import io
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def read_table(path):
    text = Path(path).read_text()
    assert text.rstrip().endswith("exit=0")
    table = text[text.index("cohort,cause,model,term,value,"):].split("\n\nexit=")[0]
    return pd.read_csv(io.StringIO(table), float_precision="round_trip")


keys = ["cohort", "cause", "model", "term"]
python, r = [read_table(path) for path in sys.argv[1:]]
table = python.merge(r, on=keys, suffixes=("_python", "_r"), validate="one_to_one")
assert len(table) == len(python) == len(r)
table["abs_error"] = (table.value_python - table.value_r).abs()
table["tolerance"] = np.where(table.model.str.startswith("Gray"), 1e-7, 1e-6)
table.loc[table.term == "df", "tolerance"] = 0
table["pass"] = table.abs_error <= table.tolerance
print(table.to_csv(index=False, float_format="%.17g"), end="")
for engine in ("python", "r"):
    gray = table[table.model.isin(["Gray", "Gray swapped"])].pivot(
        index=["cohort", "cause", "term"], columns="model", values=f"value_{engine}",
    )
    error = (gray["Gray swapped"] - gray["Gray"]).abs().max()
    print(f"{engine} maximum Gray relabeling error: {error:.17g}")
    assert error <= 1e-7
assert table["pass"].all()
