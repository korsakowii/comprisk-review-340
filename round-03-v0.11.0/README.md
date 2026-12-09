# Round 03 · comprisk 0.11.0

[Published follow-up review on pyOpenSci #340](https://github.com/pyOpenSci/software-submission/issues/340#issuecomment-7541293629) · [Evidence snapshot used in the review](https://github.com/korsakowii/comprisk-review-340/tree/a11bbd3368258c61aff0f88facbbcff0f554dc55/round-03-v0.11.0)

| Finding | Observed in the fixture | Reproduction |
|---|---|---|
| MCP and SCAD variable selection | At λ = 0.03, comparing coordinate candidates changes the coefficient from 0 to 0.373 and lowers the objective. At λ = 0.30 both fits give zero. | [40-person cohort and objective check](low-curvature-mcp-scad.md) |
| Cross-validation criterion | The same folds and fitted coefficients select λ = 0.10 for held-out events on full risk sets and λ = 0.30 for full minus training. | [Scores for all three candidates](follow-up-reproductions.md#cross-validation-criterion) |
| Input validation | Fractional event codes and negative follow-up reach the public cumulative incidence curve. | [Inputs and observed curves](follow-up-reproductions.md#input-validation) |
| Fine–Gray robust standard errors | With censoring, the two absolute SE differences are 0.0042 and 0.0067. In the control, both SEs agree to numerical precision. | [Python/R comparison](fine-gray-robust-se.md) |

## Run the checks

[Open the executed notebook](review-checks.ipynb) to see inputs, code and outputs together. To rerun, install Python with Jupyter, pandas and `comprisk==0.11.0`. Install R with `cmprsk` 2.2-12 and make `Rscript` available on PATH. Open the notebook in this directory and choose **Restart Kernel and Run All Cells**. The last cell invokes the [R script](compare_robust_se.R) and compares both implementations on the same [cohort](cohort.csv). You can also run `Rscript --vanilla compare_robust_se.R` here.

The checks cover specific synthetic inputs and the pinned software versions. The SE comparison addresses numerical agreement on those inputs; coverage and predictive accuracy were not measured.
