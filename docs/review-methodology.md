# Reviewing a numerical result

## Design a comparison

1. **Name the quantity.** Record the population, target cause, horizon, censoring and tie rules. For a [CIF check](statistical-review-guide.md#what-is-the-probability-being-estimated), write the risk set at each event time before reading the package output.
2. **Select a reference.** A hand calculation can expose a shared assumption in two libraries. An [R comparison](../round-01-v0.8.0/fit_competing_risk_models.R) adds evidence about agreement once weights, time points and defaults match. Record which inputs or estimates both methods share.
3. **Freeze the comparison rule.** Use exact equality for counts and label mappings. Choose output-specific numerical tolerances and state how to handle undefined values. Inspect the [original comparator](../round-01-v0.8.0/compare_model_outputs.py) before interpreting rounded tables.
4. **Change one factor.** Preserve the data and requested target under relabeling, or keep the folds fixed and vary the [scoring rule](../round-03-v0.11.0/follow-up-reproductions.md#cross-validation-criterion). Save the ordinary control alongside the adverse example.
5. **Trace the consequence.** Record convergence, coefficients, predictions and variance separately where applicable. For coverage, specify the repeated-sampling design and denominator. The [fixed-censoring calculation](../round-01-v0.8.0/check_calibration_intervals.py) sums the probabilities of counts whose interval contains 0.5.
6. **Preserve the comparison.** Keep the first discrepancy, input digest, versions, command, exit and unrounded result. Check the reference and extraction logic. Record any correction separately and restrict a later comparison to the same question and affected controls.

## Worked example

Could a solver report convergence while omitting a predictor that lowers the penalized objective? Begin with the [scalar example](../round-03-v0.11.0/low-curvature-mcp-scad.md). At curvature 0.10 and signal 0.18 the initial slope to the right of zero is positive. Yet at coefficient 1.8 both penalties are flat and both objectives are below zero. This establishes a possibility inside one update.

Next inspect the [0.11.0 notebook](../round-03-v0.11.0/review-checks.ipynb). Its 40-person fit uses different parameters. The [diagnostic update](../round-03-v0.11.0/follow-up-reproductions.md#mcp-and-scad-coordinate-update) changes an internal function in memory to generate a candidate. A separate [full-objective calculation](../round-03-v0.11.0/low-curvature-mcp-scad.md#public-fit-and-objective-check) checks it directly. All three target events occur first, so their risk sets are successive suffixes of the ordered rows. Divide the summed loss by 40 before adding the penalty.

At λ = 0.03 the released coefficient is zero. At 0.3728367 the MCP objective falls from 0.27475068 to 0.27103801 and the SCAD objective to 0.27193801. At λ = 0.30 both approaches keep zero. The lower feasible value demonstrates a selection difference on this input. Global optimality and population prediction accuracy remain open.

## Copyable check worksheet

```text
Public claim and versioned source =
Build / installation type / Python / R / libraries / platform =
Estimand / target cause / horizon / risk set / censoring / ties =
Cohort and digest / seed or fold IDs / effective observations =
Independent calculation / shared assumptions / expected intermediate value =
Absolute and relative tolerance / units / undefined-result rule =
Ordinary control and expected result =
Changed factor and predicted effect =
Invocation / exit / saved output and digest =
Observed estimate / error / convergence / variance definition =
Coverage design and denominator, if measured =
Downstream effect / alternative explanation / untested conditions =
Original evidence and any separately recorded correction or recheck =
```

[Coverage map](statistical-review-guide.md#coverage-map) · [Replay instructions](../README.md#replay-selected-checks)
