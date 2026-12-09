args <- commandArgs(trailingOnly = TRUE)
options(digits = 17)
for (name in c("continuous", "tied")) {
  d <- read.csv(file.path(args[1], paste0("model_cohort_", name, "_times.csv")))
  for (cause in 1:2) {
    formula <- survival::Surv(time, event == cause) ~ x
    breslow <- coef(survival::coxph(formula, data = d, ties = "breslow"))
    efron <- coef(survival::coxph(formula, data = d, ties = "efron"))
    print(list(cohort = name, cause = cause, breslow = breslow,
               efron = efron, difference = efron - breslow))
    if (name == "tied") stopifnot(abs(efron - breslow) > 1e-6)
    if (name == "continuous") stopifnot(abs(efron - breslow) <= 1e-12)
  }
}
