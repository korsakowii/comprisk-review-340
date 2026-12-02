args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages(library(prodlim))
suppressPackageStartupMessages(library(survival))


options(digits = 17)
d <- read.csv(file.path(args[1], "ipcw_scores_cohort.csv"))
print(packageVersion("riskRegression"))
cases <- list(
  four = d[1:4, ], five = d,
  five_change_E = transform(d, risk = ifelse(id == "E", 1, risk)),
  constant = transform(d[1:4, ], risk = 0.5)
)
expected <- rbind(c(2/3, .2675), c(3/4, .224), c(3/4, .224), c(.5, .25))
errors <- vapply(seq_along(cases), function(i) {
  rows <- cases[[i]]
  fit <- riskRegression::Score(
    list(fixed = matrix(rows$risk, ncol = 1)),
    Hist(time, event) ~ 1, data = rows, cause = 1, times = 2,
    metrics = c("auc", "brier"), cens.model = "km", cens.method = "ipcw",
    se.fit = FALSE, conf.int = FALSE, null.model = FALSE, plots = NULL
  )
  actual <- c(fit$AUC$score$AUC, fit$Brier$score$Brier)
  error <- actual - expected[i, ]
  print(list(case = names(cases)[i], actual = actual, expected = expected[i, ], error = error))
  max(abs(error))
}, numeric(1))
stopifnot(all(errors <= 1e-12))
