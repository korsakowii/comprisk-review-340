args <- commandArgs(trailingOnly = TRUE)
inputs <- args[1]
strict <- "--strict" %in% args
options(digits = 17)
emit <- function(cohort, cause, model, term, value, converged = "", iterations = "") {
  cat(paste(cohort, cause, model, term, sprintf("%.17g", value),
            converged, iterations, sep = ","), "\n", sep = "")
}
cat("cohort,cause,model,term,value,converged,iterations\n")
for (cohort in c("continuous", "tied")) {
  rows <- read.csv(file.path(inputs, paste0("model_cohort_", cohort, "_times.csv")))
  stopifnot(identical(rows$id, seq_len(400)))
  X <- as.matrix(rows["x"])
  for (cause in 1:2) {
    if (cohort == "continuous") {
      fg <- cmprsk::crr(rows$time, rows$event, cov1 = X, failcode = cause, cencode = 0,
                        gtol = if (strict) 1e-12 else 1e-6,
                        maxiter = if (strict) 100 else 10)
      # crr does not expose its actual iteration count in the fitted object.
      emit(cohort, cause, "Fine-Gray", "beta", fg$coef[1], fg$converged)
      pred <- predict(fg, cov1 = matrix(c(0, 1), ncol = 1))
      times <- c(1, 3, 5)
      at <- findInterval(times, pred[, 1])
      for (x in 0:1) for (i in seq_along(times)) {
        value <- c(0, pred[, 2 + x])[at[i] + 1]
        emit(cohort, cause, "Fine-Gray", paste0("x=", x, " t=", times[i]), value, fg$converged)
      }
    }
    cox <- survival::coxph(
      survival::Surv(time, event == cause) ~ x, data = rows, ties = "breslow",
      control = survival::coxph.control(eps = if (strict) 1e-12 else 1e-9,
                                       iter.max = if (strict) 100 else 20)
    )
    emit(cohort, cause, "Cox", "beta", coef(cox)[1], "", cox$iter)
    for (swap in c(FALSE, TRUE)) {
      name <- if (swap) "Gray swapped" else "Gray"
      group <- if (swap) 1 - rows$x else rows$x
      gray <- cmprsk::cuminc(rows$time, rows$event, group = group, rho = 0, cencode = 0)$Tests
      for (pair in list(c("stat", "stat"), c("df", "df"), c("p", "pv"))) {
        emit(cohort, cause, name, pair[1], gray[as.character(cause), pair[2]])
      }
    }
  }
}
