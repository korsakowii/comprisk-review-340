library(cmprsk)
stopifnot(packageVersion("cmprsk") == "2.2-12")
cohort <- read.csv("cohort.csv")
rows <- lapply(c(FALSE, TRUE), function(control) {
  event <- cohort$event
  if (control) event[event == 0] <- 2
  fit <- crr(cohort$time, event, as.matrix(cohort[c("x1", "x2")]),
             gtol = 1e-10, maxiter = 100)
  stopifnot(fit$converged)
  data.frame(control, variable = names(fit$coef), beta = unname(fit$coef),
             se = sqrt(diag(fit$var)), covariance12 = fit$var[1, 2])
})
write.csv(do.call(rbind, rows), stdout(), row.names = FALSE)
