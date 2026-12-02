args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(file.path(args[1], "cumulative_incidence_cohort.csv"))
expected <- read.csv(file.path(args[1], "cumulative_incidence_expected.csv"))
as_fraction <- function(x) {
  parts <- as.numeric(strsplit(as.character(x), "/", fixed = TRUE)[[1]])
  if (length(parts) == 2) parts[1] / parts[2] else parts[1]
}
options(digits = 17)
print(sessionInfo())
print(packageVersion("cmprsk"))
ref <- cmprsk::cuminc(d$time, d$event, cencode = 0)
actual <- cmprsk::timepoints(ref, expected$time)$est
target <- t(sapply(expected[c("cause1", "cause2")], function(col) sapply(col, as_fraction)))
print(actual)
print(actual - target)
stopifnot(max(abs(actual - target)) <= 1e-12)
