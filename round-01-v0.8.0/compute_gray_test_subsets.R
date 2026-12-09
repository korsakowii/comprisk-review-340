args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1])
cases <- if (length(args) > 1) readLines(args[2]) else paste(seq_len(nrow(data)), collapse = " ")
for (line in cases) {
  indices <- as.integer(strsplit(line, " ", fixed = TRUE)[[1]])
  d <- data[indices, ]
  fit <- cmprsk::cuminc(d$time, d$event, group = d$x, rho = 0, cencode = 0)$Tests
  cat(sprintf("%.17g %.17g %.17g %.17g\n", fit["1", "stat"], fit["1", "pv"],
              fit["2", "stat"], fit["2", "pv"]))
}
