# Data and drmTMB reference for test_student_indep_second_start_2159.jl (drmTMB 0.7.0).
library(drmTMB)
for (s in c(505, 526)) {
  set.seed(s); n <- 200; G <- 15
  d <- data.frame(x = rnorm(n), g = sprintf("g%02d", sample(G, n, TRUE)))
  u <- rnorm(G, 0, 0.15)[as.integer(factor(d$g))]
  d$y <- 0.2 + 0.5 * d$x + u * d$x + rnorm(n) * 0.9
  write.csv(d, sprintf("s%d.csv", s), row.names = FALSE, quote = FALSE)
  f <- drmTMB(bf(y ~ x + (0 + x | g), sigma ~ 1, nu ~ 1), family = student(), data = d)
  # par: beta_mu (2), log sigma, log(nu - 2), log slope SD
  cat(s, sprintf("%.6f", as.numeric(logLik(f))), signif(f$opt$par, 6), "\n")
}
# o302.csv (from gen_outlier.jl): outlier data where the first start wins.
d <- read.csv("o302.csv")
f <- drmTMB(bf(y ~ x + (0 + x | g), sigma ~ 1, nu ~ 1), family = student(), data = d)
cat("o302", sprintf("%.6f", as.numeric(logLik(f))), signif(f$opt$par, 6), "\n")
# d155.csv, bad112.csv (from gen_d155.jl): the second start reaches a higher Laplace value at a
# degenerate fit.
for (tag in c("d155", "bad112")) {
  d <- read.csv(paste0(tag, ".csv"))
  f <- drmTMB(bf(y ~ x + (0 + x | g), sigma ~ w, nu ~ w), family = student(), data = d)
  cat(tag, sprintf("%.6f", as.numeric(logLik(f))), signif(f$opt$par, 6), isTRUE(f$sdr$pdHess), "\n")
}
