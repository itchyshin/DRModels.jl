# Writes the six simulated data sets of test_biv_re_agree.jl (data only).
# Usage: Rscript make_data.R <outdir>
# Each is a bivariate Gaussian with one random intercept pair per group g:
#   y1 = b10 + b11 x1 + u1[g] + e1,  y2 = b20 + b21 x2 + u2[g] + e2,
#   (u1, u2) ~ N(0, Sigma_g) with SDs sd1, sd2 and correlation rg,
#   (e1, e2) residual pair with SDs s1, s2 and correlation rho.
od <- commandArgs(TRUE)[1]
gen <- function(seed, sizes, sd1, sd2, rg, cov = FALSE, miss = 0) {
  set.seed(seed)
  G <- length(sizes); g <- rep(sprintf("g%03d", seq_len(G)), sizes); n <- length(g)
  gi <- rep(seq_len(G), sizes)
  z1 <- rnorm(G); z2 <- rnorm(G)
  u1 <- sd1 * z1; u2 <- sd2 * (rg * z1 + sqrt(1 - rg^2) * z2)
  x1 <- rnorm(n); x2 <- rnorm(n)
  s1 <- exp(0.1 + if (cov) 0.3 * x1 else 0); s2 <- exp(-0.2)
  rho <- if (cov) tanh(0.2 + 0.4 * x1) else 0.3
  e1 <- rnorm(n); e2 <- rnorm(n)
  d <- data.frame(g = g, x1 = x1, x2 = x2,
                  y1 = 0.3 + 0.5 * x1 + u1[gi] + s1 * e1,
                  y2 = -0.3 + 0.4 * x2 + u2[gi] + s2 * (rho * e1 + sqrt(1 - rho^2) * e2))
  if (miss > 0) {                       # missing responses: y1 only, y2 only, and both
    k <- sample(n, round(miss * n))
    d$y1[k[seq(1, length(k), 3)]] <- NA
    d$y2[k[seq(2, length(k), 3)]] <- NA
    d$y1[k[seq(3, length(k), 3)]] <- NA; d$y2[k[seq(3, length(k), 3)]] <- NA
  }
  d
}
set.seed(20261223)
unb1 <- c(sample(2:14, 36, replace = TRUE), rep(1, 6))      # 36 groups of 2 to 14 rows, 6 singletons
unb2 <- c(sample(1:12, 45, replace = TRUE), 25, 30)
unb3 <- c(sample(2:10, 50, replace = TRUE), rep(1, 5))
w <- function(d, f) write.csv(d, file.path(od, f), row.names = FALSE, na = "NA")
w(gen(101, rep(6, 40), 0.8, 0.6, 0.5), "a_balanced.csv")                      # balanced
w(gen(102, unb1, 0.9, 0.5, -0.4), "b_unbalanced.csv")                         # unbalanced groups
w(gen(103, unb2, 0.7, 0.7, 0.6, miss = 0.15), "c_missing.csv")                # unbalanced, 15% rows with a missing response
w(gen(104, rep(8, 80), 0.9, 0.7, 0.97), "d_cor_high.csv")                     # group correlation near +1
w(gen(105, unb3, 0.8, 0.9, -0.96, cov = TRUE), "e_cor_low_cov.csv")           # near -1, unbalanced, covariates on sigma1 and rho12
w(gen(106, rep(c(3, 9), 30), 1.0, 0.6, 0.985, miss = 0.08), "f_cor_high_miss.csv")  # near +1 with missing responses
