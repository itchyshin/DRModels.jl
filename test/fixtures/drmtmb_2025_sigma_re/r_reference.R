# Reference values for test/test_drmtmb_2025_sigma_re_curvature.jl (drmTMB issue 2025).
# The data are the first five columns of main.csv written by
# docs/dev-log/parity-scorecard/gen_data.R (seed 20261203, 300 rows).
# Run in this directory: Rscript r_reference.R
library(drmTMB)
d <- read.csv("main_y_x_z_f_g.csv")
d$f <- factor(d$f, levels = c("a", "b"))
contrasts(d$f) <- contr.treatment(levels(d$f))
fit <- drmTMB(bf(y ~ x + f, sigma ~ 1 + (1 | g)), gaussian(), data = d, engine = "tmb")
cat("drmTMB", as.character(packageVersion("drmTMB")), "TMB", as.character(packageVersion("TMB")), R.version.string, "\n")
cat("pd_hessian", convergence_info(fit)$pd_hessian, "\n")
cat("status", convergence_status(fit), "\n")
cat("logLik", sprintf("%.15g", as.numeric(logLik(fit))), "\n")
cat(paste(names(fit$opt$par), sprintf("%.12g", fit$opt$par)), sep = "\n")
V <- fit$sdr$cov.fixed
H <- solve(V)
cat("se", sprintf("%.10g", sqrt(diag(V))), "\n")
cat("eigenvalues of the outer Hessian", sprintf("%.10g", eigen((H + t(H)) / 2, symmetric = TRUE)$values), "\n")
