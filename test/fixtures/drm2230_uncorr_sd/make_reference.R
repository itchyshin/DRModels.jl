# Reference values for test_drm2230_{lognormal,truncnb2}_uncorr_sd.jl.
#   Rscript make_reference.R <drmTMB checkout at a16ca173> <output dir>
# Needs drmTMB installed from that checkout. The simulated data come from
# `same_group_slope_data()` in the checkout's own test file; no drmTMB source is copied here.
args <- commandArgs(TRUE)
suppressMessages(library(drmTMB))
exprs <- parse(file.path(args[1], "tests/testthat/test-same-group-slope-sd-regression.R"))
eval(Filter(function(e) identical(as.character(e[[2]])[1], "same_group_slope_data"), as.list(exprs))[[1]])
num <- function(v) paste0("[", paste(sprintf("%.17g", v), collapse = ", "), "]")
ri <- y ~ x + (1 | id) + (0 + x | id)
forms <- list(
  slope = bf(ri, sigma ~ 1, sd(id, dpar = "mu", coef = "x") ~ w),
  intercept = bf(ri, sigma ~ 1, sd(id, dpar = "mu", coef = "(Intercept)") ~ w),
  both = bf(ri, sigma ~ 1, sd(id, dpar = "mu", coef = "(Intercept)") ~ w,
            sd(id, dpar = "mu", coef = "x") ~ w),
  plain = bf(ri, sigma ~ 1)
)
for (name in c("lognormal", "truncated_nbinom2")) {
  dat <- same_group_slope_data(name)
  writeLines(sprintf("%.17g", dat$y), file.path(args[2], paste0(name, "_y.csv")))
  out <- c(paste("drmtmb_commit =", '"a16ca1732f008166236b72869527592e8054cae3"'),
           paste("x =", num(dat$x[1:28])), paste("w =", num(dat$w[!duplicated(dat$id)])))
  for (nm in names(forms)) {
    fit <- drmTMB(forms[[nm]], family = get(name)(), data = dat, control = drm_control(se = FALSE))
    o <- fit$obj; o$env$inner.control$tol10 <- 0; o$env$inner.control$grad.tol <- 1e-12
    opt <- fit$opt$par; b <- names(opt)
    # Julia order: mu, sigma, intercept log-SD coefficients, slope log-SD coefficients
    ord <- c(which(b %in% c("beta_mu", "beta_sigma")),
             if (nm == "slope") c(which(b == "log_sd_mu"), which(b == "beta_sd_mu"))
             else c(which(b == "beta_sd_mu"), which(b == "log_sd_mu")))
    off <- opt + rep(c(0.1, -0.07, 0.05), length.out = length(opt))
    ll <- function(p) { o$fn(p); -as.numeric(o$fn(p)) }
    out <- c(out, "", paste0("[", nm, "]"), paste("converged =", tolower(is_converged(fit))),
             paste("theta =", num(opt[ord])), paste("theta_off =", num(off[ord])),
             paste("loglik_off =", sprintf("%.17g", ll(off))),
             paste("loglik =", sprintf("%.17g", ll(opt))))
    # TMB's exact inner Hessian at the mode, 2x2 block of groups 1, 11, ..., 91
    H <- as.matrix(o$env$spHess(o$env$last.par, random = TRUE)); g <- seq(1, 91, by = 10); G <- nlevels(dat$id)
    out <- c(out, paste("h_group =", num(g)), paste("h11 =", num(H[cbind(g, g)])),
             paste("h12 =", num(H[cbind(G + g, g)])), paste("h22 =", num(H[cbind(G + g, G + g)])))
  }
  writeLines(out, file.path(args[2], paste0(name, ".toml")))
}
