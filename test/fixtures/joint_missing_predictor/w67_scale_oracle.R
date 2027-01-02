# Run from the repository root with the pinned drmTMB build on R_LIBS:
# Rscript --vanilla test/fixtures/joint_missing_predictor/w67_scale_oracle.R
source("tools/drmtmb_provenance_lib.R")
provenance <- drmtmb_provenance()
stopifnot(
  identical(provenance$version, "0.9.0"),
  identical(provenance$code_hash,
            "45ccaef54c9b90e475dfbf3aeb54fdc668714ed6eba62ecf10f199b477ca9f5e")
)
library(drmTMB)

i <- seq_len(32L)
z <- seq(-1.2, 1.2, length.out = length(i))
mean_x <- 0.15 + 0.65 * z
x <- mean_x + 0.15 * sin(i)
x[c(8L, 18L, 24L)] <- NA_real_

evaluate <- function(fit, parameters) {
  nll <- fit$obj$fn(parameters)
  effective <- unique(fit$obj$report()$log_sigma)
  stopifnot(length(effective) == 1L, is.finite(nll), is.finite(effective))
  c(nll = nll, effective = effective)
}

cat("# drmTMB source 99bb72f653ab9517475752b94b8da2b4022c4bb3\n")
cat("# drmTMB namespace SHA-256 ", provenance$code_hash, "\n", sep = "")
cat("case\traw_logsd\teffective_logsd\tnll\td_nll_d_raw\td_effective_d_raw\n")
for (case in c("constant", "coupled")) {
  slope <- if (case == "constant") 0 else 0.08
  b <- if (case == "constant") 0 else 0.35
  y <- 0.25 + slope * z + b * ifelse(is.na(x), mean_x, x)
  if (case == "coupled") y <- y + 1e-7 * cos(i)
  y[c(4L, 24L)] <- NA_real_
  fit <- suppressWarnings(drmTMB(
    bf(y ~ z + mi(x), sigma ~ 1), data = data.frame(y, x, z),
    impute = list(x = x ~ z),
    missing = miss_control(response = "include", predictor = "model")
  ))

  parameter_names <- names(fit$opt$par)
  stopifnot(identical(parameter_names, c(
    rep("beta_mu", 3), "beta_sigma", rep("beta_mi", 2), "log_sigma_mi"
  )), nobs(fit) == 30L)
  for (raw in c(-48, -32, -22, -16, -13, -12, -6, 0, 12, 13, 20, 32, 48)) {
    parameters <- setNames(c(0.25, slope, b, raw, 0.15, 0.65, log(0.11)), parameter_names)
    result <- evaluate(fit, parameters)
    score <- fit$obj$gr(parameters)[4L]
    h <- 1e-4
    above <- evaluate(fit, replace(parameters, 4L, raw + h))
    below <- evaluate(fit, replace(parameters, 4L, raw - h))
    rate <- (above[["effective"]] - below[["effective"]]) / (2 * h)
    cat(case, paste(sprintf("%.17g", c(raw, result[["effective"]],
                                      result[["nll"]], score, rate)), collapse = "\t"),
        sep = "\t")
    cat("\n")
  }
}
