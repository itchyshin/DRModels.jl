# gen_zi_re_fitted.R -- drmTMB 0.8.1 `fitted()` for ZIP and hurdle-NB2 (1 | g) cells of
# test/test_zi_re_laplace_parity.jl.
#
#   DRMTMB_LIB=<library with drmTMB 0.8.1> Rscript test/parity/gen_zi_re_fitted.R
#
# drmTMB tag v0.8.1 commit 6fc0910ede9dff8312bd1bd0cd9ea5dd71d23c94
# (this generator records that SHA in each route's fitted_r.provenance.toml).
#
# Writes test/fixtures/zi_re_parity/<route>/fitted_r.csv with, per row of data.csv,
# the drmTMB `fitted()` value (`cond`: random-effect modes included) and the value
# with the random effect at zero (`pop`: `predict(..., type = "response")`).
.libPaths(c(Sys.getenv("DRMTMB_LIB"), .libPaths()))
suppressPackageStartupMessages(library(drmTMB))
stopifnot(as.character(utils::packageVersion("drmTMB")) == "0.8.1")
if (requireNamespace("TMB", quietly = TRUE)) TMB::openmp(1L)

DRMTMB_COMMIT <- "6fc0910ede9dff8312bd1bd0cd9ea5dd71d23c94"
ROOT <- "test/fixtures/zi_re_parity"

write_fitted <- function(route, fit, expected_loglik) {
  ll <- as.numeric(logLik(fit))
  if (abs(ll - expected_loglik) > 1e-4) {
    stop(sprintf("%s: logLik %.12f vs fixture %.12f", route, ll, expected_loglik))
  }
  ddir <- file.path(ROOT, route)
  d <- read.csv(file.path(ddir, "data.csv"), stringsAsFactors = FALSE)
  d$g <- factor(d$g)
  pop <- as.numeric(predict(fit, newdata = d, type = "response"))
  out <- data.frame(row = seq_len(nrow(d)), cond = as.numeric(fitted(fit)), pop = pop)
  write.csv(out, file.path(ddir, "fitted_r.csv"), row.names = FALSE)
  prov <- file.path(ddir, "fitted_r.provenance.toml")
  writeLines(c(
    sprintf("drmTMB_version = \"0.8.1\""),
    sprintf("drmTMB_commit = \"%s\"", DRMTMB_COMMIT),
    sprintf("R_version = \"%s\"", as.character(getRversion())),
    sprintf("loglik = %.16f", ll),
    "note = \"fitted() cond includes random-effect modes; pop is predict(type=response)\""
  ), prov)
  cat(sprintf("%s  rows %d  logLik %.10f  max|cond-pop| %.4f\n",
              route, nrow(out), ll, max(abs(out$cond - out$pop))))
}

want <- function(name) {
  routes <- Sys.getenv("DRM_FITTED_ROUTES", "hnb_g,hnb_sx_hx")
  name %in% strsplit(routes, ",", fixed = TRUE)[[1]]
}

if (want("zip_g")) {
  d <- read.csv(file.path(ROOT, "zip_g", "data.csv"), stringsAsFactors = FALSE)
  d$g <- factor(d$g)
  fit <- drmTMB(bf(y ~ x + (1 | g), zi ~ 1), family = stats::poisson(), data = d)
  write_fitted("zip_g", fit, -422.95270749241746)
}

if (want("hnb_g")) {
  d <- read.csv(file.path(ROOT, "hnb_g", "data.csv"), stringsAsFactors = FALSE)
  d$g <- factor(d$g)
  fit <- drmTMB(bf(y ~ x + (1 | g), sigma ~ 1, hu ~ 1), family = truncated_nbinom2(), data = d)
  write_fitted("hnb_g", fit, -515.12944333659539)
}

if (want("hnb_sx_hx")) {
  d <- read.csv(file.path(ROOT, "hnb_sx_hx", "data.csv"), stringsAsFactors = FALSE)
  d$g <- factor(d$g)
  fit <- drmTMB(bf(y ~ x + (1 | g), sigma ~ x, hu ~ x), family = truncated_nbinom2(), data = d)
  write_fitted("hnb_sx_hx", fit, -497.66997998300627)
}
