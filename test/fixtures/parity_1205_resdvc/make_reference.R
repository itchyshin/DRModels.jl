# Reference for test/test_parity_jo_re_sd_vc_est_method_1205.jl.
#
# Regenerates the scorecard main dataset (docs/dev-log/parity-scorecard/gen_data.R
# on claude/parity-scorecard-1202, seed 20261203) and fits three Gaussian models
# with drmTMB. Writes data.csv (columns y, x, f, g of that main.csv) and
# reference.csv (numeric pins plus ML/REML labels). Generated outputs only;
# no drmTMB source is copied.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript make_reference.R
#
# Run from this directory. library(ape) is loaded before set.seed because the
# scorecard generator does the same (ape itself is not used for main.csv).
args <- commandArgs(TRUE)
out <- if (length(args)) args[1] else "."
dir.create(out, showWarnings = FALSE, recursive = TRUE)

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
# ape is loaded before set.seed, matching gen_data.R. drmTMB is loaded only
# after data.csv is written, so its dyn.load cannot move the RNG stream.
suppressPackageStartupMessages(library(ape))

# ---- main block of gen_data.R, verbatim up to the columns this fixture uses --
set.seed(20261203)
n <- 300; G <- 25; H <- 8
g <- sample(sprintf("g%02d", 1:G), n, TRUE); h <- sample(sprintf("h%d", 1:H), n, TRUE)
x <- rnorm(n); z <- rnorm(n); f <- sample(c("a", "b"), n, TRUE)
ug <- setNames(rnorm(G, 0, .5), sprintf("g%02d", 1:G)); uh <- setNames(rnorm(H, 0, .3), sprintf("h%d", 1:H))
re <- ug[g] + uh[h]; fb <- as.numeric(f == "b")
eta <- 0.3 + 0.5 * x + 0.3 * fb + re
yg <- rnorm(n, eta, exp(-0.3 + 0.3 * z))
main <- data.frame(y = yg, x, f, g, stringsAsFactors = FALSE)
# Same writer as gen_data.R (write.csv default digits) so the committed rows
# are the scorecard's main.csv columns, not a higher-precision resimulation.
write.csv(main, file.path(out, "data.csv"), row.names = FALSE, quote = FALSE)
d <- read.csv(file.path(out, "data.csv"), stringsAsFactors = FALSE)

suppressPackageStartupMessages(library(drmTMB))
TMB::openmp(1)

fit_one <- function(formula_mu, reml) {
  drmTMB(bf(formula_mu, sigma ~ 1), family = gaussian(), data = d, REML = reml)
}

fits <- list(
  int_ml = fit_one(y ~ x + f + (1 | g), FALSE),
  int_reml = fit_one(y ~ x + f + (1 | g), TRUE),
  slope_ml = fit_one(y ~ x + (1 + x | g), FALSE)
)

# Slope on this seed is an interior variance component: both SDs well above 0
# and the correlation well inside (-1, 1). Recorded so a later regeneration
# that lands on a boundary is obvious.
slope_sd <- fits$slope_ml$sdpars$mu
slope_cor <- unname(fits$slope_ml$corpars$mu[[1L]])
if (any(slope_sd < 1e-3) || abs(slope_cor) > 0.98) {
  stop("slope model is on a variance boundary; switch to slope.csv before pinning")
}

rows <- list()
add <- function(model, key, value) {
  rows[[length(rows) + 1L]] <<- data.frame(
    model = model, key = key, value = value, stringsAsFactors = FALSE
  )
}
fmt <- function(x) sprintf("%.17g", x)

add_labels <- function(model, fit) {
  add(model, "label:estimator", fit$estimator)
  add(model, "label:REML", if (isTRUE(fit$REML)) "TRUE" else "FALSE")
}
add_fe <- function(model, fit) {
  mu <- fit$coefficients$mu
  # drmTMB names the treatment contrast of character f "fb"; Julia's
  # StatsModels name for the same column is "f: b". Same number, both names.
  jl_mu <- names(mu)
  jl_mu[jl_mu == "fb"] <- "f: b"
  for (i in seq_along(mu)) {
    add(model, paste0("coef:mu:", jl_mu[[i]]), fmt(unname(mu[[i]])))
  }
  sg <- fit$coefficients$sigma
  for (i in seq_along(sg)) {
    add(model, paste0("coef:sigma:", names(sg)[[i]]), fmt(unname(sg[[i]])))
  }
}
add_vc_scalar <- function(model, fit) {
  sd <- unname(fit$sdpars$mu[["(1 | g)"]])
  sm <- summary(fit)$parameters
  sm_sd <- sm[sm$parm == "sd:mu:(1 | g)", "estimate"]
  if (!isTRUE(all.equal(sd, sm_sd, tolerance = 1e-12))) {
    stop("sdpars and summary(fit)$parameters disagree for (1 | g)")
  }
  add(model, "sd:g", fmt(sd))
  add(model, "vc:g:1:1", fmt(sd^2))
}
add_vc_slope <- function(model, fit) {
  sd <- fit$sdpars$mu
  s1 <- unname(sd[["(1 + x | g):(Intercept)"]])
  s2 <- unname(sd[["(1 + x | g):x"]])
  rho <- unname(fit$corpars$mu[["cor((Intercept),x | g)"]])
  sm <- summary(fit)$parameters
  sm_s1 <- sm[sm$parm == "sd:mu:(1 + x | g):(Intercept)", "estimate"]
  sm_s2 <- sm[sm$parm == "sd:mu:(1 + x | g):x", "estimate"]
  sm_rho <- sm[sm$parm == "cor:mu:cor((Intercept),x | g)", "estimate"]
  if (!isTRUE(all.equal(c(s1, s2, rho), c(sm_s1, sm_s2, sm_rho), tolerance = 1e-12))) {
    stop("sdpars/corpars and summary(fit)$parameters disagree for (1 + x | g)")
  }
  add(model, "sd:g_intercept", fmt(s1))
  add(model, "sd:g_slope", fmt(s2))
  add(model, "cor:g", fmt(rho))
  add(model, "vc:g:1:1", fmt(s1^2))
  add(model, "vc:g:1:2", fmt(rho * s1 * s2))
  add(model, "vc:g:2:1", fmt(rho * s1 * s2))
  add(model, "vc:g:2:2", fmt(s2^2))
}

add_labels("int_ml", fits$int_ml)
add("int_ml", "loglik", fmt(as.numeric(logLik(fits$int_ml))))
add_fe("int_ml", fits$int_ml)
add_vc_scalar("int_ml", fits$int_ml)

add_labels("int_reml", fits$int_reml)
add("int_reml", "loglik", fmt(as.numeric(logLik(fits$int_reml))))
add_fe("int_reml", fits$int_reml)

add("slope_ml", "loglik", fmt(as.numeric(logLik(fits$slope_ml))))
add_vc_slope("slope_ml", fits$slope_ml)

ref <- do.call(rbind, rows)
write.table(ref, file.path(out, "reference.csv"), sep = ",",
            row.names = FALSE, quote = FALSE, col.names = TRUE)

cat("drmTMB", as.character(packageVersion("drmTMB")), "\n")
cat("TMB", as.character(packageVersion("TMB")), "\n")
cat("R", paste(R.version$major, R.version$minor, sep = "."), R.version.string, "\n")
cat("slope sd", paste(fmt(slope_sd), collapse = " "), "cor", fmt(slope_cor), "\n")
cat("pdHess", paste(vapply(fits, function(f) isTRUE(f$sdr$pdHess), logical(1)), collapse = " "), "\n")
cat("wrote", file.path(out, "data.csv"), file.path(out, "reference.csv"), "\n")
