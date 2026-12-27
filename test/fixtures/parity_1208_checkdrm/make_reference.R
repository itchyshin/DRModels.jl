# Reference for test/test_parity_ft_check_drm_convergence_info_1208.jl.
#
# Regenerates the scorecard main dataset (docs/dev-log/parity-scorecard/gen_data.R,
# seed 20261203; columns y, x, z, f, g of main.csv) and a small boundary dataset
# (seed 1, no group effect), fits Gaussian models with drmTMB, and writes
# data.csv, data_boundary.csv and reference.csv (R numbers at 17 significant
# digits, plus labels and flags). Generated outputs only; no drmTMB source copied.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export DRMTMB_PATH=/path/to/drmTMB   # optional; default: library(drmTMB)
#   Rscript make_reference.R
#
# Run from this directory. library(ape) loads before set.seed, as in gen_data.R.
args <- commandArgs(TRUE)
out <- if (length(args)) args[1] else "."
dir.create(out, showWarnings = FALSE, recursive = TRUE)
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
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
main <- data.frame(y = yg, x, z, f, g, stringsAsFactors = FALSE)
write.csv(main, file.path(out, "data.csv"), row.names = FALSE, quote = FALSE)

# ---- boundary data: no group effect, so the (1 | g) SD collapses to 0 --------
set.seed(1)
nb <- 100; Gb <- 20
gb <- sample(sprintf("g%02d", 1:Gb), nb, TRUE)
xb <- rnorm(nb)
yb <- 0.3 + 0.5 * xb + rnorm(nb, 0, 1)
write.csv(data.frame(y = yb, x = xb, g = gb), file.path(out, "data_boundary.csv"),
          row.names = FALSE, quote = FALSE)

d <- read.csv(file.path(out, "data.csv"), stringsAsFactors = TRUE)
db <- read.csv(file.path(out, "data_boundary.csv"), stringsAsFactors = TRUE)

dp <- Sys.getenv("DRMTMB_PATH", "")
if (nzchar(dp)) {
  suppressMessages(devtools::load_all(dp, quiet = TRUE))
} else {
  suppressPackageStartupMessages(library(drmTMB))
}
TMB::openmp(1)

fits <- list(
  main = drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d),
  ri = drmTMB(bf(y ~ x + (1 | g), sigma ~ 1), family = gaussian(), data = d),
  bnd = drmTMB(bf(y ~ x + (1 | g), sigma ~ 1), family = gaussian(), data = db)
)

rows <- list()
add <- function(model, key, value) {
  rows[[length(rows) + 1L]] <<- data.frame(model = model, key = key,
    value = as.character(value), stringsAsFactors = FALSE)
}
fmt <- function(x) sprintf("%.17g", x)
lg <- function(x) if (isTRUE(x)) "TRUE" else "FALSE"

# check_drm rows that have a Julia counterpart (status labels, exact).
checks_pinned <- c("optimizer_convergence", "convergence_status", "finite_objective",
                   "fixed_gradient", "sdreport_status", "hessian_positive_definite",
                   "standard_errors_finite", "dropped_rows", "positive_scale")
checks_re <- c("random_effect_sd_boundary")

for (nm in names(fits)) {
  fit <- fits[[nm]]
  ck <- check_drm(fit)
  ci <- convergence_info(fit)
  add(nm, "check_drm:ok", lg(attr(ck, "ok")))     # the flag is attr(ck, "ok"), not ck$ok
  st <- function(chk) ck$status[ck$check == chk]
  for (chk in checks_pinned) add(nm, paste0("check_drm:status:", chk), st(chk))
  if ("random_effect_sd_boundary" %in% ck$check) {
    add(nm, "check_drm:status:random_effect_sd_boundary", st("random_effect_sd_boundary"))
  }
  add(nm, "check_drm:value:convergence_status", ck$value[ck$check == "convergence_status"])
  add(nm, "check_drm:value:optimizer_convergence", ck$value[ck$check == "optimizer_convergence"])
  add(nm, "convergence_info:converged", lg(ci$converged))
  add(nm, "convergence_info:status", ci$convergence_status)
  add(nm, "convergence_info:pd_hessian", lg(ci$pd_hessian))
  add(nm, "convergence_info:optimizer_code", ci$optimizer_code)
  add(nm, "convergence_info:n_boundary_params", nrow(ci$boundary_params))
  add(nm, "convergence_info:max_gradient_below_1e-3", lg(ci$max_gradient <= 1e-3))
  add(nm, "is_converged", lg(is_converged(fit)))
  add(nm, "loglik", fmt(as.numeric(logLik(fit))))
  add(nm, "nobs", nobs(fit))
  # parameter count: from the observations_per_parameter check value
  npar <- as.integer(sub(".*n_par=([0-9]+).*", "\\1", ck$value[ck$check == "observations_per_parameter"]))
  add(nm, "n_par", npar)
  # Hessian-scale quantities from sdr$cov.fixed (the matrix check_drm reports on).
  V <- fit$sdr$cov.fixed
  stopifnot(nrow(V) == npar)
  H <- solve(V)
  evH <- eigen((H + t(H)) / 2, symmetric = TRUE, only.values = TRUE)$values
  add(nm, "hess_min_eig", fmt(min(evH)))
  add(nm, "hess_cond", fmt(max(evH) / min(evH)))
  se <- sqrt(diag(V))
  add(nm, "se_max", fmt(max(se)))
  add(nm, "se_min", fmt(min(se)))
  # Cross-check the numbers above against the rounded text check_drm prints.
  cv <- ck$value[ck$check == "hessian_conditioning"]
  cond_txt <- as.numeric(sub(".*cond=([0-9.e+-]+).*", "\\1", sub("\\.$", "", cv)))
  stopifnot(abs(cond_txt / (max(evH) / min(evH)) - 1) < 2e-3 || nm == "bnd")
}

ref <- do.call(rbind, rows)
write.table(ref, file.path(out, "reference.csv"), sep = ",",
            row.names = FALSE, quote = FALSE, col.names = TRUE)

cat("drmTMB", as.character(packageVersion("drmTMB")), "\n")
cat("TMB", as.character(packageVersion("TMB")), "\n")
cat("R", paste(R.version$major, R.version$minor, sep = "."), R.version.string, "\n")
cat("pdHess", paste(vapply(fits, function(f) isTRUE(f$sdr$pdHess), logical(1)), collapse = " "), "\n")
cat("wrote", file.path(out, "data.csv"), file.path(out, "data_boundary.csv"),
    file.path(out, "reference.csv"), "\n")
