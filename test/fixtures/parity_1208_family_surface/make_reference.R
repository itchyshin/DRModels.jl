# Reference for test/test_parity_ft_family_parameter_surface_1208.jl
# (scorecard rows ft_family and ft_plot_parameter_surface, both EXISTS_ONLY).
#
# Simulates one small dataset with a fixed seed (data.csv, n = 150), fits
# drmTMB models on it, and writes
#   data.csv       the shared dataset (both languages read this file)
#   grid.csv       the covariate grid used for predict_parameters / the plot
#   reference.csv  block,key,value  (numbers at 17 significant digits)
# Generated outputs only; no drmTMB source is copied.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript make_reference.R [outdir]        # run from this directory
#
# drmTMB is loaded after data.csv is written, so its dyn.load cannot move the
# RNG stream. Internal drmTMB helpers are called as drmTMB:::name; they are the
# same code the public predict_parameters() / predict() use (see PROVENANCE).
args <- commandArgs(TRUE)
out <- if (length(args)) args[1] else "."
dir.create(out, showWarnings = FALSE, recursive = TRUE)
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")

# ---- data ---------------------------------------------------------------
set.seed(20261208)
n <- 150
x <- rnorm(n); z <- rnorm(n); f <- sample(c("a", "b"), n, TRUE)
eta <- 0.3 + 0.5 * x + 0.3 * (f == "b")
d0 <- data.frame(x, z, f, y = rnorm(n, eta, exp(-0.3 + 0.3 * z)))
d0$ypo <- rpois(n, exp(0.5 + 0.4 * x))
d0$ybin <- rbinom(n, 1, plogis(-0.2 + 0.6 * x))
d0$ygam <- rgamma(n, shape = 4, scale = exp(0.5 + 0.3 * x) / 4)
pb <- plogis(0.2 + 0.5 * x)
d0$ybeta <- pmin(pmax(rbeta(n, pb * 8, (1 - pb) * 8), 1e-4), 1 - 1e-4)
d0$ynb <- rnbinom(n, mu = exp(0.5 + 0.4 * x), size = 2)
d0$yst <- eta + exp(-0.4) * rt(n, 4)
d0$yln <- exp(0.3 * eta + 0.3 + exp(-1) * rnorm(n))
write.csv(d0, file.path(out, "data.csv"), row.names = FALSE, quote = FALSE)
d <- read.csv(file.path(out, "data.csv"), stringsAsFactors = FALSE)

grid <- data.frame(x = seq(-2, 2, by = 0.5))
grid$z <- 0.25 * grid$x
grid$f <- "b"
write.csv(grid, file.path(out, "grid.csv"), row.names = FALSE, quote = FALSE)
grid <- read.csv(file.path(out, "grid.csv"), stringsAsFactors = FALSE)

# drmTMB main source tree (commit in PROVENANCE); edit the path for another machine.
suppressPackageStartupMessages(devtools::load_all("~/rows-drm-1208b/drmr-main", quiet = TRUE))
TMB::openmp(1)

rows <- list()
add <- function(block, key, value) {
  rows[[length(rows) + 1L]] <<- data.frame(
    block = block, key = key, value = value, stringsAsFactors = FALSE)
}
fmt <- function(v) sprintf("%.17g", v)

# ---- ft_family ----------------------------------------------------------
fits <- list(
  gaussian  = drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d),
  poisson   = drmTMB(bf(ypo ~ x + f), family = poisson(), data = d),
  binomial  = drmTMB(bf(ybin ~ x + f), family = binomial(), data = d),
  gamma     = drmTMB(bf(ygam ~ x + f, sigma ~ z), family = Gamma(link = "log"), data = d),
  beta      = drmTMB(bf(ybeta ~ x + f, sigma ~ z), family = beta_family(), data = d),
  nbinom2   = drmTMB(bf(ynb ~ x + f, sigma ~ z), family = nbinom2(), data = d),
  student   = drmTMB(bf(yst ~ x + f, sigma ~ z, nu ~ 1), family = student(), data = d),
  lognormal = drmTMB(bf(yln ~ x + f, sigma ~ z), family = lognormal(), data = d)
)
eta_grid <- c(-6, -3, -1.5, -0.5, 0, 0.25, 1, 2.5, 4, 6)
close12 <- function(a, b) all(abs(a - b) <= 1e-12 * pmax(1, abs(a), abs(b)))

# linkfun / linkinv / mu.eta by link name. identity, log, logit come from
# stats::make.link; logm2 and logit12 are drmTMB's own links (R/methods.R
# drm_inverse_link) with the closed forms written out here.
link_funs <- function(link) {
  if (link %in% c("identity", "log", "logit")) {
    m <- stats::make.link(link)
    return(list(linkfun = m$linkfun, linkinv = m$linkinv, mu.eta = m$mu.eta))
  }
  if (link == "logm2") {
    return(list(linkfun = function(mu) log(mu - 2), linkinv = function(e) 2 + exp(e),
                mu.eta = function(e) exp(e)))
  }
  stop("unmapped link ", link)
}

for (nm in names(fits)) {
  fit <- fits[[nm]]
  fam <- fit$family
  add(nm, "family:name", fam$family)
  add(nm, "family:class", class(fam)[1L])
  dpars <- names(fit$coefficients)
  for (dp in dpars) {
    link <- drmTMB:::drm_dpar_link(fit, dp)
    add(nm, paste0("link:", dp), link)
    # the family object's own link string, where it carries one, must agree
    own <- if (!is.null(fam$links)) unname(fam$links[dp]) else if (dp == "mu") fam$link else NA
    if (!is.na(own) && !identical(as.character(own), link)) {
      stop("family object link ", own, " != drm_dpar_link ", link, " for ", nm, ":", dp)
    }
    lf <- link_funs(link)
    mu <- drmTMB:::drm_inverse_link(fit, dp, eta_grid)
    de <- drmTMB:::predict_parameters_inverse_link_derivative(fit, dp, eta_grid)
    # R's two accessors must match the closed forms before they are pinned
    stopifnot(close12(mu, lf$linkinv(eta_grid)), close12(de, lf$mu.eta(eta_grid)))
    if (dp == "mu" && inherits(fam, "family")) {   # stats family: its own functions
      stopifnot(close12(mu, fam$linkinv(eta_grid)), close12(de, fam$mu.eta(eta_grid)),
                close12(fam$linkfun(mu), lf$linkfun(mu)))
    }
    lfv <- lf$linkfun(mu)
    for (k in seq_along(eta_grid)) {
      add(nm, sprintf("eta:%s:%d", dp, k), fmt(eta_grid[k]))
      add(nm, sprintf("linkinv:%s:%d", dp, k), fmt(mu[k]))
      add(nm, sprintf("mu.eta:%s:%d", dp, k), fmt(de[k]))
      add(nm, sprintf("linkfun:%s:%d", dp, k), fmt(lfv[k]))
    }
  }
}

# ---- ft_plot_parameter_surface, part 1: the predicted-parameter table ----
fitg <- fits$gaussian
pp <- list()
for (type in c("response", "link")) {
  pp[[type]] <- predict_parameters(fitg, newdata = grid, type = type, conf.int = TRUE)
}
stopifnot(all(unlist(lapply(pp, function(p) p$conf.status)) == "wald"))
for (type in names(pp)) {
  p <- pp[[type]]
  for (dp in c("mu", "sigma")) {
    s <- p[p$dpar == dp, ]
    stopifnot(nrow(s) == nrow(grid))
    for (col in c("estimate", "std.error", "conf.low", "conf.high")) {
      for (k in seq_len(nrow(s))) {
        add("pp", sprintf("%s:%s:%s:%d", type, dp, col, k), fmt(s[[col]][k]))
      }
    }
  }
}
# the data layer of the returned ggplot: x and y of the line layer per panel
# (PANEL 1 = mu, 2 = sigma, the facet order of the dpar column), ribbon limits
pl <- plot_parameter_surface(pp$response, x = "x")
stopifnot(inherits(pl, "ggplot"))
ld_line <- ggplot2::layer_data(pl, 2L)
ld_rib <- ggplot2::layer_data(pl, 1L)
stopifnot(all(c("x", "y", "PANEL") %in% names(ld_line)), all(c("ymin", "ymax") %in% names(ld_rib)))
for (pn in 1:2) {
  dp <- c("mu", "sigma")[pn]
  a <- ld_line[ld_line$PANEL == pn, ]; b <- ld_rib[ld_rib$PANEL == pn, ]
  stopifnot(nrow(a) == nrow(grid), nrow(b) == nrow(grid))
  for (k in seq_len(nrow(grid))) {
    add("plot", sprintf("%s:x:%d", dp, k), fmt(a$x[k]))
    add("plot", sprintf("%s:y:%d", dp, k), fmt(a$y[k]))
    add("plot", sprintf("%s:ymin:%d", dp, k), fmt(b$ymin[k]))
    add("plot", sprintf("%s:ymax:%d", dp, k), fmt(b$ymax[k]))
  }
}
# p$data (the table the plot was built from) must equal the prediction table
stopifnot(identical(as.numeric(pl$data$estimate), as.numeric(pp$response$estimate)))

# ---- ft_plot_parameter_surface, part 2: the objective ---------------------
# Two-parameter Gaussian model y ~ 1, sigma ~ 1 (theta = c(mu, log sigma) in
# both packages). objective_at() is drmTMB's documented accessor for the
# negative log-likelihood at a supplied point.
fit2 <- drmTMB(bf(y ~ 1, sigma ~ 1), family = gaussian(), data = d)
b <- fit2$coefficients
th <- c(unname(b$mu[["(Intercept)"]]), unname(b$sigma[["(Intercept)"]]))
se2 <- sqrt(diag(vcov(fit2)))
stopifnot(length(th) == 2L, length(se2) == 2L)
nll_at <- function(m, ls) objective_at(fit2, at = list("fixef:mu:(Intercept)" = m,
                                                       "fixef:sigma:(Intercept)" = ls))
add("surf", "loglik_hat", fmt(as.numeric(logLik(fit2))))
add("surf", "nll_at_hat", fmt(nll_at(th[1], th[2])))
add("surf", "theta_hat:1", fmt(th[1])); add("surf", "theta_hat:2", fmt(th[2]))
add("surf", "se:1", fmt(se2[1])); add("surf", "se:2", fmt(se2[2]))
# (a) explicit grid, same absolute points in both languages
ex_mu <- c(-0.2, 0.2, 0.6); ex_ls <- c(-0.6, -0.2, 0.2)
add("surf", "explicit:mu", paste(fmt(ex_mu), collapse = ";"))
add("surf", "explicit:logsigma", paste(fmt(ex_ls), collapse = ";"))
for (i in 1:3) for (j in 1:3) {
  add("surf", sprintf("explicit:loglik:%d:%d", i, j), fmt(-nll_at(ex_mu[i], ex_ls[j])))
}
# (b) the grid parameter_surface() draws: theta_hat +/- span * se, npoints = 5,
# span = 3; deviance 2 * (nll - nll_hat)
gx <- seq(th[1] - 3 * se2[1], th[1] + 3 * se2[1], length.out = 5)
gy <- seq(th[2] - 3 * se2[2], th[2] + 3 * se2[2], length.out = 5)
nll_hat <- nll_at(th[1], th[2])
for (i in 1:5) {
  add("surf", sprintf("grid:x:%d", i), fmt(gx[i])); add("surf", sprintf("grid:y:%d", i), fmt(gy[i]))
  for (j in 1:5) add("surf", sprintf("grid:dev:%d:%d", i, j), fmt(2 * (nll_at(gx[i], gy[j]) - nll_hat)))
}

ref <- do.call(rbind, rows)
write.table(ref, file.path(out, "reference.csv"), sep = ",", row.names = FALSE,
            quote = FALSE, col.names = TRUE)
cat("drmTMB", as.character(packageVersion("drmTMB")), "\n")
cat("TMB", as.character(packageVersion("TMB")), "ggplot2", as.character(packageVersion("ggplot2")), "\n")
cat(R.version.string, "\n")
cat("pdHess", paste(names(fits), vapply(fits, function(f) isTRUE(f$sdr$pdHess), logical(1)), collapse = " "), "\n")
cat("rows", nrow(ref), "\n")
