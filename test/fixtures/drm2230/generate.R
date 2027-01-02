# Reference values for test_drm2230_{zeroonebeta,gamma}_correlated_slope*.jl.
# Needs drmTMB with itchyshin/drmTMB#2230 (merge a16ca173). Usage:
#   Rscript generate.R <library with that drmTMB> <output directory>
# Only generated numbers are committed, never drmTMB source.
args <- commandArgs(trailingOnly = TRUE)
library(drmTMB, lib.loc = args[[1L]])
out <- args[[2L]]
num <- function(x) formatC(x, digits = 17, format = "g")

# Same data-generating design as drmTMB's own correlated-slope tests: 0.45 is the
# true group correlation, `w` a group-level +/-1 predictor of the slope SD.
make_data <- function(name, n_group, n_each, rho = 0.45, seed = 20261228L) {
  set.seed(seed)
  g <- rep(seq_len(n_group), each = n_each)
  x <- rep(seq(-1.3, 1.3, length.out = n_each), times = n_group)
  w <- sample(rep(c(-1, 1), length.out = n_group))
  z0 <- rnorm(n_group); z1 <- rnorm(n_group)
  sd1 <- exp(log(0.45) + 0.4 * w)
  eta <- 0.15 + 0.5 * x + 0.4 * z0[g] +
    (sd1 * (rho * z0 + sqrt(1 - rho^2) * z1))[g] * x
  n <- length(g)
  if (name == "gamma") {
    y <- rgamma(n, shape = 1 / 0.4^2, scale = exp(eta) * 0.4^2)
  } else {
    mu <- plogis(eta); phi <- 16
    y <- rbeta(n, mu * phi, (1 - mu) * phi)
    edge <- runif(n) < 0.12
    y[edge] <- as.numeric(runif(sum(edge)) < 0.4)
  }
  data.frame(y = y, x = x, w = w[g], id = factor(g))
}
family_of <- function(name) if (name == "gamma") stats::Gamma(link = "log") else zero_one_beta()
fml <- function(kind) {
  s0 <- quote(sd(id, dpar = "mu", coef = "(Intercept)"))
  s1 <- quote(sd(id, dpar = "mu", coef = "x"))
  parts <- list(quote(bf), quote(y ~ x + (1 + x | id)), quote(sigma ~ 1))
  if (kind == "both") parts <- c(parts, call("~", s0, quote(w)))
  if (kind %in% c("both", "slope")) parts <- c(parts, call("~", s1, quote(w)))
  eval(as.call(parts))
}
rows <- list()
add <- function(id, quantity, index, value) {
  rows[[length(rows) + 1L]] <<- data.frame(case = id, quantity, index, value = num(value))
}
for (name in c("gamma", "zero_one_beta")) {
  for (size in c("small", "large")) {
    dat <- if (size == "small") make_data(name, 8L, 7L) else make_data(name, 90L, 30L)
    write.csv(transform(dat, y = num(y), x = num(x)),
              file.path(out, paste0(name, "_", size, ".csv")), row.names = FALSE, quote = FALSE)
    for (kind in c("plain", "slope", "both")) {
      id <- paste(name, size, kind, sep = "-")
      fit <- drmTMB(fml(kind), family = family_of(name), data = dat,
                    control = drm_control(se = FALSE))
      obj <- fit$obj
      obj$env$inner.control <- modifyList(as.list(obj$env$inner.control),
                                          list(tol10 = 0, grad.tol = 1e-12))
      put <- function(tag, par) {
        for (nm in unique(names(par))) {
          v <- par[names(par) == nm]
          for (k in seq_along(v)) add(id, paste0(tag, ":", nm), k, v[[k]])
        }
      }
      opt <- fit$opt$par
      put("opt", opt)
      add(id, "opt:nll", 1L, as.numeric(obj$fn(opt)))
      add(id, "opt:logLik", 1L, as.numeric(logLik(fit)))
      add(id, "opt:converged", 1L, as.numeric(is_converged(fit)))
      rep <- obj$report(obj$env$last.par)
      add(id, "opt:eta_cor_mu", 1L, rep$eta_cor_mu)
      add(id, "opt:rho_mu_re", 1L, rep$rho_mu_re)
      # A common point away from the optimum, with a clearly non-zero correlation.
      off <- opt; off[] <- opt + 0.1 * (-1)^seq_along(opt); off[names(off) == "eta_cor_mu"] <- 0.7
      # An intercept or slope SD without a formula keeps its own `log_sd_mu`.
      off[names(off) == "log_sd_mu"] <- log(0.5); off[names(off) == "beta_sd_mu"] <- c(-0.7, 0.3, -0.5, 0.2)[seq_len(sum(names(off) == "beta_sd_mu"))]
      put("off", off)
      add(id, "off:nll", 1L, as.numeric(obj$fn(off)))
      if (size == "small") {
        full <- obj$env$last.par
        set.seed(4)
        full[names(full) == "u_mu"] <- rnorm(sum(names(full) == "u_mu"), sd = 0.4)
        u <- full[names(full) == "u_mu"]
        for (k in seq_along(u)) add(id, "joint:u_mu", k, u[[k]])
        add(id, "joint:nll", 1L, as.numeric(obj$env$f(full)))
      }
      cat(id, "logLik", num(as.numeric(logLik(fit))), "rho", num(rep$rho_mu_re), "conv", is_converged(fit), "\n")
      print(names(opt))
    }
  }
}
write.csv(do.call(rbind, rows), file.path(out, "r_reference.csv"), row.names = FALSE, quote = FALSE)
