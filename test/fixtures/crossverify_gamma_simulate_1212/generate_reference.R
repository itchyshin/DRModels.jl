# Generate the synthetic input and native drmTMB simulation reference.
# Usage: R_LIBS_USER=/path/to/private/library Rscript --vanilla generate_reference.R /path/to/output
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, nzchar(Sys.getenv("R_LIBS_USER")), dir.exists(args[1L]))
suppressPackageStartupMessages(library(drmTMB, lib.loc = Sys.getenv("R_LIBS_USER")))
provenance <- drm_provenance()
stopifnot(
  identical(as.character(utils::packageVersion("drmTMB")), "0.9.0"),
  identical(provenance$git_sha, "8d950ba76517d6edf189fdf96404626fcf546e21"),
  identical(provenance$git_dirty, FALSE)
)

RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(121201L)
d <- expand.grid(replicate = 1:2, x = c(-1, 1), z = c(-1, 1), g = sprintf("g%02d", 1:40))
b <- stats::rnorm(40, sd = 0.5)
mu <- exp(0.25 + 0.20 * d$x + b[match(d$g, unique(d$g))])
cv <- exp(-0.82 + 0.30 * d$z)
d$y <- stats::rgamma(nrow(d), shape = 1 / cv^2, scale = mu * cv^2)
data_path <- file.path(args[1L], "data.csv")
utils::write.table(d[c("y", "x", "z", "g")], data_path, row.names = FALSE, sep = ",", quote = FALSE)
d <- utils::read.csv(data_path)
fit <- drmTMB(bf(y ~ x + (1 | g), sigma ~ z), family = stats::Gamma(link = "log"), data = d)
info <- convergence_info(fit)
stopifnot(info$converged)
loglik <- as.numeric(stats::logLik(fit))
gradient <- max(abs(fit$obj$gr(fit$opt$par)))
stopifnot(stats::nobs(fit) == nrow(d), is.finite(loglik), is.finite(gradient))
tau <- exp(unname(fit$opt$par[["log_sd_mu"]]))
stopifnot(is.finite(tau), tau > 0)
v <- tau^2
beta <- stats::coef(fit)
draw_count <- 1200L
# The default re.form = NA draws a new shared effect in each group and replicate.
draws <- as.matrix(stats::simulate(fit, nsim = draw_count, seed = 121202L))
stopifnot(identical(dim(draws), c(nrow(d), draw_count)), all(is.finite(draws)), all(draws > 0))

number <- function(key, value) sprintf("%s = %.17g", key, value)
out <- c(
  sprintf('drmtmb_version = "%s"', utils::packageVersion("drmTMB")),
  sprintf('drmtmb_git_sha = "%s"', provenance$git_sha),
  sprintf('r_version = "%s"', getRversion()),
  number("nobs", nrow(d)),
  number("loglik", loglik),
  number("max_gradient", gradient),
  number("group_sd", tau),
  number("draw_count", draw_count)
)
strata <- unique(d[c("x", "z")])
for (i in seq_len(nrow(strata))) {
  x <- strata$x[i]
  z <- strata$z[i]
  idx <- which(d$x == x & d$z == z)
  first <- idx[seq(1L, length(idx), by = 2L)]
  second <- idx[seq(2L, length(idx), by = 2L)]
  stopifnot(all(d$g[first] == d$g[second]), !anyDuplicated(d$g[first]))
  m <- exp(beta$mu[["(Intercept)"]] + beta$mu[["x"]] * x)
  cv <- exp(beta$sigma[["(Intercept)"]] + beta$sigma[["z"]] * z)
  expected <- c(
    mean = m * exp(v / 2),
    variance = m^2 * exp(v) * (expm1(v) + cv^2 * exp(v)),
    covariance = m^2 * exp(v) * expm1(v)
  )
  empirical <- c(
    mean = mean(draws[idx, ]),
    variance = mean(apply(draws[idx, ], 1L, stats::var)),
    covariance = mean(vapply(seq_along(first), function(j) {
      stats::cov(draws[first[j], ], draws[second[j], ])
    }, numeric(1L)))
  )
  stopifnot(all(abs(empirical / expected - 1) <= 0.15))
  out <- c(out, "", "[[strata]]", number("x", x), number("z", z),
    number(names(expected), expected),
    number(paste0("sim_", names(empirical)), empirical))
}
writeLines(out, file.path(args[1L], "reference.toml"))
cat("drmTMB namespace:", getNamespaceInfo(asNamespace("drmTMB"), "path"), "\n")
cat("drmTMB DLL:", getLoadedDLLs()[["drmTMB"]][["path"]], "\n")
cat(sprintf("R convergence: %s, n=%d, logLik=%.17g, max|gradient|=%.17g\n",
  info$convergence_status, nrow(d), loglik, gradient))
