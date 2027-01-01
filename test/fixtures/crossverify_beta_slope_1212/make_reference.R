# Regenerate from a clean drmTMB main installation in R_LIBS_USER.
# Run Rscript --vanilla make_reference.R <output-directory>.
lib <- Sys.getenv("R_LIBS_USER")
stopifnot(nzchar(lib))
suppressPackageStartupMessages(library(drmTMB, lib.loc = lib))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, as.character(packageVersion("drmTMB")) == "0.9.0")
build <- drm_provenance()
stopifnot(identical(build$git_sha, "8d950ba76517d6edf189fdf96404626fcf546e21"),
          identical(build$git_dirty, FALSE))
out <- args[[1]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)

set.seed(2026121203)
ng <- 32L
per_group <- 18L
n <- ng * per_group
g <- rep(sprintf("g%02d", seq_len(ng)), each = per_group)
x <- rep(seq(-1.4, 1.4, length.out = per_group), ng)
z <- runif(n, -1.3, 1.3)
u <- rep(rnorm(ng, sd = 0.65), each = per_group)
mu <- plogis(0.25 + (0.6 + u) * x)
phi <- exp(-2 * (-0.75 + 0.30 * z))
y <- rbeta(n, mu * phi, (1 - mu) * phi)
stopifnot(all(y > 0 & y < 1))
data_path <- file.path(out, "data.csv")
write.csv(data.frame(y, x, z, g), data_path, row.names = FALSE, quote = FALSE)
d <- read.csv(data_path)
d$g <- factor(d$g)

fit <- drmTMB(bf(y ~ x + (0 + x | g), sigma ~ z), family = beta_family(), data = d)
gradient <- max(abs(fit$obj$gr(fit$opt$par)))
stopifnot(fit$opt$convergence == 0L, is.finite(gradient), gradient < 1e-6)
stopifnot(isTRUE(fit$sdr$pdHess), length(fit$opt$par) == 5L,
          sum(names(fit$opt$par) == "log_sd_mu") == 1L)
log_sd <- unname(fit$opt$par["log_sd_mu"])
stopifnot(is.finite(log_sd), exp(log_sd) > 0.2)

grid <- data.frame(x = c(0.9, -0.4, 0, -1.1), z = c(-1, 0.25, 0.55, 1.2))
sigma <- as.numeric(predict(fit, newdata = grid, dpar = "sigma", type = "response"))
fixed <- coef(fit)
stopifnot(length(sigma) == nrow(grid))
stopifnot(all(is.finite(c(sigma, fixed$mu, fixed$sigma))))

num <- function(x) trimws(formatC(x, digits = 17, format = "g"))
vec <- function(x) paste0("[", paste(num(x), collapse = ", "), "]")
writeLines(c(
  sprintf('drmTMB_version = "%s"', packageVersion("drmTMB")),
  sprintf('R_version = "%s"', getRversion()),
  sprintf('drmTMB_git_sha = "%s"', build$git_sha),
  sprintf('TMB_version = "%s"', packageVersion("TMB")),
  sprintf("loglik = %s", num(as.numeric(logLik(fit)))),
  sprintf("max_gradient = %s", num(gradient)),
  sprintf("log_sd = %s", num(log_sd)),
  sprintf("grid_x = %s", vec(grid$x)),
  sprintf("grid_z = %s", vec(grid$z)),
  sprintf("sigma = %s", vec(sigma)),
  "",
  "[mu]",
  sprintf('"%s" = %s', names(fixed$mu), num(fixed$mu)),
  "",
  "[sigma_coef]",
  sprintf('"%s" = %s', names(fixed$sigma), num(fixed$sigma))
), file.path(out, "reference.toml"))
cat(sprintf("Beta ML, n=%d, logLik=%.12f, max |gradient|=%.3g, slope SD=%.6f\n",
            nrow(d), logLik(fit), gradient, exp(log_sd)))
