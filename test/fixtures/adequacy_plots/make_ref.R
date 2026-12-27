# R reference for DRModels.jl worm_data / qq_data / centile_data (lane plots-1204n).
suppressPackageStartupMessages(library(drmTMB))
set.seed(20260712)
n <- 60
x <- stats::rnorm(n)
dat <- data.frame(y = 0.5 + 0.8 * x + stats::rnorm(n), x = x)
fit <- drmTMB(bf(y ~ x, sigma ~ 1), family = gaussian(), data = dat)
out <- commandArgs(trailingOnly = TRUE)[1]
write.csv(dat, file.path(out, "data.csv"), row.names = FALSE)
qq <- drmTMB:::drm_quantile_residual_qq_data(fit, seed = 1L, nsim = 3L)
write.csv(qq, file.path(out, "qq_data.csv"), row.names = FALSE)
prob <- c(0.03, 0.15, 0.5, 0.85, 0.97)
grid <- prediction_grid(fit, focal = "x", margin = "mean_reference", n = 100L)
qmat <- predict(fit, newdata = grid, type = "quantile", prob = prob)
long <- data.frame(x = rep(grid[["x"]], times = length(prob)),
                   prob = rep(prob, each = nrow(grid)), value = as.numeric(qmat))
write.csv(long, file.path(out, "centile_data.csv"), row.names = FALSE)
# Second grid: a 2-covariate model so a held (reference) covariate is exercised, n = 25 < unique(x).
set.seed(20260713)
dat2 <- data.frame(x = stats::rnorm(80), z = stats::runif(80))
dat2$y <- 1 + 0.5 * dat2$x - 0.3 * dat2$z + exp(-0.2 + 0.4 * dat2$x) * stats::rnorm(80)
fit2 <- drmTMB(bf(y ~ x + z, sigma ~ x), family = gaussian(), data = dat2)
write.csv(dat2, file.path(out, "data2.csv"), row.names = FALSE)
grid2 <- prediction_grid(fit2, focal = "x", margin = "mean_reference", n = 25L)
q2 <- predict(fit2, newdata = grid2, type = "quantile", prob = prob)
long2 <- data.frame(x = rep(grid2[["x"]], times = length(prob)), z = rep(grid2[["z"]], times = length(prob)),
                    prob = rep(prob, each = nrow(grid2)), value = as.numeric(q2))
write.csv(long2, file.path(out, "centile_data2.csv"), row.names = FALSE)
qq2 <- drmTMB:::drm_quantile_residual_qq_data(fit2)
write.csv(qq2, file.path(out, "qq_data2.csv"), row.names = FALSE)
cat("fit coef:", format(fit$opt$par, digits = 10), "\n")
cat("fit2 coef:", format(fit2$opt$par, digits = 10), "\n")
cat("R", R.version.string, "drmTMB", as.character(packageVersion("drmTMB")), "\n")
