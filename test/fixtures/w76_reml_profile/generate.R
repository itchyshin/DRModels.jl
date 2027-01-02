# From the repository root, with drmTMB 0.9.0 on the library path:
# Rscript test/fixtures/w76_reml_profile/generate.R
# Recorded with R 4.6.2, TMB 1.9.27, drmTMB built 2026-12-28T13:09:00Z
# (no git SHA baked in). Only the fitted numbers are needed by Julia.
library(drmTMB)
stopifnot(packageVersion("drmTMB") == "0.9.0")

# One intercept and seven orthogonal contrasts with three distinct eigenvalues.
# Choose the energy of y in each eigenspace to place two stationary points
# inside one step of the log SD ratio scan.
H <- Reduce(kronecker, rep(list(matrix(c(1, 1, 1, -1), 2)), 3)) / sqrt(8)
reference <- function(lambda, e1, e2) {
    id <- sprintf("g%d", 1:8)
    spectrum <- c(1, rep(.001, 2), rep(lambda, 3), rep((7 - .002 - 3 * lambda) / 2, 2))
    K <- H %*% diag(spectrum) %*% t(H)
    dimnames(K) <- list(id, id)
    y <- 1 + 4 * drop(H[, c(2, 4, 7)] %*% sqrt(c(e1, e2, 1 - e1 - e2)))
    dat <- data.frame(id = factor(id), y)
    fit <- function(start) {
        f <- drmTMB(bf(y ~ 1 + relmat(1 | id, K = K), sigma = ~1),
                    data = dat, REML = TRUE,
                    control = drm_control(optimizer_preset = "robust", start = start))
        stopifnot(f$estimator == "REML", f$opt$convergence == 0)
        se <- summary(f)$coefficients[, "std_error"]
        c(loglik = as.numeric(logLik(f)), mu = f$par$mu[[1]],
          log_sigma = f$par$sigma[[1]], group_sd = f$sdpars$mu[[1]],
          se_mu = se[[1]], se_log_sigma = se[[2]])
    }
    # Both starts can converge at different local maxima.
    fits <- rbind(fit(NULL), fit(list("fixef:sigma:(Intercept)" = -1.25)))
    stopifnot(diff(range(fits[, "loglik"])) > .001)
    c(lambda = lambda, e1 = e1, e2 = e2, fits[which.max(fits[, "loglik"]), ],
      other_loglik = min(fits[, "loglik"]))
}

rows <- rbind(reference(.1, .022288166551320997, .23479715897488057),
              reference(.03, .008217880163841744, .0942855892355961),
              reference(.1, .02017108902367838, .2695206350625232))
write.csv(format(rows, digits = 17, trim = TRUE),
          "test/fixtures/w76_reml_profile/reference.csv", row.names = FALSE, quote = FALSE)
