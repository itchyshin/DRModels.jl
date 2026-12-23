# Native reference: drmTMB 0.9.0, source 8d950ba76517d6edf189fdf96404626fcf546e21.
# Run from the repository root with that source installed in the R library.
# Rscript test/fixtures/bivariate_student_weights/make_r.R
out <- "test/fixtures/bivariate_student_weights"
set.seed(21)
n <- 160L
x <- rnorm(n)
z1 <- rnorm(n)
z2 <- 0.5 * z1 + sqrt(0.75) * rnorm(n)
mix <- sqrt(5 / rchisq(n, df = 5))
d <- data.frame(
  y1 = 0.5 + 0.8 * x + 0.7 * z1 * mix,
  y2 = -0.3 + 0.4 * x + 1.1 * z2 * mix,
  x = x,
  w = ifelse(seq_len(n) %% 7 == 0, 0, 0.5 + (seq_len(n) %% 6) / 4)
)
write.csv(d, file.path(out, "data.csv"), row.names = FALSE)

stopifnot(as.character(packageVersion("drmTMB")) == "0.9.0")
library(drmTMB)
d <- read.csv(file.path(out, "data.csv"))
f <- bf(mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ 1,
        sigma2 = ~ 1, nu = ~ 1, rho12 = ~ 1)
fit <- drmTMB(f, family = biv_student(), data = d, engine = "tmb")
stopifnot(is_converged(fit))

# The R wrapper rejects explicit weights for this family before TMB. Rebuild
# the compiled likelihood using the public fit's inputs and replace only weights.
model <- fit$model
stopifnot(model$tmb_data$model_type == 20L, all(model$tmb_data$weights == 1),
          length(model$tmb_data$weights) == nrow(d), length(model$random_names) == 0L)
make_objective <- function(weights) {
  tmb_data <- model$tmb_data
  tmb_data$weights <- weights
  TMB::MakeADFun(tmb_data, parameters = model$start, map = model$map,
                 DLL = "drmTMB", silent = TRUE, hessian = TRUE)
}
unit <- make_objective(model$tmb_data$weights)
stopifnot(abs(unit$fn(fit$opt$par) + as.numeric(logLik(fit))) < 1e-10)
weighted <- make_objective(d$w)
opt <- optim(fit$opt$par, weighted$fn, weighted$gr, method = "BFGS",
             control = list(reltol = 1e-14))
stopifnot(opt$convergence == 0L, max(abs(weighted$gr(opt$par))) < 1e-5)

blocks <- c("mu1", "mu2", "sigma1", "sigma2", "nu", "rho12")
coefficients <- coef(fit)[blocks]
coefficient_keys <- unlist(Map(function(axis, cf) paste0(axis, "_", names(cf)),
                               blocks, coefficients), use.names = FALSE)
indices <- lapply(blocks, function(axis) which(names(opt$par) == paste0("beta_", axis)))
stopifnot(identical(lengths(indices), unname(lengths(coefficients))))
indices <- unlist(indices, use.names = FALSE)
V <- chol2inv(chol(weighted$he(opt$par)))
reference <- data.frame(
  key = c("logLik", coefficient_keys),
  estimate = c(-opt$value, opt$par[indices]),
  se = c(NA_real_, sqrt(diag(V))[indices]),
  row.names = NULL
)
stopifnot(all(is.finite(reference$estimate)), all(reference$se[-1] > 0))
write.table(reference, file.path(out, "r_reference.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
