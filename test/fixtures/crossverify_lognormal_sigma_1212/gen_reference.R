# Generate data and reference values with a clean drmTMB 0.9.0 source install.
# With R_LIBS_USER pointing to that library, run:
# Rscript --vanilla gen_reference.R <output-directory>
# The R fit is evaluated after reloading the CSV distributed with the test.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
output <- args[[1L]]
dir.create(output, recursive = TRUE, showWarnings = FALSE)

private_library <- normalizePath(Sys.getenv("R_LIBS_USER"), mustWork = TRUE)
library(drmTMB, lib.loc = private_library)
stopifnot(
  identical(normalizePath(dirname(find.package("drmTMB"))), private_library),
  identical(as.character(packageVersion("drmTMB")), "0.9.0")
)
provenance <- drm_provenance()
stopifnot(
  identical(provenance$git_sha, "8d950ba76517d6edf189fdf96404626fcf546e21"),
  identical(provenance$git_dirty, FALSE)
)

seed <- 121221L
set.seed(seed)
group_sizes <- rep(8:15, 3)
group_index <- rep(seq_along(group_sizes), group_sizes)
group_effect <- rnorm(length(group_sizes), sd = 0.7)
x <- runif(length(group_index), -1.3, 1.2)
z <- runif(length(group_index), -1.1, 1.2) + 0.2 * x
sigma <- exp(log(0.45) + 0.35 * z)
y <- exp(0.3 + 0.55 * x + group_effect[group_index] + sigma * rnorm(length(x)))
g <- sprintf("g%02d", group_index)
data_file <- file.path(output, "data.csv")
writeLines(c("y,x,z,g", sprintf("%.17g,%.17g,%.17g,%s", y, x, z, g)), data_file)

data <- read.csv(data_file, colClasses = c("numeric", "numeric", "numeric", "factor"))
fit <- drmTMB(bf(y ~ x + (1 | g), sigma ~ z), family = lognormal(), data = data)
gradient <- max(abs(fit$obj$gr(fit$opt$par)))
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sdr$pdHess), is.finite(gradient))

coefficients <- unlist(lapply(c("mu", "sigma"), function(parameter) {
  values <- coef(fit, dpar = parameter)
  setNames(as.numeric(values), paste(parameter, names(values), sep = ":"))
}))
covariance <- vcov(fit)[names(coefficients), names(coefficients), drop = FALSE]
stopifnot(all(is.finite(coefficients)), all(is.finite(covariance)), all(diag(covariance) > 0))

newdata <- data.frame(x = c(-0.8, 0.1, 0.7, 0.9), z = c(-1.0, -0.2, 0.4, 1.1))
sigma_prediction <- function(type) {
  predict_parameters(fit, newdata = newdata, dpar = "sigma", type = type,
                     include_newdata = FALSE)$estimate
}

format_number <- function(x) sprintf("%.17g", x)
format_array <- function(x) paste0("[", paste(x, collapse = ", "), "]")
numeric_array <- function(x) format_array(format_number(x))
writeLines(c(
  sprintf('r_version = "%s"', as.character(getRversion())),
  sprintf('drmtmb_version = "%s"', as.character(packageVersion("drmTMB"))),
  sprintf('drmtmb_git_sha = "%s"', provenance$git_sha),
  "drmtmb_git_dirty = false",
  sprintf("seed = %d", seed),
  sprintf("convergence = %d", fit$opt$convergence),
  "positive_definite_hessian = true",
  sprintf("max_abs_gradient = %s", format_number(gradient)),
  sprintf("loglik = %s", format_number(as.numeric(logLik(fit)))),
  sprintf("coefficient_names = %s", format_array(sprintf('"%s"', names(coefficients)))),
  sprintf("coefficients = %s", numeric_array(coefficients)),
  sprintf("covariance_rows = %s", format_array(apply(covariance, 1L, numeric_array))),
  sprintf("newdata_x = %s", numeric_array(newdata$x)),
  sprintf("newdata_z = %s", numeric_array(newdata$z)),
  sprintf("sigma_link = %s", numeric_array(sigma_prediction("link"))),
  sprintf("sigma_response = %s", numeric_array(sigma_prediction("response")))
), file.path(output, "reference.toml"))
