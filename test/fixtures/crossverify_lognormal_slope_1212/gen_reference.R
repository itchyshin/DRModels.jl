# Generate the training rows and native drmTMB reference outputs.
# Run Rscript --vanilla gen_reference.R <output-directory> with R_LIBS_USER
# pointing to the clean source install. Fit the model after reading the CSV.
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

seed <- 121222L
set.seed(seed)
group_sizes <- rep(10:16, 4)
group_index <- rep(seq_along(group_sizes), group_sizes)
group_slope <- rnorm(length(group_sizes), sd = 0.65)
x <- runif(length(group_index), -1.4, 1.3)
z <- runif(length(group_index), -1.2, 1.1) + 0.15 * x
meanlog <- 0.35 + (0.55 + group_slope[group_index]) * x
sdlog <- exp(-0.85 + 0.35 * z)
y <- rlnorm(length(x), meanlog, sdlog)
g <- sprintf("g%02d", group_index)
data_file <- file.path(output, "data.csv")
writeLines(c("y,x,z,g", sprintf("%.17g,%.17g,%.17g,%s", y, x, z, g)), data_file)

data <- read.csv(data_file, colClasses = c("numeric", "numeric", "numeric", "factor"))
fit <- drmTMB(bf(y ~ x + (0 + x | g), sigma ~ z), family = lognormal(), data = data)
gradient <- max(abs(fit$obj$gr(fit$opt$par)))
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sdr$pdHess), is.finite(gradient))

coefficients <- unlist(lapply(c("mu", "sigma"), function(parameter) {
  values <- coef(fit, dpar = parameter)
  setNames(as.numeric(values), paste(parameter, names(values), sep = ":"))
}))
fitted_conditional <- as.numeric(fitted(fit))
response_residual <- as.numeric(residuals(fit, type = "response"))
stopifnot(
  all(is.finite(coefficients)), all(is.finite(fitted_conditional)),
  all(is.finite(response_residual)), length(fitted_conditional) == nrow(data),
  identical(response_residual, data$y - fitted_conditional)
)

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
  sprintf("coefficients = %s", numeric_array(coefficients))
), file.path(output, "reference.toml"))

# Keep the two public extractor outputs in the same row order as data.csv.
writeLines(c(
  "fitted,residual",
  sprintf("%.17g,%.17g", fitted_conditional, response_residual)
), file.path(output, "reference_rows.csv"))
