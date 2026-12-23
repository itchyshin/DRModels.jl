# Run from the DRModels.jl root with an isolated R_LIBS_USER containing the
# native drmTMB build. This script writes simulated data and numeric outputs.
# Rscript test/fixtures/crossverify_student_nu_1212/generate.R \
#   test/fixtures/crossverify_student_nu_1212 <drmTMB source SHA>
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || !grepl("^[[:xdigit:]]{40}$", args[[2L]])) {
  stop("Usage: Rscript generate.R OUTPUT_DIR DRMTMB_SOURCE_SHA")
}
out <- args[[1L]]

rlib <- Sys.getenv("R_LIBS_USER")
stopifnot(nzchar(rlib), dir.exists(rlib))
suppressPackageStartupMessages(library(drmTMB, lib.loc = rlib))
baked <- drmTMB::drm_provenance()
stopifnot(
  identical(as.character(utils::packageVersion("drmTMB")), "0.9.0"),
  identical(baked$git_sha, tolower(args[[2L]])),
  identical(baked$git_dirty, FALSE)
)
source("tools/drmtmb_provenance_lib.R")
prov <- drmtmb_provenance()
stopifnot(
  normalizePath(prov$libpath) == normalizePath(file.path(rlib, "drmTMB")),
  grepl("^[[:xdigit:]]{64}$", prov$code_hash)
)

seed <- 121236L
set.seed(seed)
ngroup <- 36L
per_group <- 40L
n <- ngroup * per_group
d <- data.frame(
  y = numeric(n),
  x = runif(n, -1.5, 1.5),
  z = runif(n, -1.5, 1.5),
  w = rep(rep(c(-1, 1), each = per_group / 2L), times = ngroup),
  g = factor(rep(sprintf("g%02d", seq_len(ngroup)), each = per_group))
)
u <- rnorm(ngroup, sd = 0.7)
eta_mu <- 0.2 + 0.55 * d$x + u[d$g]
eta_sigma <- -0.1 + 0.45 * d$z
nu <- 2 + exp(0.7 + 0.7 * d$w)
d$y <- eta_mu + exp(eta_sigma) * rt(n, df = nu)
nd <- data.frame(
  x = c(-1.1, -0.2, 0.4, 1.2),
  z = c(0.8, -0.6, 0.3, -0.9),
  w = c(-1, -0.25, 0.55, 1),
  g = factor(c("g02", "g21", "g07", "g33"), levels = levels(d$g))
)

dir.create(out, recursive = TRUE, showWarnings = FALSE)
data_path <- file.path(out, "data.csv")
newdata_path <- file.path(out, "newdata.csv")
write.csv(d, data_path, row.names = FALSE, quote = FALSE)
write.csv(nd, newdata_path, row.names = FALSE, quote = FALSE)
# Fit and predict on exactly the CSV values consumed by the Julia test.
d <- read.csv(data_path)
nd <- read.csv(newdata_path)

formula <- bf(y ~ x + (1 | g), sigma ~ z, nu ~ w)
fit <- drmTMB(formula, family = student(), data = d)
gradient <- max(abs(fit$obj$gr(fit$opt$par)))
dpars <- c("mu", "sigma", "nu")
coef_blocks <- coef(fit)[dpars]
terms <- unlist(Map(function(p, b) paste(p, names(b), sep = ":"), dpars, coef_blocks),
                use.names = FALSE)
coefficients <- unlist(coef_blocks, use.names = FALSE)
wald_targets <- paste0("fixef:", terms)
ci <- confint(fit, parm = wald_targets, method = "wald", level = 0.95,
              small_sample_df = "none", bias_correct = "none")
stopifnot(setequal(ci$parm, wald_targets), nrow(ci) == length(terms))
ci <- ci[match(wald_targets, ci$parm), ]
link <- as.numeric(predict(fit, newdata = nd, dpar = "nu", type = "link"))
response <- as.numeric(predict(fit, newdata = nd, dpar = "nu", type = "response"))
log_sd <- unname(fit$opt$par["log_sd_mu"])
loglik <- as.numeric(logLik(fit))

cat(sprintf("convergence=%s, max|gradient|=%.5g, logLik=%.12f, random-intercept SD=%.6f\n",
            fit$opt$convergence, gradient, loglik, exp(log_sd)))
stopifnot(
  fit$opt$convergence == 0, isTRUE(fit$sdr$pdHess), gradient < 1e-6,
  length(coefficients) == 6L, length(fit$opt$par) == 7L,
  all(is.finite(c(coefficients, ci$lower, ci$upper, link, response, log_sd))),
  exp(log_sd) > 0.1, all(response > 2.1 & response < 100),
  all(ci$conf.status == "wald" & ci$scale == "link"), max(abs(response - (2 + exp(link)))) <= 1e-12
)
num <- function(x) trimws(formatC(x, digits = 17L, format = "g", decimal.mark = "."))
arr <- function(x) paste0("[", paste(x, collapse = ", "), "]")
quote_toml <- function(x) encodeString(x, quote = '"')
writeLines(c(
  paste("loglik =", num(loglik)),
  paste("max_gradient =", num(gradient)),
  paste("log_sd =", num(log_sd)),
  paste("terms =", arr(quote_toml(terms))),
  paste("coefficients =", arr(num(coefficients))),
  paste("wald_lower =", arr(num(ci$lower))),
  paste("wald_upper =", arr(num(ci$upper))),
  paste("nu_link =", arr(num(link))),
  paste("nu_response =", arr(num(response)))
), file.path(out, "reference.toml"))
writeLines(c(
  paste("drmtmb_version =", quote_toml(prov$version)),
  paste("drmtmb_source_sha =", quote_toml(args[[2L]])),
  paste("drmtmb_built =", quote_toml(prov$built)),
  paste("drmtmb_code_hash =", quote_toml(prov$code_hash)),
  paste("r_version =", quote_toml(as.character(getRversion()))),
  paste("seed =", seed),
  'r_call = "drmTMB(bf(y ~ x + (1 | g), sigma ~ z, nu ~ w), family = student(), data = d)"',
  'r_engine = "native TMB Laplace, ML"',
  'wald = "95% normal-quantile intervals for the six working-scale fixed effects"'
), file.path(out, "reference.meta.toml"))
