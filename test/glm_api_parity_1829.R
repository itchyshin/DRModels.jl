# Optional native-R replay for issue #1829. Not invoked by the Julia test suite.
# Audit revisions: drmTMB 0.9.0 (5adfdaf9b) / DRModels.jl ba1fceb85, run on 2026-12-25.
# First audit: drmTMB 508e262b / DRModels.jl d1a00b38.
# Run from a DRModels.jl checkout with drmTMB installed: Rscript test/glm_api_parity_1829.R
# Keep this deterministic design aligned with test_glm_api_parity_1829.jl.
suppressPackageStartupMessages(library(drmTMB))

cell <- rep(1:6, each = 30L)
j <- rep(1:30, times = 6L)
r <- ifelse(j %% 2L == 0L, 1L, -1L)
d <- data.frame(
  y = c(1, 1.5, 1.75, 2.25, 0.75, 1.25)[cell] + r,
  y_bin = as.integer(j <= c(10, 15, 15, 20, 6, 10)[cell]),
  k = c(4, 4, 8, 4, 3, 2)[cell] + r,
  n = c(6, 8, 10, 6, 9, 10)[cell],
  y_cnt = c(2, 4, 1, 2, 3, 6)[cell] + r,
  x = as.numeric(cell %% 2L == 0L),
  f = factor(rep(c("a", "b", "c"), each = 60L), levels = c("a", "b", "c")),
  off = log(1 + r / 4)
)
nd <- data.frame(
  x = c(0.25, 0.25, 0.25, 1.25),
  f = factor(c("c", "a", "b", "a"), levels = levels(d$f)),
  off = c(-0.2, 0, 0.3, 0.1)
)

near <- function(actual, expected, tolerance = 5e-5) {
  actual <- as.numeric(actual)
  expected <- as.numeric(expected)
  stopifnot(length(actual) == length(expected), all(is.finite(actual)),
            all(abs(actual - expected) <= tolerance * pmax(1, abs(expected))))
}

check_fit <- function(fit, reference) {
  # Compare the mean block only; Gaussian also estimates a scale parameter.
  b <- coef(fit)
  if (is.list(b) && !is.null(b$mu)) b <- b$mu
  V <- vcov(fit)
  if (is.list(V) && !is.null(V$mu)) V <- V$mu
  se <- sqrt(diag(vcov(reference)))
  if (family(reference)$family == "gaussian") {
    # stats::glm reports residual-df-adjusted SEs, not Gaussian ML SEs.
    se <- se * sqrt(df.residual(reference) / nobs(reference))
  }
  near(unlist(b, use.names = FALSE)[1:4], coef(reference))
  near(sqrt(diag(V))[1:4], se)
  near(logLik(fit), logLik(reference), tolerance = 1e-7)
  for (scale in c("link", "response")) {
    near(predict(fit, nd, type = scale), predict(reference, nd, type = scale))
  }
  invisible(fit)
}

check_fit(
  drmTMB(bf(y ~ x + f), family = gaussian(), data = d),
  stats::glm(y ~ x + f, family = gaussian(), data = d)
)
check_fit(
  drmTMB(bf(y_bin ~ x + f), family = binomial(), data = d),
  stats::glm(y_bin ~ x + f, family = binomial(), data = d)
)
check_fit(
  drmTMB(bf(cbind(k, n - k) ~ x + f), family = binomial(), data = d),
  stats::glm(cbind(k, n - k) ~ x + f, family = binomial(), data = d)
)
check_fit(
  drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d),
  stats::glm(y_cnt ~ x + f, family = poisson(), data = d)
)
check_fit(
  drmTMB(bf(y_cnt ~ x + f + offset(off)), family = poisson(), data = d),
  stats::glm(y_cnt ~ x + f + offset(off), family = poisson(), data = d)
)

w <- rep(2L, nrow(d))
check_fit(
  drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d, weights = w),
  stats::glm(y_cnt ~ x + f, family = poisson(), data = rbind(d, d))
)

d_na <- d[c("y", "x", "f")]
d_na$x[3L] <- NA_real_
d_na$y[61L] <- NA_real_
check_fit(
  drmTMB(bf(y ~ x + f), family = gaussian(), data = na.omit(d_na)),
  stats::glm(y ~ x + f, family = gaussian(), data = d_na, na.action = na.omit)
)
# drmTMB drops the incomplete rows itself.
check_fit(
  drmTMB(bf(y ~ x + f), family = gaussian(), data = d_na),
  stats::glm(y ~ x + f, family = gaussian(), data = d_na, na.action = na.omit)
)

# An ordered factor gets polynomial contrasts here and treatment contrasts in DRModels.jl:
# the same fit with other coefficients.
d_ord <- transform(d, f = factor(f, ordered = TRUE))
nd_ord <- transform(nd, f = factor(f, levels = levels(d$f), ordered = TRUE))
fit_ord <- drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d_ord)
fit_trt <- drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d)
stopifnot(identical(names(coef(fit_ord)$mu), c("(Intercept)", "x", "f.L", "f.Q")))
near(logLik(fit_ord), logLik(fit_trt), tolerance = 1e-7)
near(predict(fit_ord, nd_ord), predict(fit_trt, nd))

# The levels of a text predictor follow the locale here and the character codes in DRModels.jl,
# so with mixed-case labels the reference level can differ. The "C" locale sorts as Julia does.
mean_names <- function(formula, data) {
  names(coef(drmTMB(bf(formula), family = gaussian(), data = data))$mu)
}
d_text <- transform(d, f = c(a = "apple", b = "Banana", c = "cherry")[as.character(f)])
from_apple <- c("(Intercept)", "x", "fBanana", "fcherry")
collate <- Sys.getlocale("LC_COLLATE")
if (nzchar(suppressWarnings(Sys.setlocale("LC_COLLATE", "en_US.UTF-8")))) {
  stopifnot(identical(mean_names(y ~ x + f, d_text), from_apple))
} else {
  message("NOT CHECKED: level order in an English locale (en_US.UTF-8 is not installed)")
}
invisible(Sys.setlocale("LC_COLLATE", "C"))
stopifnot(identical(mean_names(y ~ x + f, d_text), c("(Intercept)", "x", "fapple", "fcherry")))
d_text$f <- factor(d_text$f, levels = c("apple", "Banana", "cherry"))
stopifnot(identical(mean_names(y ~ x + f, d_text), from_apple))
invisible(Sys.setlocale("LC_COLLATE", collate))

# DRModels.jl names the last four "f: b", "f: c", "x & f: b", "x & f: c".
stopifnot(identical(mean_names(y ~ x * f, d), c("(Intercept)", "x", "fb", "fc", "x:fb", "x:fc")))

# Both packages stop on these two calls.
fails <- function(expr) inherits(try(expr, silent = TRUE), "try-error")
stopifnot(
  fails(drmTMB(bf(prop ~ x + f), family = binomial(), data = transform(d, prop = k / n), weights = n)),
  fails(predict(drmTMB(bf(y_cnt ~ x + f + offset(off)), family = poisson(), data = d), nd[c("x", "f")]))
)

# The worked examples: run the first R block under each heading and compare what it prints with
# the text block after it.
check_page <- function(page, heading) {
  lines <- readLines(file.path("docs", "src", page))
  lines <- lines[-seq_len(match(heading, lines))]
  block <- function(tag) {
    from <- match(paste0("```", tag), lines) + 1L
    lines[from:(from + match("```", lines[-seq_len(from - 1L)]) - 2L)]
  }
  env <- new.env(parent = globalenv())
  printed <- unlist(lapply(parse(text = block("r")), function(call) {
    out <- withVisible(eval(call, env))
    if (out$visible) capture.output(print(out$value))
  }))
  if (!identical(trimws(printed, "right"), block("text"))) {
    writeLines(c(paste("NOW PRINTED by", page), printed))
    stop("the R output shown in docs/src/", page, " is out of date")
  }
}
options(digits = 7, width = 80)
check_page("rosetta.md", "### Worked example: the same data in both languages")
check_page("tutorials/count-nbinom2.md", "## The same Poisson model in drmTMB")
check_page("tutorials/proportion-beta-binomial.md", "## Plain binomial data, in drmTMB and in DRModels.jl")

message("GLM parity checks passed for the native drmTMB fits (#1829).")
