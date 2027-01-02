# From the repository root with drmTMB 99bb72f653ab9517475752b94b8da2b4022c4bb3
# and emmeans installed, run Rscript --vanilla test/fixtures/w78_staged_emmeans/generate.R
# Pass an output directory to replay without changing the committed fixtures.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1]] else "test/fixtures/w78_staged_emmeans"
source("tools/drmtmb_provenance_lib.R")
suppressPackageStartupMessages(library(drmTMB))
options(cli.num_colors = 1, cli.width = 160)
build <- drmtmb_provenance()
stopifnot(build$version == "0.9.0",
          build$code_hash == "45ccaef54c9b90e475dfbf3aeb54fdc668714ed6eba62ecf10f199b477ca9f5e")
stopifnot(requireNamespace("emmeans", quietly = TRUE))
message("drmTMB ", build$version, " (", build$code_hash, "), emmeans ", packageVersion("emmeans"))

# Check the registered S3 methods, then invoke the exported generics below.
for (generic in c("recover_data", "emm_basis")) {
  method <- getS3method(generic, "drm_pair_association", envir = asNamespace("emmeans"))
  stopifnot(identical(environment(method), asNamespace("drmTMB")))
}
refusal <- function(expr) {
  err <- tryCatch(expr, error = identity)
  stopifnot(inherits(err, "error"))
  msg <- conditionMessage(err)
  stopifnot(identical(msg, "emmeans is unavailable for Arc 6 frozen-margin association estimates."))
  msg
}

# The #2120 example includes a varying association and an unresolved boundary.
# Also use constant associations for all five pair classes shared with Julia.
set.seed(91)
n <- 144L
x <- seq(-1, 1, length.out = n)
z <- rnorm(n)
w <- .43 * z + sqrt(1 - .43^2) * rnorm(n)
d <- data.frame(x, g = .3 + .7 * x + z,
                b1 = as.integer(z > qnorm(plogis(.5*x), lower.tail = FALSE)),
                b2 = as.integer(w > qnorm(plogis(.2 - .6*x), lower.tail = FALSE)),
                n1 = qnbinom(pnorm(z), mu = exp(1 + .5*x), size = 1.3),
                n2 = qnbinom(pnorm(w), mu = exp(1.5 + .4*x), size = 1.8))
d$copy_b1 <- d$b1
g <- drmTMB(bf(g ~ x), gaussian(), d)
b1 <- drmTMB(bf(b1 ~ x), binomial(), d)
b2 <- drmTMB(bf(b2 ~ x), binomial(), d)
n1 <- drmTMB(bf(n1 ~ x), nbinom2(), d)
n2 <- drmTMB(bf(n2 ~ x), nbinom2(), d)
dup <- drmTMB(bf(copy_b1 ~ x), binomial(), d)

# The individual margins can still predict responses at new covariate values.
nd <- data.frame(x = c(-1, 0, 1))
margins <- list(g = g, b1 = b1, b2 = b2, n1 = n1, n2 = n2)
predictions <- vapply(margins, predict, numeric(nrow(nd)), newdata = nd, type = "response")

check_pair <- function(left, right, formula = ~1, case = "constant") {
  fit <- associate_pairs(left, right, kernel = latent_normal(), association = formula)
  recover <- refusal(emmeans::recover_data(fit))
  basis <- refusal(emmeans::emm_basis(fit))
  stopifnot(identical(recover, basis))
  status <- if (case == "boundary") "boundary_unresolved" else "interior"
  stopifnot(fit$status == status)
  if (case == "boundary") {
    stopifnot(is.null(summary(fit)$association))
  } else {
    eta <- predict(fit, type = "eta")
    link <- predict(fit, type = "link")
    stopifnot(length(eta) == n, all(is.finite(eta)), all(eta == .999999 * tanh(link)))
    if (case == "constant") stopifnot(all(eta == association(fit)$eta))
  }
  data.frame(pair = fit$components$pair_class, case, status,
             link = if (case == "constant") link[1] else NA_real_,
             eta = if (case == "constant") eta[1] else NA_real_,
             loglik = if (case == "constant") fit$logLik else NA_real_,
             recover_data = recover, emm_basis = basis)
}

rows <- rbind(check_pair(g, b2), check_pair(n2, g), check_pair(b1, b2),
              check_pair(b1, n2), check_pair(n1, n2),
              check_pair(b1, n2, ~x, "varying"), check_pair(b1, dup, ~1, "boundary"))
write.table(d[, names(d) != "copy_b1"], file.path(out, "data.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
write.table(rows, file.path(out, "reference.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(cbind(nd, predictions), file.path(out, "margins.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
