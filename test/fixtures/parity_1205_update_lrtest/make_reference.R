# Reference values for test/test_parity_ft_update_jo_lrtest_1205.jl
# Generated drmTMB numbers only (no GPL source copied).
#
# Usage (single process):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER=/path/to/rlibs
#   Rscript make_reference.R
#
# Writes reference.csv (long: case, quantity, name, value) and PROVENANCE.
suppressPackageStartupMessages(library(drmTMB))
TMB::openmp(1)

args <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", args[grep("^--file=", args)])
here <- if (length(file_arg)) dirname(normalizePath(file_arg, winslash = "/", mustWork = TRUE)) else "."

d <- read.csv(file.path(here, "main.csv"))
d$f <- factor(d$f)

add_coef <- function(rows, case, fit) {
  tab <- summary(fit)$coefficients
  stopifnot(!is.null(tab), nrow(tab) > 0)
  for (i in seq_len(nrow(tab))) {
    nm <- rownames(tab)[i]
    rows[[length(rows) + 1L]] <- data.frame(
      case = case, quantity = "coef", name = nm, value = as.numeric(tab[i, "estimate"]))
    rows[[length(rows) + 1L]] <- data.frame(
      case = case, quantity = "se", name = nm, value = as.numeric(tab[i, "std_error"]))
  }
  rows
}

add_scalar <- function(rows, case, quantity, value) {
  rows[[length(rows) + 1L]] <- data.frame(
    case = case, quantity = quantity, name = NA_character_, value = as.numeric(value))
  rows
}

fit_case <- function(rows, case, form) {
  fit <- drmTMB(form, family = gaussian(), data = d)
  rows <- add_scalar(rows, case, "logLik", as.numeric(logLik(fit)))
  conv <- as.integer(fit$opt$convergence)
  sm <- summary(fit)
  if (length(conv) == 0 && !is.null(sm$converged)) conv <- ifelse(isTRUE(sm$converged), 0L, 1L)
  rows <- add_scalar(rows, case, "converged", as.numeric(conv == 0L))
  add_coef(rows, case, fit)
}

lrt_case <- function(rows, case, reduced_form, full_form) {
  red <- drmTMB(reduced_form, family = gaussian(), data = d)
  ful <- drmTMB(full_form, family = gaussian(), data = d)
  cmp <- anova(red, ful)
  # second row is the reduced-vs-full comparison
  rows <- add_scalar(rows, case, "statistic", as.numeric(cmp$Chisq[2]))
  rows <- add_scalar(rows, case, "df", as.numeric(cmp$Df[2]))
  rows <- add_scalar(rows, case, "pvalue", as.numeric(cmp$`Pr(>Chisq)`[2]))
  rows <- add_scalar(rows, case, "logLik_reduced", as.numeric(logLik(red)))
  rows <- add_scalar(rows, case, "logLik_full", as.numeric(logLik(ful)))
  rows
}

rows <- list()
rows <- fit_case(rows, "full", bf(y ~ x + f, sigma ~ z))
rows <- fit_case(rows, "update_drop_f", bf(y ~ x, sigma ~ z))
rows <- fit_case(rows, "update_sigma1", bf(y ~ x + f, sigma ~ 1))
rows <- lrt_case(rows, "lrt_sigma",
                 bf(y ~ x + f, sigma ~ 1), bf(y ~ x + f, sigma ~ z))
rows <- lrt_case(rows, "lrt_mean",
                 bf(y ~ x, sigma ~ z), bf(y ~ x + f, sigma ~ z))

out <- do.call(rbind, rows)
write.csv(out, file.path(here, "reference.csv"), row.names = FALSE, quote = FALSE)

sha <- tryCatch(
  system("git rev-parse HEAD", intern = TRUE),
  error = function(e) "unknown")
prov <- c(
  paste0("# parity_1205_update_lrtest PROVENANCE"),
  paste0("# generated: ", format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ"), " UTC"),
  paste0("# R ", paste(R.version$major, R.version$minor, sep = ".")),
  paste0("# drmTMB ", as.character(packageVersion("drmTMB"))),
  paste0("# TMB ", as.character(packageVersion("TMB"))),
  paste0("# drmTMB git (installed from GitHub itchyshin/drmTMB @ install time)"),
  paste0("# DRModels.jl git HEAD at generation: ", sha[1]),
  paste0("# data: main.csv from docs/dev-log/parity-scorecard/gen_data.R seed 20261203"),
  paste0("# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; TMB::openmp(1) before fits"),
  paste0("# command: Rscript make_reference.R")
)
writeLines(prov, file.path(here, "PROVENANCE"))

cat("Wrote", nrow(out), "reference rows to reference.csv\n")