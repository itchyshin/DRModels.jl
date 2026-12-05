# Regenerate the ft_confint_bootstrap parity fixture (DRModels.jl #1689 scorecard row).
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript generate.R <scorecard main.csv> <outdir>
#
# <scorecard main.csv> is written by docs/dev-log/parity-scorecard/gen_data.R
# (branch claude/parity-scorecard-1202, set.seed(20261203)). The R call is the
# scorecard row's own: confint(fit, method = "bootstrap", R = 40, seed = 1).
# Outputs are generated numbers only (no drmTMB source):
#   data.csv       columns y, x, z, f of the scorecard `main` dataset
#   endpoints.csv  drmTMB percentile interval per coefficient
#   draws.csv      drmTMB's per-replicate refit estimates (attr "bootstrap.diagnostics")
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
main_csv <- args[[1L]]
out <- args[[2L]]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages(library(drmTMB))
invisible(TMB::openmp(1))

main <- read.csv(main_csv)
write.csv(main[c("y", "x", "z", "f")], file.path(out, "data.csv"), row.names = FALSE, quote = FALSE)
d <- read.csv(file.path(out, "data.csv"))

fit <- drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d)
set.seed(1)
ci <- confint(fit, method = "bootstrap", R = 40, seed = 1)
draws <- attr(ci, "bootstrap.diagnostics")
stopifnot(is.data.frame(draws))

keep <- grepl("(mu|sigma):", ci$parm)
g17 <- function(v) sprintf("%.17g", v)
endpoints <- data.frame(parm = ci$parm[keep], level = ci$level[keep],
                        lower = g17(ci$lower[keep]), upper = g17(ci$upper[keep]),
                        scale = ci$scale[keep], transformation = ci$transformation[keep],
                        bootstrap_n = ci$bootstrap.n[keep])
write.csv(endpoints, file.path(out, "endpoints.csv"), row.names = FALSE, quote = FALSE)

dk <- draws[draws$parm %in% ci$parm[keep], ]
draws_out <- data.frame(bootstrap = dk$bootstrap, parm = dk$parm,
                        estimate = g17(dk$estimate), link_estimate = g17(dk$link_estimate),
                        draw_used = dk$draw_used, refit_status = dk$refit_status)
write.csv(draws_out, file.path(out, "draws.csv"), row.names = FALSE, quote = FALSE)

cat(sprintf("drmTMB %s, TMB %s, %s\n", packageVersion("drmTMB"), packageVersion("TMB"), R.version.string))
