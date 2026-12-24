# Regenerates reference.tsv: drmTMB fits (ML and REML) of the six data sets that make_data.R writes.
# Usage: Rscript make_reference.R <dir with the csv files> <out.tsv>
# Rows with a missing response are dropped by drmTMB's default (miss_control(response = "drop")).
# Same extraction as ../biv_ordinary_re/make_reference_review.R, plus the package version and the
# optimiser's convergence code.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(drmTMB))
rd <- function(f) { d <- read.csv(file.path(args[1], f)); d$g <- factor(d$g, levels = unique(d$g)); d }
F0 <- bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1)
Fc <- bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), sigma1 = ~ x1, sigma2 = ~ 1, rho12 = ~ x1)
sets <- list(a_balanced = F0, b_unbalanced = F0, c_missing = F0, d_cor_high = F0, e_cor_low_cov = Fc,
             f_cor_high_miss = F0)
out <- list(data.frame(cell = "all", kind = "version", name = as.character(packageVersion("drmTMB")), estimate = 0, se = NA))
for (nm in names(sets)) for (reml in c(FALSE, TRUE)) {
  cell <- paste0(nm, if (reml) "_reml" else "_ml")
  fit <- drmTMB(sets[[nm]], family = biv_gaussian(), data = rd(paste0(nm, ".csv")), REML = reml)
  add <- function(kind, name, est, se = NA) out[[length(out) + 1]] <<- data.frame(cell = cell, kind = kind, name = name, estimate = est, se = se)
  add("logLik", "logLik", as.numeric(logLik(fit)))
  sdr <- summary(fit$sdr); rn <- rownames(sdr)
  keep <- rn %in% c("beta_mu1","beta_mu2","beta_sigma1","beta_sigma2","beta_rho12","log_sd_mu","eta_cor_mu","sd_mu_re","rho_mu_re")
  sd2 <- sdr[keep & !duplicated(paste(rn, round(sdr[,1], 8))), , drop = FALSE]
  add("par", make.unique(rownames(sd2)), sd2[, 1], sd2[, 2])
  add("nobs", "nobs", nobs(fit))
  add("pdHess", "pdHess", as.numeric(isTRUE(fit$sdr$pdHess)))
  add("convergence", "convergence", as.numeric(fit$opt$convergence))
}
write.table(do.call(rbind, out), args[2], sep = "\t", quote = FALSE, row.names = FALSE)
