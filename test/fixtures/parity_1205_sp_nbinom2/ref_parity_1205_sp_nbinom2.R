# Reproduce test/fixtures/parity_1205_sp_nbinom2/{data,coords,reference_drmtmb}.csv
# Generated data and numeric output only. Does not copy drmTMB source.
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript ref_parity_1205_sp_nbinom2.R
args <- commandArgs(TRUE)
out <- if (length(args)) args[1] else dirname(normalizePath(
  sub("--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages({ library(MASS); library(drmTMB) })
TMB::openmp(1)

seed <- 20261205L
ns <- 24L
reps <- 12L
sd_true <- 1.15
size_true <- 5
b0 <- 0.2
b1 <- 0.45

set.seed(seed)
co <- cbind(lon = runif(ns, 0, 10), lat = runif(ns, 0, 10))
sites <- sprintf("p%02d", seq_len(ns))
rownames(co) <- sites
Ds <- as.matrix(dist(co))
m <- median(Ds[Ds > 0])
Ks <- exp(-Ds / m) + 1e-6 * diag(ns)
us <- as.numeric(MASS::mvrnorm(1, rep(0, ns), sd_true^2 * Ks))
names(us) <- sites
site <- rep(sites, each = reps)
n <- length(site)
x <- rnorm(n)
mu <- exp(b0 + b1 * x + us[site])
ynb <- rnbinom(n, mu = mu, size = size_true)
d <- data.frame(ynb = ynb, x = x, site = site)
write.csv(d, file.path(out, "data.csv"), row.names = FALSE, quote = FALSE)
write.csv(data.frame(site = sites, lon = co[, 1], lat = co[, 2]),
          file.path(out, "coords.csv"), row.names = FALSE, quote = FALSE)

d <- read.csv(file.path(out, "data.csv"), stringsAsFactors = FALSE)
cc <- read.csv(file.path(out, "coords.csv"), stringsAsFactors = FALSE)
co <- as.matrix(cc[, c("lon", "lat")]); rownames(co) <- cc$site
d$site <- factor(d$site, levels = cc$site)
fit <- drmTMB(bf(ynb ~ x + spatial(1 | site, coords = co), sigma ~ 1),
              family = nbinom2(), data = d)
stopifnot(isTRUE(is_converged(fit)))
s <- summary(fit); cf <- s$coefficients; p <- s$parameters
keys <- c("mu:(Intercept)", "mu:x", "sigma:(Intercept)")
sdn <- "sd:mu:spatial(1 | site)"
stopifnot(p[sdn, "estimate"] > 0.2)   # interior, not the zero-SD boundary
out_ref <- data.frame(
  key = c(keys, "sd:site", "loglik", "converged"),
  estimate = c(cf[keys, 1], p[sdn, "estimate"], as.numeric(logLik(fit)), 1),
  se = c(cf[keys, 2], p[sdn, "std_error"], NA, NA),
  stringsAsFactors = FALSE)
write.csv(out_ref, file.path(out, "reference_drmtmb.csv"), row.names = FALSE)
print(out_ref, digits = 16)
