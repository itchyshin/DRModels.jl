# Reference REML fits from drmTMB (R) for the AI-REML engine tests (#2065, gate G5 of test_aireml.jl).
# Simulates 3 data sets for each of 7 models, fits them with drmTMB, REML = TRUE, and writes the data,
# the trees and matrices, and one table of estimates.
#   Rscript gen_ref.R <outdir> <library holding drmTMB>
a <- commandArgs(TRUE); out <- a[1]
suppressPackageStartupMessages({library(drmTMB, lib.loc = a[2]); library(ape)})   # never another installed version
stopifnot(packageVersion("drmTMB") >= "0.9.0")
G <- 20L; m <- 5L; id <- sprintf("s%02d", rep(seq_len(G), each = m)); lev <- unique(id)
put <- function(x, f, ...) write.csv(format(x, digits = 17, trim = TRUE), file.path(out, f), quote = FALSE, ...)
set.seed(2065)
tree <- rcoal(G, tip.label = lev); tree$edge.length <- tree$edge.length / max(branching.times(tree))
write.tree(tree, file.path(out, "tree.nwk"), digits = 17); tree <- read.tree(file.path(out, "tree.nwk"))
W <- matrix(rnorm(2 * G * G), G); K <- cov2cor(tcrossprod(W)); dimnames(K) <- list(lev, lev)
# additive relationship matrix of a pedigree with 4 founders
A <- diag(G); dimnames(A) <- list(lev, lev)
for (i in 5:G) { s <- 1L + (i %% 4L); d <- if (i > 8L) i - 4L else 1L + ((i + 1L) %% 4L)
  A[i, 1:(i - 1)] <- A[1:(i - 1), i] <- (A[s, 1:(i - 1)] + A[d, 1:(i - 1)]) / 2; A[i, i] <- 1 + A[s, d] / 2 }
xy <- matrix(rnorm(2 * G), G, dimnames = list(lev, c("a", "b")))
D <- as.matrix(dist(xy)); S <- exp(-D / median(D[upper.tri(D)])) + 1e-6 * diag(G)
put(as.data.frame(K), "K.csv", row.names = FALSE); put(as.data.frame(A), "A.csv", row.names = FALSE)
put(as.data.frame(xy), "coords.csv", row.names = FALSE)
C <- list(phylo = vcv(tree)[lev, lev], relmat = K, animal = A, spatial = S)
term <- c(phylo = "phylo(1 | %s, tree = tree)", relmat = "relmat(1 | %s, K = K)",
          animal = "animal(1 | %s, A = A)", spatial = "spatial(1 | %s, coords = xy)")
ref <- list()
for (q in 1:2) for (kind in names(C)) if (q == 2 || kind != "phylo") for (seed in 1:3) {
  set.seed(1000 * q + 10 * match(kind, names(C)) + seed)
  x <- rnorm(G * m); U <- t(chol(C[[kind]])) %*% matrix(rnorm(2 * G), G); rownames(U) <- lev
  E <- matrix(rnorm(2 * G * m), ncol = 2) %*% matrix(c(0.7, 0, 0.2, 0.6), 2); U <- U %*% matrix(c(0.8, 0, 0.3, 0.6), 2)
  d <- data.frame(id = id, x = x, y1 = 0.5 + 0.3 * x + U[id, 1] + E[, 1], y2 = -0.2 + 0.4 * x + U[id, 2] + E[, 2])
  f <- sprintf("%s_q%d_s%d.csv", kind, q, seed); put(d, f, row.names = FALSE); d <- read.csv(file.path(out, f)); d$id <- factor(d$id, levels = lev)
  rhs <- sprintf(term[[kind]], if (q == 1) "id" else "p | id"); fm <- function(y) as.formula(paste(y, "~ x +", rhs))
  b <- if (q == 1) do.call(bf, list(fm("y1"), sigma = ~1)) else do.call(bf, list(mu1 = fm("y1"), mu2 = fm("y2"), sigma1 = ~1, sigma2 = ~1, rho12 = ~1))
  fit <- drmTMB(b, family = if (q == 1) gaussian() else biv_gaussian(), data = d, REML = TRUE, control = drm_control(optimizer_preset = "robust"))
  stopifnot(fit$estimator == "REML")          # the optimiser code is stored, not required to be 0
  s <- summary(fit); se <- s$coefficients[["std_error"]]
  g <- fit$obj$gr(fit$opt$par)
  v <- if (q == 1) c(b0 = fit$par$mu[[1]], b1 = fit$par$mu[[2]], sd = fit$sdpars$mu[[1]], sigma = exp(fit$par$sigma[[1]]), se0 = se[1], se1 = se[2]) else
    c(b10 = fit$par$mu1[[1]], b11 = fit$par$mu1[[2]], b20 = fit$par$mu2[[1]], b21 = fit$par$mu2[[2]], sd1 = fit$sdpars$mu[[1]], sd2 = fit$sdpars$mu[[2]],
      cor = fit$corpars[[kind]][[1]], sigma1 = exp(fit$par$sigma1[[1]]), sigma2 = exp(fit$par$sigma2[[1]]), rho12 = tanh(fit$par$rho12[[1]]),
      setNames(se, paste0("se", seq_along(se))))     # b10 b11 b20 b21 log(sigma1) log(sigma2) atanh(rho12)
  ref[[length(ref) + 1]] <- data.frame(kind, q, seed, quantity = c(names(v), "loglik", "maxgrad", "code"), value = c(v, as.numeric(logLik(fit)), max(abs(g)), fit$opt$convergence))
}
ref <- do.call(rbind, ref); ref$value <- format(ref$value, digits = 15, trim = TRUE)
write.csv(ref, file.path(out, "drmtmb_reference.csv"), row.names = FALSE, quote = FALSE)
cat("drmTMB", as.character(packageVersion("drmTMB")), "TMB", as.character(packageVersion("TMB")), R.version.string, "\n", file = file.path(out, "versions.txt"))
