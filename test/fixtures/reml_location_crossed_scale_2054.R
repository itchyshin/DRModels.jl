# drmTMB reference values for test/test_2054_reml_location_crossed_scale.jl (#2054).
# Run with drmTMB at 99bb72f653ab9517475752b94b8da2b4022c4bb3 (0.9.0):
#   DRMTMB_LIB=<library> Rscript reml_location_crossed_scale_2054.R
# The data are a formula of the row number (224 rows), so the Julia test rebuilds them without a file.
lib <- Sys.getenv("DRMTMB_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages(library(drmTMB))
i <- 0:223
k <- i %/% 8
gi <- i %% 8 + 1; hi <- k %% 14 + 1; ji <- (gi - 1 + k) %% 7 + 1
frac <- function(z) z - floor(z)
u1 <- frac((i + 1) * 0.7548776662466927); u2 <- frac((i + 1) * 0.5698402909980532)
e <- sqrt(-2 * log(u1)) * cos(2 * pi * u2)
x <- sin(0.73 * (i + 1))
bh <- 0.6 * cos(1.7 * (1:14)); ug <- c(.7, .55, .3, .1, -.2, -.35, -.6, -.5); wj <- 0.45 * sin(2.1 * (1:7))
y <- 0.4 + 0.5 * x + bh[hi] + exp(-0.5 + ug[gi] + wj[ji]) * e
d <- data.frame(y, x, g = paste0("t", gi), h = paste0("h", hi), j = paste0("j", ji), stringsAsFactors = TRUE)
tree <- ape::read.tree(text = paste0("(((t1:0.3,t2:0.3):0.3,(t3:0.4,t4:0.4):0.2):0.4,",
                                     "((t5:0.25,t6:0.25):0.45,(t7:0.5,t8:0.5):0.2):0.3);"))
forms <- list(
  phylo = bf(y ~ x + (1 | h), sigma ~ 1 + phylo(1 | g, tree = tree)),
  both = bf(y ~ x + (1 | h), sigma ~ 1 + (1 | j) + phylo(1 | g, tree = tree)),
  crossed = bf(y ~ x + (1 | h), sigma ~ 1 + (1 | g) + (1 | j)),
  crossed_x = bf(y ~ x + (1 | h), sigma ~ x + (1 | g) + (1 | j)))
num <- function(v) paste(sprintf("%.12g", v), collapse = ", ")
for (nm in names(forms)) {
  fit <- drmTMB(forms[[nm]], data = d, REML = TRUE,
                control = drm_control(optimizer = list(eval.max = 2000, iter.max = 2000, rel.tol = 1e-14)))
  stopifnot(fit$opt$convergence == 0, max(abs(fit$obj$gr(fit$opt$par))) < 1e-7)
  p <- fit$opt$par
  cat("\n", nm, "\n  logLik ", sprintf("%.12f", as.numeric(logLik(fit))),
      "\n  coef   ", num(c(coef(fit, "mu"), coef(fit, "sigma"))),
      "\n  se     ", num(sqrt(diag(vcov(fit)))),
      "\n  log sd ", names(p), num(p),
      "\n  se     ", num(sqrt(diag(solve(stats::optimHess(p, fit$obj$fn, fit$obj$gr))))),
      "\n  moved  ", sprintf("%.12f", -fit$obj$fn(p + c(.1, -.2, .15)[seq_along(p)])),
      "\n  icc    ", tryCatch({icc(fit); "reported"}, error = conditionMessage), "\n")
}
