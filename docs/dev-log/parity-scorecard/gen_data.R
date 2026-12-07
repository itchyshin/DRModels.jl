# Simulate all parity datasets with fixed seeds; write CSV + aux files to <outdir>.
args <- commandArgs(TRUE); out <- if (length(args)) args[1] else "data"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressMessages(library(ape))
wr <- function(d, f) write.csv(d, file.path(out, f), row.names = FALSE, quote = FALSE)
plg <- function(x) 1 / (1 + exp(-x))
set.seed(20261203)
## ---- main: iid grouped data, many response families ----------------------
n <- 300; G <- 25; H <- 8
g <- sample(sprintf("g%02d", 1:G), n, TRUE); h <- sample(sprintf("h%d", 1:H), n, TRUE)
x <- rnorm(n); z <- rnorm(n); f <- sample(c("a", "b"), n, TRUE)
ug <- setNames(rnorm(G, 0, .5), sprintf("g%02d", 1:G)); uh <- setNames(rnorm(H, 0, .3), sprintf("h%d", 1:H))
re <- ug[g] + uh[h]; fb <- as.numeric(f == "b")
eta <- 0.3 + 0.5 * x + 0.3 * fb + re
yg   <- rnorm(n, eta, exp(-0.3 + 0.3 * z))
ys   <- eta + exp(-0.4) * rt(n, 5)
d0 <- rnorm(n); d1 <- rnorm(n); del <- 0.7
ysk  <- eta + exp(-0.2) * (del * abs(d0) + sqrt(1 - del^2) * d1)
yln  <- exp(0.3 * eta + 0.3 + exp(-1) * rnorm(n))
ygam <- rgamma(n, shape = 1 / 0.5^2, scale = exp(0.3 * eta + 1) * 0.5^2)
rtw <- function(mu, phi, p) { sapply(mu, function(m) { lam <- m^(2 - p) / (phi * (2 - p)); N <- rpois(1, lam)
  if (N == 0) 0 else rgamma(1, shape = N * (2 - p) / (p - 1), scale = phi * (p - 1) * m^(p - 1)) }) }
ytw  <- rtw(exp(0.3 * eta + 0.5), 1, 1.5)
mu_c <- exp(0.5 + 0.4 * x + 0.5 * fb + re)
ypo  <- rpois(n, mu_c)
ynb  <- rnbinom(n, mu = mu_c, size = 2)
yzip <- ifelse(runif(n) < plg(-1 + 0.5 * z), 0L, ypo)
yznb <- ifelse(runif(n) < plg(-1 + 0.5 * z), 0L, ynb)
rtrunc <- function(mu, size) sapply(mu, function(m) { repeat { v <- if (is.null(size)) rpois(1, m) else rnbinom(1, mu = m, size = size); if (v > 0) return(v) } })
ytnb <- rtrunc(mu_c, 2); ytp <- rtrunc(mu_c, NULL)
yhnb <- ifelse(runif(n) < plg(-0.5 + 0.5 * z), 0L, ytnb)
trials <- sample(8:20, n, TRUE)
pbin <- plg(-0.2 + 0.6 * x + 0.4 * fb + re)
ybin <- rbinom(n, trials, pbin); fail <- trials - ybin
ybin01 <- rbinom(n, 1, pbin)
phi_bb <- 6; ybb <- rbinom(n, trials, rbeta(n, pbin * phi_bb, (1 - pbin) * phi_bb)); failbb <- trials - ybb
pb <- plg(0.2 + 0.5 * x + 0.3 * fb + re)
ybeta <- pmin(pmax(rbeta(n, pb * 8, (1 - pb) * 8), 1e-4), 1 - 1e-4)
u <- runif(n); yzob <- ifelse(u < 0.08, 0, ifelse(u > 0.92, 1, ybeta))
lat <- 0.8 * x + 0.4 * fb + re + rlogis(n)
yord <- as.integer(cut(lat, c(-Inf, -1, 0.3, 1.5, Inf)))
zg <- as.numeric(tapply(z, g, mean)[g])
wts <- round(runif(n, 0.5, 2), 3)
off <- round(runif(n, -0.3, 0.3), 3)
main <- data.frame(y = yg, x, z, f, g, h, ys, ysk, yln, ygam, ytw, ypo, ynb, yzip, yznb, ytnb, ytp, yhnb,
  trials, zg, ybin, fail, ybin01, ybb, failbb, ybeta, yzob, yord, wts, off)
wr(main, "main.csv")
## new data for predict
nd <- data.frame(x = c(-1, 0, 1, 0.5), z = c(0.5, 0, -0.5, 1), f = c("a", "b", "a", "b"))
wr(nd, "newdata.csv")
## ---- bivariate -------------------------------------------------------------
nb <- 300; xb <- rnorm(nb); zb <- rnorm(nb); rho <- tanh(0.5 + 0.4 * xb)
e1 <- rnorm(nb); e2 <- rho * e1 + sqrt(1 - rho^2) * rnorm(nb)
y1 <- 0.5 + 0.6 * xb + exp(-0.2 + 0.2 * zb) * e1; y2 <- -0.3 + 0.4 * xb + exp(-0.4) * e2
biv <- data.frame(y1, y2, x = xb, z = zb, l1 = exp(0.3 * y1), l2 = exp(0.3 * y2),
  t1 = y1 + 0.3 * rt(nb, 5), t2 = y2 + 0.3 * rt(nb, 5), grp = sample(sprintf("g%02d", 1:20), nb, TRUE))
wr(biv, "biv.csv")
## ---- phylogeny: 40 species x 3 ---------------------------------------------
sp <- 40; tr <- rcoal(sp); tr$tip.label <- sprintf("s%02d", 1:sp)
write.tree(tr, file.path(out, "tree.nwk"))
Cm <- vcv(tr, corr = TRUE)
up <- as.numeric(MASS::mvrnorm(1, rep(0, sp), 0.6^2 * Cm)); names(up) <- tr$tip.label
species <- rep(tr$tip.label, each = 3); np <- length(species)
xp <- rnorm(np); zp <- rnorm(np); rp <- up[species]
fbp <- sample(0:1, np, TRUE)
ph <- data.frame(species, x = xp, z = zp, fb = fbp,
  y = rnorm(np, 0.3 + 0.5 * xp + rp, exp(-0.3 + 0.2 * zp)),
  ypo = rpois(np, exp(0.5 + 0.3 * xp + rp)), ynb = rnbinom(np, mu = exp(0.5 + 0.3 * xp + rp), size = 2),
  ygam = rgamma(np, shape = 4, scale = exp(0.5 + 0.3 * xp + rp) / 4),
  yln = exp(0.3 * (0.3 + 0.5 * xp + rp) + exp(-1) * rnorm(np)),
  ybeta = { p <- plg(0.2 + 0.4 * xp + rp); pmin(pmax(rbeta(np, p * 8, (1 - p) * 8), 1e-4), 1 - 1e-4) },
  trials = 12L)
ph$ybin <- rbinom(np, 12, plg(-0.2 + 0.4 * xp + rp)); ph$fail <- 12L - ph$ybin
ph$spz <- as.numeric(as.integer(sub("s", "", ph$species)) %% 2)
wr(ph, "phylo.csv")
## ---- relmat / animal ---------------------------------------------------------
ni <- 30; W <- matrix(rnorm(ni * 6), ni); Kr <- cov2cor(tcrossprod(W) / 6 + diag(0.3, ni))
ids <- sprintf("i%02d", 1:ni); dimnames(Kr) <- list(ids, ids)
write.csv(Kr, file.path(out, "K.csv"), quote = FALSE)
ur <- as.numeric(MASS::mvrnorm(1, rep(0, ni), 0.6^2 * Kr)); names(ur) <- ids
idr <- rep(ids, each = 4); nr <- length(idr); xr <- rnorm(nr); zr <- rnorm(nr); rr <- ur[idr]
rm_ <- data.frame(id = idr, x = xr, z = zr, y = rnorm(nr, 0.3 + 0.5 * xr + rr, exp(-0.3 + 0.2 * zr)),
  ypo = rpois(nr, exp(0.5 + 0.3 * xr + rr)), ynb = rnbinom(nr, mu = exp(0.5 + 0.3 * xr + rr), size = 2),
  ygam = rgamma(nr, shape = 4, scale = exp(0.5 + 0.3 * xr + rr) / 4))
wr(rm_, "relmat.csv")
## ---- spatial ---------------------------------------------------------------
ns <- 40; co <- cbind(lon = runif(ns, 0, 10), lat = runif(ns, 0, 10)); sites <- sprintf("p%02d", 1:ns)
rownames(co) <- sites; wr(data.frame(site = sites, co), "coords.csv")
Ds <- as.matrix(dist(co)); m <- median(Ds[Ds > 0]); Ks <- exp(-Ds / m) + 1e-6 * diag(ns)
us <- as.numeric(MASS::mvrnorm(1, rep(0, ns), 0.6^2 * Ks)); names(us) <- sites
site <- rep(sites, each = 3); nss <- length(site); xs <- rnorm(nss); zs <- rnorm(nss); rs <- us[site]
sp_ <- data.frame(site, x = xs, z = zs, y = rnorm(nss, 0.3 + 0.5 * xs + rs, exp(-0.3 + 0.2 * zs)),
  ypo = rpois(nss, exp(0.5 + 0.3 * xs + rs)), ynb = rnbinom(nss, mu = exp(0.5 + 0.3 * xs + rs), size = 2),
  ygam = rgamma(nss, shape = 4, scale = exp(0.5 + 0.3 * xs + rs) / 4))
sp_$ybin <- rbinom(nss, 12, plg(-0.2 + 0.4 * xs + rs)); sp_$fail <- 12L - sp_$ybin
wr(sp_, "spatial.csv")
## ---- temporal panel ----------------------------------------------------------
ni <- 30; nt <- 6; rhot <- 0.6
tp <- do.call(rbind, lapply(1:ni, function(i) { e <- as.numeric(arima.sim(list(ar = rhot), nt, sd = sqrt(1 - rhot^2) * 0.7))
  data.frame(id = sprintf("t%02d", i), occ = 1:nt, elapsed = (1:nt) * 1.0, x = rnorm(nt), eps = e) }))
tp$y <- 0.3 + 0.5 * tp$x + tp$eps + rnorm(nrow(tp), 0, 0.5)
tp$treatment <- rep(sample(c("c", "t"), ni, TRUE), each = nt)
tp$eps <- NULL; wr(tp, "temporal.csv")
## ---- meta-analysis -----------------------------------------------------------
k <- 60; mod <- rnorm(k); vi <- round(runif(k, 0.02, 0.2), 4)
yi <- 0.2 + 0.3 * mod + rnorm(k, 0, exp(-1 + 0.3 * mod)) + rnorm(k, 0, sqrt(vi))
meta <- data.frame(yi, vi, mod, study = sprintf("st%02d", 1:k), grp = sample(sprintf("g%02d", 1:12), k, TRUE))
wr(meta, "meta.csv")
## ---- missing predictor -------------------------------------------------------
xm <- rnorm(n); ym <- 0.3 + 0.6 * xm + 0.4 * z + rnorm(n, 0, .6); xm_obs <- xm; xm_obs[sample(n, 45)] <- NA
wr(data.frame(y = ym, x = xm_obs, z), "miss.csv")
## ---- missing response (Gaussian) ---------------------------------------------
m2 <- main[, c("y", "x", "z", "f")]; m2$y[sample(n, 30)] <- NA; wr(m2, "missresp.csv")
## ---- extra phylo columns: second response (q2) and 4-axis coevolution responses ----
ph <- read.csv(file.path(out, "phylo.csv"))
ph$y2 <- 0.2 + 0.3 * ph$x + 0.5 * up[ph$species] / 0.6 * 0.6 + rnorm(nrow(ph), 0, 0.6)
Sa <- diag(c(.8, .7, .4, .4)) %*% matrix(c(1, .6, 0, 0, .6, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1), 4) %*% diag(c(.8, .7, .4, .4))
Aq <- t(chol(Cm)) %*% matrix(rnorm(sp * 4), sp, 4) %*% chol(Sa); ix <- match(ph$species, tr$tip.label)
ph$c1 <- rnorm(nrow(ph), 2 + 0.5 * ph$x + Aq[ix, 1], exp(-0.7 + Aq[ix, 3]))
ph$c2 <- rnorm(nrow(ph), -1 + 0.3 * ph$x + Aq[ix, 2], exp(-0.5 + Aq[ix, 4]))
wr(ph, "phylo.csv")
## ---- slope: Poisson with a TRUE correlated random slope (appended last: own seed, so no other dataset moves) ----
set.seed(20261204)
Gs <- 40; ns <- 400
gs <- sample(sprintf("g%02d", 1:Gs), ns, TRUE); xs <- rnorm(ns); fs <- sample(c("a", "b"), ns, TRUE)
Ls <- t(chol(matrix(c(0.5^2, 0.4 * 0.5 * 0.4, 0.4 * 0.5 * 0.4, 0.4^2), 2)))
Us <- t(Ls %*% matrix(rnorm(2 * Gs), 2)); rownames(Us) <- sprintf("g%02d", 1:Gs)
ypo_s <- rpois(ns, exp(0.5 + 0.3 * xs + 0.4 * (fs == "b") + Us[gs, 1] + Us[gs, 2] * xs))
wr(data.frame(ypo = ypo_s, x = xs, f = fs, g = gs), "slope.csv")
## ---- uniforms for randomised quantile residuals (appended last: own seed) ----
## R's randomised quantile residuals draw runif(n) once after set.seed(1); Julia replays these exact uniforms.
set.seed(1)
wr(data.frame(u = runif(300)), "unif_seed1.csv")
## ---- main2: second fixture with unbalanced groups (appended last: own seed, so no other dataset moves) ----
set.seed(20261207)
n2 <- 240; G2 <- 12; pg <- (1:G2)^1.5 / sum((1:G2)^1.5)
g2 <- sprintf("k%02d", sample(1:G2, n2, TRUE, prob = pg))
x2 <- rnorm(n2, 0.2, 1.2); z2 <- rnorm(n2); f2 <- sample(c("a", "b"), n2, TRUE, prob = c(0.7, 0.3)); fb2 <- as.numeric(f2 == "b")
u2 <- setNames(rnorm(G2, 0, 0.6), sprintf("k%02d", 1:G2)); s2 <- setNames(rnorm(G2, 0, 0.25), sprintf("k%02d", 1:G2))
eta2 <- -0.2 + 0.4 * x2 - 0.5 * fb2 + u2[g2] + s2[g2] * x2
mu2c <- exp(0.8 + 0.3 * x2 - 0.4 * fb2 + u2[g2]); p2 <- plg(0.3 - 0.5 * x2 + 0.6 * fb2 + u2[g2]); tr2 <- sample(5:15, n2, TRUE)
yb2 <- rbinom(n2, tr2, p2); pbeta2 <- plg(-0.3 + 0.4 * x2 + 0.2 * fb2 + u2[g2])
main2 <- data.frame(y = rnorm(n2, eta2, exp(-0.1 + 0.25 * z2)), x = x2, z = z2, f = f2, g = g2,
  yln = exp(0.2 + 0.3 * eta2 + exp(-0.8 + 0.2 * z2) * rnorm(n2)),
  ygam = rgamma(n2, shape = 1 / 0.6^2, scale = exp(0.5 + 0.3 * eta2) * 0.6^2),
  ypo = rpois(n2, mu2c), ynb = rnbinom(n2, mu = mu2c, size = 1.5), ybin = yb2, fail = tr2 - yb2,
  ybeta = pmin(pmax(rbeta(n2, pbeta2 * 12, (1 - pbeta2) * 12), 1e-4), 1 - 1e-4),
  yord = as.integer(cut(0.7 * x2 - 0.3 * fb2 + u2[g2] + rlogis(n2), c(-Inf, -1.2, 0, 1, Inf))))
## extra main2 columns, drawn after the columns above so those stay identical (batch 2, 7 Dec)
h2 <- sprintf("m%d", sample(1:6, n2, TRUE, prob = c(0.35, 0.25, 0.15, 0.1, 0.1, 0.05))); uh2 <- setNames(rnorm(6, 0, 0.4), sprintf("m%d", 1:6))
main2$h <- h2; main2$zg <- as.numeric(tapply(z2, g2, mean)[g2])
main2$yc <- rnorm(n2, eta2 + uh2[h2], exp(-0.1 + 0.25 * z2))
main2$ypoc <- rpois(n2, mu2c * exp(uh2[h2]))
main2$ytw <- rtw(exp(0.3 * eta2 + 0.4), 1.2, 1.6)
u2z <- runif(n2); main2$yzob <- ifelse(u2z < 0.1, 0, ifelse(u2z > 0.94, 1, main2$ybeta))
bb2 <- rbinom(n2, tr2, rbeta(n2, p2 * 5, (1 - p2) * 5)); main2$ybb <- bb2; main2$failbb <- tr2 - bb2
bc2 <- rbinom(n2, tr2, plg(qlogis(p2) + uh2[h2])); main2$ybinc <- bc2; main2$failc <- tr2 - bc2
wr(main2, "main2.csv")
## ---- biv2: second bivariate fixture (batch 3; appended last with its own seed, so no other dataset moves) ----
set.seed(20261208)
## biv2: n = 220, rho12 falling in x, different scales
nb2 <- 220; xb2 <- rnorm(nb2, 0.3); zb2 <- rnorm(nb2); rho2 <- tanh(-0.3 - 0.5 * xb2)
e12 <- rnorm(nb2); e22 <- rho2 * e12 + sqrt(1 - rho2^2) * rnorm(nb2)
y12 <- -0.2 + 0.4 * xb2 + exp(0.1 + 0.25 * zb2) * e12; y22 <- 0.6 - 0.3 * xb2 + exp(-0.6) * e22
wr(data.frame(y1 = y12, y2 = y22, x = xb2, z = zb2, l1 = exp(0.3 * y12), l2 = exp(0.3 * y22)), "biv2.csv")
cat("data written to", out, "\n")
