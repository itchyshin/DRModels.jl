# drmTMB 0.9.0: REML profile intervals quoted in test/test_reml_objective_all.jl
library(drmTMB); cat(as.character(packageVersion("drmTMB")), "\n")
set.seed(4); G <- 15; n <- G*5; g <- rep(1:G, each=5); x <- rnorm(n); u <- rnorm(G); e <- rnorm(n)
y <- x + u[g] + e; y2 <- 0.5*x + 0.5*u[g] + rnorm(G)[g] + rnorm(n)
d <- data.frame(y, y2, x, g=factor(sprintf("g%02d", g))); write.csv(d, "data.csv", row.names=FALSE)
sh <- function(f) { print(logLik(f), digits=10); t <- as.data.frame(profile_targets(f)); print(names(t)); r <- try(confint(f, parm=subset(t, profile_ready)$parm, method="profile")); print(as.data.frame(r)[, c('parm','lower','upper')], digits=8) }
sh(drmTMB(bf(y ~ x + (1|g), sigma ~ 1), data=d, REML=TRUE))
sh(drmTMB(bf(mu1 = y ~ x + (1|p|g), mu2 = y2 ~ x + (1|p|g), sigma1 = ~1, sigma2 = ~1, rho12 = ~1), family=biv_gaussian(), data=d, REML=TRUE))
