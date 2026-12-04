suppressMessages(library(drmTMB))
d <- read.csv("~/drm-mij-1204/data/main.csv"); d$g <- factor(d$g); d$h <- factor(d$h); d$f <- factor(d$f)
fit <- drmTMB(bf(y ~ x + f + (1 | g), sigma ~ 1 + (1 | h)), family = gaussian(), data = d)
print(summary(fit)); print(coef(fit)); print(logLik(fit)); print(fit$opt$convergence)
