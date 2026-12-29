# Run in this directory with drmTMB 0.9.0. The grouped panel is from #2088,
# originally checked at 99bb72f653ab9517475752b94b8da2b4022c4bb3.
library(drmTMB)
stopifnot(packageVersion("drmTMB") == "0.9.0")
options(digits = 17)

panel <- function(policy) {
    i <- seq_len(48)
    x <- ((i - 1) %% 6 - 2.5) / 3
    g <- (i - 1) %/% 6 + 1
    d <- data.frame(x, g = factor(g), y = .5 + .8*x + sin(2*g) + .3*cos(2*i))
    d$y[7] <- NA_real_
    fit <- drmTMB(bf(y ~ x + (1 | g)), data = d, family = gaussian(),
                  missing = miss_control(response = policy))
    points <- function(fun) {
        p <- fun(fit, seed = 74, nsim = 3)
        stopifnot(startsWith(p$labels$subtitle, "Conditional-model adequacy"))
        layers <- ggplot2::ggplot_build(p)$data
        xy <- layers[[5]][c("x", "y")]
        stopifnot(nrow(xy) == 47L, identical(xy$y, layers[[1]]$ymin),
                  identical(xy$y, layers[[1]]$ymax))
        if (identical(fun, worm_plot)) {
            trend <- lm(y ~ poly(x, 3, raw = TRUE), data = xy)
            stopifnot(max(abs(predict(trend, layers[[6]]) - layers[[6]]$y)) < 1e-12)
        }
        xy
    }
    q <- points(qq_plot)
    w <- points(worm_plot)
    stopifnot(identical(q$x, w$x), max(abs(q$y - q$x - w$y)) < 1e-12)
    data.frame(theoretical = q$x, sample = q$y, deviation = w$y)
}

ref <- panel("include")
stopifnot(isTRUE(all.equal(ref, panel("drop"), tolerance = 1e-12)))
write.table(ref, "conditional.tsv", row.names = FALSE, quote = FALSE, sep = "\t")
