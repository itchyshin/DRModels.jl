# Run from the repository root with the pinned drmTMB source installed.
# Rscript test/fixtures/gaussian_meta_zero_weights/make_r.R
stopifnot(as.character(packageVersion("drmTMB")) == "0.9.0")
library(drmTMB)
fixture <- "test/fixtures/gaussian_meta_zero_weights"
d <- read.csv(file.path(fixture, "data.csv"))
formula <- bf(y ~ meta_V(V = v), sigma ~ z)
control <- drm_control(keep_tmb_object = TRUE)
at <- list("fixef:mu:(Intercept)" = 0,
           "fixef:sigma:(Intercept)" = 0,
           "fixef:sigma:z" = 0.5)
weighted <- drmTMB(formula, gaussian(), data = d, weights = w,
                   control = control, engine = "tmb")
dropped <- drmTMB(formula, gaussian(), data = d[d$w > 0, ],
                  control = control, engine = "tmb")
reference <- data.frame(
  weighted = objective_at(weighted, at = at),
  dropped = objective_at(dropped, at = at)
)
stopifnot(all(is.finite(unlist(reference))),
          abs(reference$weighted - reference$dropped) < 1e-10)
write.table(reference, file.path(fixture, "r_reference.tsv"), sep = "\t",
            row.names = FALSE, quote = FALSE)
print(reference, digits = 17)
