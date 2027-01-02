# From this directory run Rscript --vanilla generate.R with drmTMB 0.9.0.
# Target revision 99bb72f653ab9517475752b94b8da2b4022c4bb3 (#2080).
# The archive build reports GitSHA NA. Its four full-grid estimates
# reproduced the earlier reference fits for that revision exactly.
# Reference environment used R 4.5.3, TMB 1.9.27 and ape 5.8-1.
library(drmTMB)
stopifnot(packageVersion("drmTMB") == "0.9.0")

# Unequal heights (2 and 0.7) distinguish tip covariances from correlations.
hosts <- ape::read.tree(text = "((h1:1,h2:1):1,(h3:1,h4:1):1);")
partners <- ape::read.tree(text = "((p1:0.4,p2:0.4):0.3,(p3:0.4,p4:0.4):0.3);")
grid <- expand.grid(host = hosts$tip.label, partner = partners$tip.label,
                    stringsAsFactors = FALSE, KEEP.OUT.ATTRS = FALSE)
covariance <- kronecker(ape::vcv.phylo(partners), ape::vcv.phylo(hosts))
pair <- rep(seq_len(nrow(grid)), each = 3L)
effect <- drop(t(chol(covariance)) %*% sin(1.73 * seq_len(nrow(grid))))[pair]
i <- seq_along(pair)
x <- sin(0.37 * i)
z <- cos(0.29 * i)
wave <- cos(1.13 * i)
location <- 0.31 + 0.43 * x
full <- data.frame(row = i, grid[pair, ], x, z,
                   varying = location + 0.6 * effect + 0.24 * exp(0.4 * z) * wave,
                   slope = location + 0.75 * x * effect + 0.24 * wave,
                   row.names = NULL)
set.seed(7619)
full$poisson <- rpois(length(i), exp(1.5 + 0.27 * x + effect))
set.seed(4217)
full$nb2 <- rnbinom(length(i), mu = exp(1.7 + 0.3 * x + effect), size = 2.2)
full$poisson[c(4, 15)] <- NA
full$nb2[c(9, 27)] <- NA

# Keep the original row identifiers after dropping p4 and permuting the rows.
set.seed(2080)
partial <- full[sample(which(full$partner != "p4")), ]
partial$varying[partial$row %in% c(3, 14)] <- NA
partial$slope[partial$row %in% c(8, 25)] <- NA
inputs <- list(full = full, subset = partial)
fresh <- data.frame(host = c("h3", "h1", "h2", "h4"),
                    partner = c("p2", "p3", "p1", "p2"),
                    x = c(-0.82, 0.13, 0.51, 1.1), z = c(-0.4, 0.2, 0.7, -0.1))

forms <- list(
  varying = bf(varying ~ x + phylo_interaction(1 | host:partner, tree1 = hosts, tree2 = partners),
               sigma ~ z),
  slope = bf(slope ~ x + phylo_interaction(0 + x | host:partner, tree1 = hosts, tree2 = partners),
             sigma ~ 1),
  poisson = bf(poisson ~ x + phylo_interaction(1 | host:partner, tree1 = hosts, tree2 = partners)),
  nb2 = bf(nb2 ~ x + phylo_interaction(1 | host:partner, tree1 = hosts, tree2 = partners),
           sigma ~ 1)
)
families <- list(varying = gaussian(), slope = gaussian(), poisson = poisson(), nb2 = nbinom2())

expected <- training <- predictions <- list()
for (case in names(inputs)) {
  data <- inputs[[case]]
  for (model in names(forms)) {
    fit <- drmTMB(forms[[model]], family = families[[model]], data = data)
    b <- coef(fit)
    parameters <- summary(fit)$parameters
    sd <- parameters$estimate[grepl("phylo_interaction", parameters$term, fixed = TRUE)]
    rows <- data$row[!is.na(data[[model]])]
    conditional <- fitted(fit)
    population <- predict(fit, newdata = fresh, dpar = "mu", type = "response")
    stopifnot(length(sd) == 1L, length(b$mu) == 2L,
              length(rows) == nobs(fit), length(conditional) == nobs(fit),
              all(is.finite(c(sd, unlist(b), logLik(fit), conditional, population))))
    key <- paste(case, model)
    expected[[key]] <- data.frame(
      case, model, nobs = nobs(fit), loglik = as.numeric(logLik(fit)),
      mu0 = b$mu[1], mu_x = b$mu[2],
      sigma0 = if (model == "poisson") NA_real_ else b$sigma[1],
      sigma_z = if (model == "varying") b$sigma[2] else NA_real_, sd,
      row.names = NULL
    )
    training[[key]] <- data.frame(case, model, row = rows, fitted = conditional)
    predictions[[key]] <- data.frame(case, model, fresh, predicted = population)
  }
}

save_table <- function(tables, file) {
  tab <- do.call(rbind, tables)
  for (col in names(tab)[vapply(tab, is.double, logical(1))]) {
    tab[[col]] <- sprintf("%.17g", tab[[col]])
  }
  write.table(tab, file, sep = "\t", quote = FALSE, row.names = FALSE)
}
save_table(lapply(names(inputs), function(case) data.frame(case, inputs[[case]])), "data.tsv")
save_table(expected, "expected.tsv")
save_table(training, "fitted.tsv")
save_table(predictions, "fresh.tsv")
