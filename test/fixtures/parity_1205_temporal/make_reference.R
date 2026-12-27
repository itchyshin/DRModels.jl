# Generates reference.csv (and missx.csv) for test_parity_jo_temporal_listwise_corpairs_1205.jl.
# Reads only the committed CSVs in this directory. Run from this directory:
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript make_reference.R
suppressMessages(library(drmTMB))
TMB::openmp(1)
rd <- function(f) read.csv(f, stringsAsFactors = TRUE)
rows <- list()
add <- function(case, quantity, value = NA_real_, text = "") {
  rows[[length(rows) + 1L]] <<- data.frame(case = case, quantity = quantity,
    value = as.numeric(value), text = as.character(text), stringsAsFactors = FALSE)
}
add_coefs <- function(case, fit, se = TRUE) {
  cf <- summary(fit)$coefficients
  for (i in seq_len(nrow(cf))) {
    add(case, paste0("coef:", rownames(cf)[i]), cf[i, 1])
    if (se && is.finite(cf[i, 2])) add(case, paste0("se:", rownames(cf)[i]), cf[i, 2])
  }
}

## ---- jo_temporal_parameters ----------------------------------------------------
tp <- rd("temporal.csv")
tfit <- function(time, st) eval(substitute(
  drmTMB(bf(y ~ treatment + temporal(1 | id, time = TM, structure = ST), sigma ~ 1),
         family = gaussian(), data = tp), list(TM = as.name(time), ST = st)))
sigma_of <- function(fit) unique(round(predict(fit, dpar = "sigma", type = "response"), 12))

for (st in c("ar1", "ou", "homtoep")) {
  case <- paste0("tp_", st)
  fit <- tfit(if (st == "ou") "elapsed" else "occ", st)
  add(case, "logLik", as.numeric(logLik(fit)))
  add(case, "converged", as.numeric(is_converged(fit)))
  add_coefs(case, fit, se = (st == "ar1"))
  s <- sigma_of(fit); stopifnot(length(s) == 1L); add(case, "sigma", s)
  if (st != "homtoep") {
    sdv <- fit$sdpars$mu; add(case, "sd", sdv[[1]], names(sdv)[1])
    add(case, "label", NA_real_, sub("^temporal_sd: ", "", names(sdv)[1]))
  }
  if (st == "ar1") add(case, "phi", fit$corpars$temporal[[1]])
  if (st == "ou") add(case, "decay", fit$decaypars$temporal[[1]])
  if (st == "homtoep") {
    rho <- unname(fit$corpars$temporal)
    for (k in seq_along(rho)) add(case, sprintf("cor_lag%d", k), rho[k])
    ## partial autocorrelations by the Durbin-Levinson recursion on the reported lag correlations
    K <- length(rho); phi <- matrix(0, K, K); pac <- numeric(K)
    phi[1, 1] <- rho[1]; pac[1] <- rho[1]
    for (m in seq_len(K)[-1]) {
      num <- rho[m] - sum(phi[m - 1, seq_len(m - 1)] * rho[(m - 1):1])
      den <- 1 - sum(phi[m - 1, seq_len(m - 1)] * rho[seq_len(m - 1)])
      phi[m, m] <- num / den
      phi[m, seq_len(m - 1)] <- phi[m - 1, seq_len(m - 1)] - phi[m, m] * phi[m - 1, (m - 1):1]
      pac[m] <- phi[m, m]
    }
    for (k in seq_len(K)) add(case, sprintf("pac_lag%d", k), pac[k])
  }
}

## AR1 with an ordinary (1 | id) next to temporal(): deterministic series offsets so the
## (1 | id) SD is interior (on temporal.csv itself it sits on the zero boundary on both sides).
ti <- tp
ii <- as.integer(ti$id)
ti$y <- ti$y + 0.8 * sin(1.7 * ii) + 0.4 * cos(0.9 * ii)
write.csv(ti, "temporal_iid.csv", row.names = FALSE, quote = FALSE)
ti <- rd("temporal_iid.csv")
fit <- drmTMB(bf(y ~ treatment + (1 | id) + temporal(1 | id, time = occ, structure = "ar1"),
                 sigma ~ 1), family = gaussian(), data = ti)
add("tp_ar1_iid", "logLik", as.numeric(logLik(fit)))
add("tp_ar1_iid", "converged", as.numeric(is_converged(fit)))
add_coefs("tp_ar1_iid", fit)
s <- sigma_of(fit); stopifnot(length(s) == 1L); add("tp_ar1_iid", "sigma", s)
add("tp_ar1_iid", "sd_iid", fit$sdpars$mu[["(1 | id)"]])
tsd <- grep("^temporal_sd", names(fit$sdpars$mu), value = TRUE)
add("tp_ar1_iid", "sd", fit$sdpars$mu[[tsd]]); add("tp_ar1_iid", "phi", fit$corpars$temporal[[1]])

## ---- jo_drm_listwise -----------------------------------------------------------
mr <- rd("missresp.csv")
mx <- mr
mx$x[c(7, 44, 133, 190, 271)] <- NA   # row 44 also has a missing response
mx$z[c(12, 99, 250)] <- NA
mx$unused <- seq_len(nrow(mx)) %% 5   # not in the model: must not cause drops
mx$unused[c(1, 2, 3)] <- NA
write.csv(mx, "missx.csv", row.names = FALSE, quote = FALSE, na = "NA")
for (nm in c("missresp", "missx")) {
  d <- rd(paste0(nm, ".csv"))
  fit <- drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d)
  case <- paste0("lw_", nm)
  keep <- fit$missing_data$original_row
  stopifnot(identical(keep, which(complete.cases(d[, c("y", "x", "f", "z")]))))
  add(case, "n_rows_input", nrow(d)); add(case, "n_retained", length(keep))
  add(case, "nobs", nobs(fit)); add(case, "logLik", as.numeric(logLik(fit)))
  add(case, "retained_rows", NA_real_, paste(keep, collapse = ";"))
  add_coefs(case, fit)
}

## ---- jo_corpairs_data ----------------------------------------------------------
bv <- rd("biv.csv")
for (nm in c("rho_x", "rho_const")) {
  rhs <- if (nm == "rho_x") ~ x else ~ 1
  fit <- drmTMB(bf(mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = rhs),
                family = biv_gaussian(), data = bv)
  case <- paste0("cp_", nm)
  cp <- corpairs(fit)
  stopifnot(nrow(cp) == 1L)
  add(case, "logLik", as.numeric(logLik(fit)))
  add(case, "n_values", cp$n_values); add(case, "estimate", cp$estimate)
  add(case, "min", cp$min); add(case, "max", cp$max)
  add(case, "modelled", as.numeric(cp$modelled))
  add(case, "parameter", NA_real_, cp$parameter)
  add(case, "level", NA_real_, cp$level)
  add(case, "link_estimate", cp$link_estimate)
  rho <- predict(fit, dpar = "rho12", type = "response")
  for (i in seq_along(rho)) add(case, sprintf("rho12[%d]", i), rho[i])
}

ufit <- drmTMB(bf(y1 ~ x, sigma ~ 1), family = gaussian(), data = bv)
add("cp_univariate", "n_rows", nrow(corpairs(ufit)))

ref <- do.call(rbind, rows)
write.csv(ref, "reference.csv", row.names = FALSE)
cat("wrote", nrow(ref), "reference rows\n")
