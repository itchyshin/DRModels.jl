# parity_uncited_sd.R -- native-vs-Julia same-target comparison for the
# previously UNCITED SD-regression bridge capabilities on drmTMB's
# `docs/design/parity-scoreboard.md` (job 37, 2027-01-01).
#
# Follows the exact append-or-replace-by-`cell_id` contract of
# `tools/parity_ranef.R` on `docs/dev-log/evidence/parity-classc.tsv`:
#   - compares EVERY coefficient block (`mu`, `sigma` when present, and every
#     `sd(...)` dpar) plus `logLik` at `tol = 1e-4`, requiring convergence
#     (`opt$convergence == 0L`) on BOTH `engine = "tmb"` and `engine = "julia"`;
#   - reports fixed-effect Wald SE agreement separately in `note` at
#     `se_rel_tol = 1e-3` (when both engines return finite SEs);
#   - records pre-Julia registered-gate refusals (`REFUSED_BY_DRMTMB`) with a
#     live positive control on the same engine;
#   - stamps `drmtmb_code_hash` from the installed `drmTMB` build.
#
# Usage (from the DRModels.jl checkout):
#   DRM_JL_PATH=$PWD DRM_JL_PHYLO_PATH=$PWD OPENBLAS_NUM_THREADS=1 \
#     Rscript tools/parity_uncited_sd.R

suppressMessages(library(drmTMB))
stopifnot(requireNamespace("ape", quietly = TRUE))

tol <- 1e-4
se_rel_tol <- 1e-3
out_path <- "docs/dev-log/evidence/parity-classc.tsv"

one_line <- function(x) {
  txt <- trimws(paste(x, collapse = " "))
  txt <- gsub("\u2716", "x", txt)
  txt <- gsub("\u2139", "i", txt)
  txt <- iconv(txt, from = "UTF-8", to = "ASCII", sub = " ")
  gsub("\\s+", " ", trimws(txt))
}

se_of <- function(fit) {
  tryCatch({
    V <- as.matrix(vcov(fit))
    v <- diag(V)
    if (!length(v) || any(!is.finite(v))) return(NULL)
    se <- ifelse(v > 0, sqrt(v), NA_real_)
    names(se) <- sub(":", "_", rownames(V), fixed = TRUE)
    se
  }, error = function(e) NULL)
}

fmt_se <- function(x) {
  if (is.null(x)) "NA" else paste(sprintf("%.6g", x), collapse = ";")
}

empty_row <- function(capability_id, cell_id, label) {
  list(
    capability_id = capability_id, cell_id = cell_id, label = label,
    status = NA_character_, max_abs_coef_diff = NA_real_,
    loglik_tmb = NA_real_, loglik_julia = NA_real_, loglik_diff = NA_real_,
    max_abs_se_diff = NA_real_, max_rel_se_diff = NA_real_,
    se_tmb = "NA", se_julia = "NA", tolerance = tol, note = ""
  )
}

report <- function(res) {
  cat(sprintf(
    "%-34s %-34s %-18s coef=%.3e ll=%.3e\n",
    res$capability_id, res$cell_id, res$status,
    res$max_abs_coef_diff, res$loglik_diff
  ))
  if (nzchar(res$note)) {
    cat("    note: ", substr(res$note, 1L, 340L), "\n", sep = "")
  }
  as.data.frame(res, stringsAsFactors = FALSE)
}

run_sd_cell <- function(capability_id, cell_id, label, form, fam, dat, dpars,
                        fit_se = TRUE) {
  res <- empty_row(capability_id, cell_id, label)
  ft <- tryCatch(
    suppressWarnings(drmTMB(
      form, family = fam, data = dat, engine = "tmb",
      control = drm_control(se = isTRUE(fit_se))
    )),
    error = function(e) {
      res$note <<- one_line(paste0("native: ", conditionMessage(e)))
      NULL
    }
  )
  fj <- tryCatch(
    suppressWarnings(drmTMB(form, family = fam, data = dat, engine = "julia")),
    error = function(e) {
      res$note <<- one_line(paste(res$note, paste0("julia: ", conditionMessage(e))))
      NULL
    }
  )
  if (is.null(ft)) {
    res$status <- "NATIVE_FAILED"
    return(report(res))
  }
  if (is.null(fj)) {
    res$status <- "JULIA_FAILED"
    return(report(res))
  }

  conv_t <- isTRUE(ft$opt$convergence == 0L)
  conv_j <- isTRUE(fj$opt$convergence == 0L)

  block_diffs <- numeric(length(dpars))
  names(block_diffs) <- dpars
  n_coefs <- 0L
  name_ok <- TRUE
  for (dp in dpars) {
    ct <- tryCatch(coef(ft, dpar = dp), error = function(e) NULL)
    cj <- tryCatch(coef(fj, dpar = dp), error = function(e) NULL)
    if (is.null(ct) || is.null(cj) || !identical(names(ct), names(cj))) {
      name_ok <- FALSE
      block_diffs[[dp]] <- NA_real_
    } else {
      block_diffs[[dp]] <- max(abs(unname(ct) - unname(cj)))
      n_coefs <- n_coefs + length(ct)
    }
  }
  res$max_abs_coef_diff <- if (name_ok) max(block_diffs) else NA_real_
  res$loglik_tmb <- as.numeric(logLik(ft))
  res$loglik_julia <- as.numeric(logLik(fj))
  res$loglik_diff <- abs(res$loglik_tmb - res$loglik_julia)

  st <- if (isTRUE(fit_se)) se_of(ft) else NULL
  sj <- se_of(fj)
  res$se_tmb <- fmt_se(st)
  res$se_julia <- fmt_se(sj)
  se_verdict <- "SE_NOT_COMPARED (vcov unavailable on one engine)"
  if (!is.null(st) && !is.null(sj)) {
    common <- intersect(names(st), names(sj))
    if (length(common)) {
      d <- abs(st[common] - sj[common])
      if (all(is.finite(d))) {
        res$max_abs_se_diff <- max(d)
        res$max_rel_se_diff <- max(d / pmax(abs(st[common]), abs(sj[common])))
        se_verdict <- sprintf(
          "%s (%d name-matched SE(s), max rel %.3e vs bar %.0e)",
          if (res$max_rel_se_diff < se_rel_tol) "SE_PASS" else "SE_FAIL",
          length(common), res$max_rel_se_diff, se_rel_tol
        )
      }
    }
  }

  block_summary <- paste(
    sprintf("%s=%.3e", names(block_diffs), block_diffs),
    collapse = ", "
  )
  agree <- conv_t && conv_j && name_ok &&
    is.finite(res$max_abs_coef_diff) && res$max_abs_coef_diff < tol &&
    is.finite(res$loglik_diff) && res$loglik_diff < tol
  res$status <- if (!conv_t || !conv_j) {
    "NON_CONVERGED"
  } else if (agree) {
    "PARITY_PASS"
  } else {
    "PARITY_FAIL"
  }
  res$note <- one_line(sprintf(
    "conv=(tmb:%d,julia:%d); %d coef(s) across [%s]; %s",
    as.integer(ft$opt$convergence), as.integer(fj$opt$convergence),
    n_coefs, block_summary, se_verdict
  ))
  report(res)
}

run_refusal_cell <- function(capability_id, cell_id, label, refused_expr,
                             control_expr, control_desc) {
  caller_env <- parent.frame()
  res <- empty_row(capability_id, cell_id, label)
  got <- tryCatch(
    { eval(refused_expr, envir = caller_env); NULL },
    error = function(e) one_line(conditionMessage(e))
  )
  ctl <- tryCatch(
    {
      fit <- suppressWarnings(eval(control_expr, envir = caller_env))
      conv_code <- as.integer(fit$opt$convergence)
      conv_ok <- isTRUE(conv_code == 0L)
      is_conv <- isTRUE(is_converged(fit))
      ll_val <- as.numeric(logLik(fit))
      if (!conv_ok || !is_conv) {
        sprintf(
          "CONTROL_NOT_CONVERGED: conv=%d, is_converged=%s, ll=%.6f",
          conv_code, as.character(is_conv), ll_val
        )
      } else {
        sprintf(
          "control fitted (conv=%d, is_converged=TRUE, ll=%.6f)",
          conv_code, ll_val
        )
      }
    },
    error = function(e) paste0("CONTROL_FAILED: ", one_line(conditionMessage(e)))
  )
  if (is.null(got)) {
    res$status <- "NOT_REFUSED"
    res$note <- "expected pre-Julia refusal did not fire"
  } else if (grepl("^CONTROL_NOT_CONVERGED:", ctl)) {
    res$status <- "CONTROL_NOT_CONVERGED"
    res$note <- one_line(sprintf(
      "refusal: %s || positive control (%s): %s",
      got, control_desc, ctl
    ))
  } else if (grepl("^CONTROL_FAILED:", ctl)) {
    res$status <- "CONTROL_FAILED"
    res$note <- one_line(sprintf(
      "refusal: %s || positive control (%s): %s",
      got, control_desc, ctl
    ))
  } else {
    res$status <- "REFUSED_BY_DRMTMB"
    res$note <- one_line(sprintf(
      "refusal: %s || positive control (%s): %s",
      got, control_desc, ctl
    ))
  }
  report(res)
}

rows <- list()

if (!identical(Sys.getenv("PARITY_UNCITED_SD_REFUSALS_ONLY"), "1")) {

## ---------------------------------------------------------------------
## 1. L79: Poisson animal slope-only SD (A, Ainv, pedigree)
## ---------------------------------------------------------------------
make_poisson_animal_fixture <- function(A, seed, n_each = 16L) {
  set.seed(seed)
  id_levels <- rownames(A)
  n_id <- length(id_levels)
  z_id <- stats::setNames(rep(c(-0.5, 0.5), length.out = n_id), id_levels)
  alpha <- c(`(Intercept)` = log(0.65), z = 0.4)
  slope <- as.vector(t(chol(A)) %*% stats::rnorm(n_id)) *
    exp(alpha[[1L]] + alpha[["z"]] * z_id[id_levels])
  names(slope) <- id_levels
  block_order <- rev(id_levels)
  id_chr <- rep(block_order, each = n_each)
  x <- rep(seq(-1, 1, length.out = n_each), times = n_id)
  z <- unname(z_id[id_chr])
  eta <- 0.25 + 0.2 * x + slope[id_chr] * x
  data.frame(
    y = stats::rpois(length(eta), exp(eta)),
    id = factor(id_chr, levels = sort(id_levels)),
    x = x, z = z
  )
}

n_id_a <- 48L
id_a <- paste0("id", sprintf("%02d", seq_len(n_id_a)))
A_pois <- 1.5 * 0.35^abs(outer(seq_len(n_id_a), seq_len(n_id_a), `-`))
dimnames(A_pois) <- list(id_a, id_a)
Ainv_pois <- solve(A_pois)
dimnames(Ainv_pois) <- dimnames(A_pois)
dat_pa <- make_poisson_animal_fixture(A_pois, seed = 20261101L)

rows[[length(rows) + 1L]] <- run_sd_cell(
  "poisson_animal_slope_sd", "poisson_animal_slope_sd_A",
  "Poisson, animal(0 + x | id, A = A) slope-only SD (raw non-unit A)",
  bf(y ~ x + animal(0 + x | id, A = A_pois), sd(id, level = "animal") ~ z),
  stats::poisson(), dat_pa, c("mu", "sd_animal(id)")
)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "poisson_animal_slope_sd", "poisson_animal_slope_sd_Ainv",
  "Poisson, animal(0 + x | id, Ainv = Ainv) slope-only SD",
  bf(y ~ x + animal(0 + x | id, Ainv = Ainv_pois), sd(id, level = "animal") ~ z),
  stats::poisson(), dat_pa, c("mu", "sd_animal(id)")
)

# Pedigree fixture (inbred families, diag(A) > 1)
n_fam_p <- 8L; n_inb_p <- 4L
fams_p <- sprintf("%02d", seq_len(n_fam_p))
ped_p <- do.call(rbind, lapply(fams_p, function(f) {
  data.frame(
    id = c(paste0("sire", f), paste0("dam", f), paste0("fsm", f),
           paste0("fsf", f), sprintf("inb%s_%d", f, seq_len(n_inb_p))),
    dam = c(NA, NA, rep(paste0("dam", f), 2L), rep(paste0("fsf", f), n_inb_p)),
    sire = c(NA, NA, rep(paste0("sire", f), 2L), rep(paste0("fsm", f), n_inb_p)),
    stringsAsFactors = FALSE
  )
}))
A_ped <- drmTMB:::drm_pedigree_additive_relationship(ped_p)
dat_pped <- make_poisson_animal_fixture(A_ped, seed = 20261102L, n_each = 14L)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "poisson_animal_slope_sd", "poisson_animal_slope_sd_pedigree",
  "Poisson, animal(0 + x | id, pedigree = pedigree) slope-only SD (inbred pedigree)",
  bf(y ~ x + animal(0 + x | id, pedigree = ped_p), sd(id, level = "animal") ~ z),
  stats::poisson(), dat_pped, c("mu", "sd_animal(id)")
)

## ---------------------------------------------------------------------
## 2. L100: All 6 structured slope-only SD bridge routes (raw K / A / coords)
## ---------------------------------------------------------------------
make_raw_k_fixture <- function(seed, n_group = 40L, n_each = 16L) {
  set.seed(seed)
  id_levels <- paste0("g", seq_len(n_group))
  d <- sqrt(seq(0.45, 2.6, length.out = n_group))
  corr <- outer(seq_len(n_group), seq_len(n_group), function(i, j) 0.4^abs(i - j))
  K <- diag(d) %*% corr %*% diag(d)
  dimnames(K) <- list(id_levels, id_levels)
  dat <- data.frame(
    id = factor(rep(id_levels, each = n_each), levels = id_levels),
    x = rep(seq(-1, 1, length.out = n_each), n_group)
  )
  z_group <- sample(rep(c(-1, 1), length.out = n_group))
  dat$z <- z_group[as.integer(dat$id)]
  u <- as.vector(t(chol(K)) %*% stats::rnorm(n_group))
  sd_g <- exp(log(0.5) + 0.5 * z_group)
  slope <- (sd_g * u)[as.integer(dat$id)]
  list(K = K, dat = dat, slope = slope)
}

# 2a. Poisson relmat slope-only (raw non-unit K)
fx_pr <- make_raw_k_fixture(20261116L)
K_pr <- fx_pr$K; dat_pr <- fx_pr$dat
dat_pr$y <- stats::rpois(nrow(dat_pr), exp(0.3 + 0.2 * dat_pr$x + dat_pr$x * fx_pr$slope))
rows[[length(rows) + 1L]] <- run_sd_cell(
  "structured_slope_sd_bridge", "poisson_relmat_slope_sd_raw_k",
  "Poisson, relmat(0 + x | id, K = K) slope-only SD (raw non-unit K)",
  bf(y ~ x + relmat(0 + x | id, K = K_pr), sd(id, level = "relmat") ~ z),
  stats::poisson(), dat_pr, c("mu", "sd_relmat(id)")
)

# 2b. NB2 relmat slope-only (raw non-unit K)
fx_nr <- make_raw_k_fixture(20261117L, n_each = 20L)
K_nr <- fx_nr$K; dat_nr <- fx_nr$dat
dat_nr$y <- stats::rnbinom(nrow(dat_nr), size = 1 / 0.42^2, mu = exp(0.3 + 0.25 * dat_nr$x + dat_nr$x * fx_nr$slope))
rows[[length(rows) + 1L]] <- run_sd_cell(
  "structured_slope_sd_bridge", "nb2_relmat_slope_sd_raw_k",
  "NB2, relmat(0 + x | id, K = K) slope-only SD (raw non-unit K)",
  bf(y ~ x + relmat(0 + x | id, K = K_nr), sd(id, level = "relmat") ~ z),
  nbinom2(), dat_nr, c("mu", "sigma", "sd_relmat(id)")
)

# 2c. Gamma relmat slope-only (raw non-unit K)
fx_gr <- make_raw_k_fixture(20261114L)
K_gr <- fx_gr$K; dat_gr <- fx_gr$dat
mu_gr <- exp(0.3 + 0.2 * dat_gr$x + dat_gr$x * fx_gr$slope)
dat_gr$y <- stats::rgamma(nrow(dat_gr), shape = 1 / 0.35^2, rate = (1 / 0.35^2) / mu_gr)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "structured_slope_sd_bridge", "gamma_relmat_slope_sd_raw_k",
  "Gamma(log), relmat(0 + x | id, K = K) slope-only SD (raw non-unit K)",
  bf(y ~ x + relmat(0 + x | id, K = K_gr), sd(id, level = "relmat") ~ z),
  Gamma(link = "log"), dat_gr, c("mu", "sigma", "sd_relmat(id)")
)

# 2d. NB2 coordinate spatial slope-only
make_spatial_slope_fixture <- function(seed, n_group = 40L, n_each = 20L) {
  set.seed(seed)
  id_levels <- paste0("s", seq_len(n_group))
  coords <- cbind(east = stats::rnorm(n_group), north = stats::rnorm(n_group))
  rownames(coords) <- id_levels
  distance <- as.matrix(stats::dist(coords))
  rng <- stats::median(distance[upper.tri(distance)])
  C <- exp(-distance / rng) + 1e-6 * diag(n_group)
  z_group <- rep(c(-1, 1), length.out = n_group)
  u <- exp(-0.6 + 0.5 * z_group) * as.vector(t(chol(C)) %*% stats::rnorm(n_group))
  id_index <- sample(rep(seq_len(n_group), each = n_each))
  x <- stats::rnorm(length(id_index))
  dat <- data.frame(id = factor(id_levels[id_index], levels = id_levels),
                    x = x, z = z_group[id_index])
  list(coords = coords, dat = dat, random = x * u[id_index])
}

fx_ns <- make_spatial_slope_fixture(20261108L, n_each = 20L)
coords_ns <- fx_ns$coords; dat_ns <- fx_ns$dat
dat_ns$y <- stats::rnbinom(nrow(dat_ns), size = 1 / 0.42^2, mu = exp(0.3 + 0.25 * dat_ns$x + fx_ns$random))
rows[[length(rows) + 1L]] <- run_sd_cell(
  "structured_slope_sd_bridge", "nb2_spatial_slope_sd",
  "NB2, coordinate spatial(0 + x | id, coords) slope-only SD",
  bf(y ~ x + spatial(0 + x | id, coords = coords_ns), sd(id, level = "spatial") ~ z),
  nbinom2(), dat_ns, c("mu", "sigma", "sd_spatial(id)")
)

# 2e. Gamma coordinate spatial slope-only
fx_gs <- make_spatial_slope_fixture(20261106L, n_each = 16L)
coords_gs <- fx_gs$coords; dat_gs <- fx_gs$dat
mu_gs <- exp(0.3 + 0.2 * dat_gs$x + fx_gs$random)
dat_gs$y <- stats::rgamma(nrow(dat_gs), shape = 1 / 0.35^2, rate = (1 / 0.35^2) / mu_gs)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "structured_slope_sd_bridge", "gamma_spatial_slope_sd",
  "Gamma(log), coordinate spatial(0 + x | id, coords) slope-only SD",
  bf(y ~ x + spatial(0 + x | id, coords = coords_gs), sd(id, level = "spatial") ~ z),
  Gamma(link = "log"), dat_gs, c("mu", "sigma", "sd_spatial(id)")
)

# 2f. NB2 animal slope-only (supplied raw non-unit A)
set.seed(20261101L)
n_fam_nb <- 16L; n_off_nb <- 4L
sires_nb <- sprintf("sire%02d", seq_len(n_fam_nb))
dams_nb <- sprintf("dam%02d", seq_len(n_fam_nb))
off_nb <- sprintf("off%03d", seq_len(n_fam_nb * n_off_nb))
ped_nb <- data.frame(
  id = c(sires_nb, dams_nb, off_nb),
  dam = c(rep(NA_character_, 2L * n_fam_nb), rep(dams_nb, each = n_off_nb)),
  sire = c(rep(NA_character_, 2L * n_fam_nb), rep(sires_nb, each = n_off_nb)),
  stringsAsFactors = FALSE
)
A_nb_full <- drmTMB:::drm_pedigree_additive_relationship(ped_nb)
d_nb <- seq(0.8, 1.5, length.out = length(off_nb))
A_nb <- outer(d_nb, d_nb) * A_nb_full[off_nb, off_nb, drop = FALSE]
dimnames(A_nb) <- list(off_nb, off_nb)
dat_nb <- data.frame(
  id = factor(rep(off_nb, each = 20L), levels = off_nb),
  x = rep(seq(-1, 1, length.out = 20L), length(off_nb))
)
z_nb <- rep(c(-0.5, 0.5), length.out = length(off_nb))
dat_nb$z <- z_nb[as.integer(dat_nb$id)]
tau_nb <- exp(log(0.35) + 0.45 * z_nb)
sl_nb <- as.vector(t(chol(outer(tau_nb, tau_nb) * A_nb + diag(1e-8, length(off_nb)))) %*% stats::rnorm(length(off_nb)))
dat_nb$y <- stats::rnbinom(nrow(dat_nb), mu = exp(1.1 + 0.2 * dat_nb$x + dat_nb$x * sl_nb[as.integer(dat_nb$id)]), size = 1 / 0.45^2)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "structured_slope_sd_bridge", "nb2_animal_slope_sd_raw_a",
  "NB2, animal(0 + x | id, A = A) slope-only SD (raw non-unit A)",
  bf(y ~ x + animal(0 + x | id, A = A_nb), sigma ~ 1, sd(id, level = "animal") ~ z),
  nbinom2(), dat_nb, c("mu", "sigma", "sd_animal(id)")
)

## ---------------------------------------------------------------------
## 3. L85: Gamma crossed + ordinary-and-relmat intercept SDs
## ---------------------------------------------------------------------
set.seed(20270110L)
n_g1 <- 32L; n_g2 <- 24L; n_85 <- 640L
g1_idx <- rep(seq_len(n_g1), length.out = n_85)
g2_idx <- sample(rep(seq_len(n_g2), length.out = n_85))
z1_g <- rep(c(-0.6, 0.6), length.out = n_g1)
z2_g <- rep(c(-0.6, 0.6), length.out = n_g2)
u1_85 <- stats::rnorm(n_g1) * exp(log(0.45) + 0.35 * z1_g)
u2_85 <- stats::rnorm(n_g2) * exp(log(0.4) + 0.3 * z2_g)
x_85 <- stats::rnorm(n_85)
mu_85 <- exp(0.5 + 0.3 * x_85 + u1_85[g1_idx] + u2_85[g2_idx])
dat_85a <- data.frame(
  y = stats::rgamma(n_85, shape = 1 / 0.3^2, rate = (1 / 0.3^2) / mu_85),
  x = x_85,
  g1 = factor(paste0("a", g1_idx)),
  g2 = factor(paste0("b", g2_idx)),
  z1 = z1_g[g1_idx],
  z2 = z2_g[g2_idx]
)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "gamma_crossed_and_ord_relmat_sd", "gamma_crossed_sd",
  "Gamma(log), crossed (1 | g1) + (1 | g2) with sd(g1) ~ z1, sd(g2) ~ z2",
  bf(y ~ x + (1 | g1) + (1 | g2), sigma ~ 1, sd(g1) ~ z1, sd(g2) ~ z2),
  Gamma(link = "log"), dat_85a, c("mu", "sigma", "sd(g1)", "sd(g2)")
)

set.seed(20270111L)
n_id85 <- 32L; n_g285 <- 24L; n_85b <- 640L
id_lev85 <- paste0("r", seq_len(n_id85))
K_85 <- outer(seq_len(n_id85), seq_len(n_id85), function(i, j) 0.35^abs(i - j))
dimnames(K_85) <- list(id_lev85, id_lev85)
id85_idx <- rep(seq_len(n_id85), length.out = n_85b)
g285_idx <- sample(rep(seq_len(n_g285), length.out = n_85b))
zr_g <- rep(c(-0.6, 0.6), length.out = n_id85)
zg_g <- rep(c(-0.6, 0.6), length.out = n_g285)
ur_85 <- as.vector(t(chol(K_85)) %*% stats::rnorm(n_id85)) * exp(log(0.45) + 0.35 * zr_g)
ug_85 <- stats::rnorm(n_g285) * exp(log(0.4) + 0.3 * zg_g)
x_85b <- stats::rnorm(n_85b)
mu_85b <- exp(0.5 + 0.3 * x_85b + ur_85[id85_idx] + ug_85[g285_idx])
dat_85b <- data.frame(
  y = stats::rgamma(n_85b, shape = 1 / 0.3^2, rate = (1 / 0.3^2) / mu_85b),
  x = x_85b,
  id = factor(id_lev85[id85_idx], levels = id_lev85),
  g2 = factor(paste0("g", g285_idx)),
  z = zr_g[id85_idx],
  z2 = zg_g[g285_idx]
)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "gamma_crossed_and_ord_relmat_sd", "gamma_ord_relmat_sd",
  "Gamma(log), ordinary (1 | g2) + relmat(1 | id, K) with predictor-dependent SDs",
  bf(y ~ x + (1 | g2) + relmat(1 | id, K = K_85), sigma ~ 1, sd(g2) ~ z2, sd(id, level = "relmat") ~ z),
  Gamma(link = "log"), dat_85b, c("mu", "sigma", "sd(g2)", "sd_relmat(id)")
)

## ---------------------------------------------------------------------
## 4. L88: Gamma and NB2 same-group intercept + slope with coef-selected SDs
## ---------------------------------------------------------------------
set.seed(20270112L)
n_id88 <- 40L; n_each88 <- 18L; n_88 <- n_id88 * n_each88
id88_idx <- rep(seq_len(n_id88), each = n_each88)
z88_g <- rep(c(-0.6, 0.6), length.out = n_id88)
u0_88 <- stats::rnorm(n_id88) * exp(log(0.45) + 0.35 * z88_g)
u1_88 <- stats::rnorm(n_id88) * exp(log(0.4) + 0.35 * z88_g)
x_88 <- rep(seq(-1, 1, length.out = n_each88), times = n_id88)
eta_88 <- 0.5 + 0.3 * x_88 + u0_88[id88_idx] + u1_88[id88_idx] * x_88
dat_88g <- data.frame(
  y = stats::rgamma(n_88, shape = 1 / 0.3^2, rate = (1 / 0.3^2) / exp(eta_88)),
  x = x_88, id = factor(paste0("g", id88_idx)), z = z88_g[id88_idx]
)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "gamma_nb2_same_group_sd", "gamma_same_group_sd",
  "Gamma(log), same-group (1 | id) + (0 + x | id) with coef-selected SDs",
  bf(y ~ x + (1 | id) + (0 + x | id), sigma ~ 1,
     sd(id, coef = "(Intercept)") ~ z, sd(id, coef = "x") ~ z),
  Gamma(link = "log"), dat_88g,
  c("mu", "sigma", 'sd(id, coef = "(Intercept)")', 'sd(id, coef = "x")')
)

set.seed(20270113L)
dat_88n <- data.frame(
  y = stats::rnbinom(n_88, size = 1 / 0.38^2, mu = exp(eta_88 + 0.4)),
  x = x_88, id = factor(paste0("g", id88_idx)), z = z88_g[id88_idx]
)
rows[[length(rows) + 1L]] <- run_sd_cell(
  "gamma_nb2_same_group_sd", "nb2_same_group_sd",
  "NB2, same-group (1 | id) + (0 + x | id) with coef-selected SDs",
  bf(y ~ x + (1 | id) + (0 + x | id), sigma ~ 1,
     sd(id, coef = "(Intercept)") ~ z, sd(id, coef = "x") ~ z),
  nbinom2(), dat_88n,
  c("mu", "sigma", 'sd(id, coef = "(Intercept)")', 'sd(id, coef = "x")')
)
}

## ---------------------------------------------------------------------
## 5. Seven pre-Julia registered-gate REFUSAL cells (with positive controls)
## ---------------------------------------------------------------------
cat("\n--- 7 PRE-JULIA REGISTERED-GATE REFUSALS (WITH LIVE POSITIVE CONTROLS) ---\n")
set.seed(20270120L)
ng_ref <- 24L; n_each_ref <- 10L; n_ref <- ng_ref * n_each_ref
id_ref_lev <- paste0("r", sprintf("%02d", seq_len(ng_ref)))
tr_ref <- ape::compute.brlen(ape::rcoal(ng_ref), method = "Grafen", power = 0.7)
tr_ref$tip.label <- id_ref_lev
tr_ref$edge.length <- tr_ref$edge.length / max(diag(ape::vcv.phylo(tr_ref)))
V_tr_ref <- ape::vcv.phylo(tr_ref, corr = TRUE)
L_tr_ref <- t(chol(V_tr_ref))
K_ref <- outer(seq_len(ng_ref), seq_len(ng_ref), function(i, j) 0.4^abs(i - j))
dimnames(K_ref) <- list(id_ref_lev, id_ref_lev)
L_K_ref <- t(chol(K_ref))
coords_ref <- cbind(east = seq_len(ng_ref), north = sin(seq_len(ng_ref)))
rownames(coords_ref) <- id_ref_lev
idx_ref <- rep(seq_len(ng_ref), each = n_each_ref)
x_ref <- stats::rnorm(n_ref)
z_g_ref <- rep(c(-0.6, 0.6), length.out = ng_ref)
z_ref <- z_g_ref[idx_ref]
u_g_ref <- as.vector(L_K_ref %*% stats::rnorm(ng_ref)) * 0.75
u_p_ref <- as.vector(L_K_ref %*% stats::rnorm(ng_ref)) * 0.65
u_b_ref <- as.vector(L_tr_ref %*% stats::rnorm(ng_ref)) * 1.40
u_b_ref <- u_b_ref - mean(u_b_ref)
u_sd_ref <- stats::rnorm(ng_ref) * exp(log(0.60) + 0.45 * z_g_ref)
is_zero_ref <- stats::rbinom(n_ref, 1L, 0.30)
dat_ref <- data.frame(
  id = factor(id_ref_lev[idx_ref], levels = id_ref_lev),
  species = factor(id_ref_lev[idx_ref], levels = id_ref_lev),
  x = x_ref, z = z_ref,
  y_g = 0.5 + 0.6 * x_ref + u_g_ref[idx_ref] + stats::rnorm(n_ref, 0, 0.5),
  y_p = stats::rpois(n_ref, exp(0.8 + 0.35 * x_ref + u_p_ref[idx_ref])),
  y_zip = ifelse(is_zero_ref == 1L, 0L, stats::rpois(n_ref, exp(1.1 + 0.35 * x_ref))),
  y_b = stats::rbinom(n_ref, 1L, stats::plogis(0.1 + 0.5 * x_ref + u_b_ref[idx_ref]))
)
dat_ref_miss <- dat_ref
dat_ref_miss$y_p <- stats::rpois(n_ref, exp(0.8 + 0.35 * x_ref + u_sd_ref[idx_ref]))
dat_ref_miss$y_p[1:4] <- NA_integer_

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "zip_plain_indep_slope", "zip_plain_indep_slope_fence",
  "ZIP, plain independent slope (0 + x | id) without sd() -- refused by ordinary_mean_re_unlabelled",
  quote(drmTMB(bf(y_zip ~ x + (0 + x | id), zi ~ 1), family = stats::poisson(),
               data = dat_ref, engine = "julia")),
  quote(drmTMB(bf(y_zip ~ x, zi ~ 1), family = stats::poisson(),
               data = dat_ref, engine = "julia")),
  "ZIP fixed-effect call with no random-effect bar"
)

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "gaussian_structured_q2_sd", "gaussian_structured_q2_sd_fence",
  "Gaussian, structured q2 animal(1 + x | id) with coef-specific SDs -- refused by structured_marker_slope",
  quote(drmTMB(bf(y_g ~ x + animal(1 + x | id, A = K_ref), sigma ~ 1,
                  sd(id, level = "animal", coef = "(Intercept)") ~ z,
                  sd(id, level = "animal", coef = "x") ~ z),
               family = stats::gaussian(), data = dat_ref, engine = "julia")),
  quote(drmTMB(bf(y_g ~ x + relmat(1 | id, K = K_ref), sigma ~ 1),
               family = stats::gaussian(), data = dat_ref, engine = "julia")),
  "Gaussian intercept-only relmat(1 | id)"
)

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "count_structured_q2_sd", "count_structured_q2_sd_fence",
  "Poisson/NB2, structured q2 animal(1 + x | id) with coef-specific SDs -- refused by structured_marker_slope",
  quote(drmTMB(bf(y_p ~ x + animal(1 + x | id, A = K_ref),
                  sd(id, level = "animal", coef = "(Intercept)") ~ z,
                  sd(id, level = "animal", coef = "x") ~ z),
               family = stats::poisson(), data = dat_ref, engine = "julia")),
  quote(drmTMB(bf(y_p ~ x + relmat(1 | id, K = K_ref)),
               family = stats::poisson(), data = dat_ref, engine = "julia")),
  "Poisson intercept-only relmat(1 | id)"
)

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "binomial_phylo_spatial_q2_sd", "binomial_phylo_spatial_q2_sd_fence",
  "Binomial, phylo/spatial q2 (1 + x | g) with coef-specific SDs -- refused by structured_marker_slope",
  quote(drmTMB(bf(y_b ~ x + phylo(1 + x | species, tree = tr_ref),
                  sd(species, level = "phylogenetic", coef = "(Intercept)") ~ z,
                  sd(species, level = "phylogenetic", coef = "x") ~ z),
               family = stats::binomial(), data = dat_ref, engine = "julia")),
  quote(drmTMB(bf(y_b ~ x + phylo(1 | species, tree = tr_ref)),
               family = stats::binomial(), data = dat_ref, engine = "julia")),
  "Binomial intercept-only phylo(1 | species)"
)

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "gaussian_spatial_q2_sd", "gaussian_spatial_q2_sd_fence",
  "Gaussian, spatial q2 (1 + x | id) with coef-specific SDs -- refused by structured_marker_slope",
  quote(drmTMB(bf(y_g ~ x + spatial(1 + x | id, coords = coords_ref), sigma ~ 1,
                  sd(id, level = "spatial", coef = "(Intercept)") ~ z,
                  sd(id, level = "spatial", coef = "x") ~ z),
               family = stats::gaussian(), data = dat_ref, engine = "julia")),
  quote(drmTMB(bf(y_g ~ x + relmat(1 | id, K = K_ref), sigma ~ 1),
               family = stats::gaussian(), data = dat_ref, engine = "julia")),
  "Gaussian intercept-only relmat(1 | id)"
)

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "count_labelled_relmat_q2_sd", "count_labelled_relmat_q2_sd_fence",
  "Poisson/NB2, labelled relmat q2 (1 + x | blk | id) with coef-specific SDs -- refused by structured_marker_slope",
  quote(drmTMB(bf(y_p ~ x + relmat(1 + x | blk | id, K = K_ref),
                  sd(id, level = "relmat", coef = "(Intercept)") ~ z,
                  sd(id, level = "relmat", coef = "x") ~ z),
               family = stats::poisson(), data = dat_ref, engine = "julia")),
  quote(drmTMB(bf(y_p ~ x + relmat(1 | id, K = K_ref)),
               family = stats::poisson(), data = dat_ref, engine = "julia")),
  "Poisson intercept-only relmat(1 | id)"
)

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "nongaussian_sd_miss_include", "nongaussian_sd_miss_include_fence",
  "Poisson/NB2/Gamma ordinary mu SD with miss_control(response = 'include') -- refused by base_missing_response_nongaussian",
  quote(drmTMB(bf(y_p ~ x + (1 | id), sd(id) ~ z), family = stats::poisson(),
               data = dat_ref_miss, missing = miss_control(response = "include"),
               engine = "julia")),
  quote(drmTMB(bf(y_p ~ x + (1 | id), sd(id) ~ z), family = stats::poisson(),
               data = dat_ref_miss, missing = miss_control(response = "drop"),
               engine = "julia")),
  "same Poisson ordinary SD call with missing = miss_control(response = 'drop')"
)

# L86: Gamma animal correlated q2 (labelled animal(1 + x | p | id)) -- refused
# pre-Julia by structured_marker_slope (drm_julia_gamma_animal_sd_slope_route_admitted
# rejects covariance_label so the correlation is never silently dropped); positive
# control is the unlabelled independent animal(1 + x | id) call on the same data.
set.seed(20261186L)
n_g86 <- 24L; m_g86 <- 8L
id_g86 <- paste0("a", sprintf("%02d", seq_len(n_g86)))
A_g86 <- 0.35^abs(outer(seq_len(n_g86), seq_len(n_g86), `-`))
dimnames(A_g86) <- list(id_g86, id_g86)
dat_g86 <- data.frame(
  id = factor(rep(id_g86, each = m_g86), levels = id_g86),
  x = stats::rnorm(n_g86 * m_g86),
  z = rep(seq(-1, 1, length.out = n_g86), each = m_g86)
)
L_g86 <- t(chol(A_g86))
u0_g86 <- as.vector(L_g86 %*% stats::rnorm(n_g86)) * 0.4
u1_g86 <- as.vector(L_g86 %*% stats::rnorm(n_g86)) * 0.3
eta_g86 <- 0.5 + 0.3 * dat_g86$x + u0_g86[as.integer(dat_g86$id)] +
  u1_g86[as.integer(dat_g86$id)] * dat_g86$x
dat_g86$y <- stats::rgamma(nrow(dat_g86), shape = 1 / 0.35^2,
                           rate = (1 / 0.35^2) / exp(eta_g86))

rows[[length(rows) + 1L]] <- run_refusal_cell(
  "gamma_animal_corr_q2_sd", "gamma_animal_corr_q2_sd_fence",
  "Gamma(log), labelled correlated animal(1 + x | p | id) q2 with coef-specific SDs -- refused by structured_marker_slope",
  quote(drmTMB(bf(y ~ x + animal(1 + x | p | id, A = A_g86), sigma ~ 1,
                  sd(id, level = "animal", coef = "(Intercept)") ~ z,
                  sd(id, level = "animal", coef = "x") ~ z),
               family = Gamma(link = "log"), data = dat_g86, engine = "julia")),
  quote(drmTMB(bf(y ~ x + animal(1 + x | id, A = A_g86), sigma ~ 1,
                  sd(id, level = "animal", coef = "(Intercept)") ~ z,
                  sd(id, level = "animal", coef = "x") ~ z),
               family = Gamma(link = "log"), data = dat_g86, engine = "julia")),
  "Gamma unlabelled independent animal(1 + x | id, A = A) with coef-specific SDs"
)

## ---------------------------------------------------------------------
## Merge into docs/dev-log/evidence/parity-classc.tsv
## ---------------------------------------------------------------------
new_tab <- do.call(rbind, rows)
.tools_dir <- tryCatch({
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(sub("^--file=", "", f[1L])) else "tools"
}, error = function(e) "tools")
source(file.path(.tools_dir, "drmtmb_provenance_lib.R"))
new_tab$drmtmb_code_hash <- drmtmb_code_hash()

base_order <- c(
  "capability_id", "cell_id", "label", "status", "max_abs_coef_diff",
  "loglik_tmb", "loglik_julia", "loglik_diff",
  "max_abs_se_diff", "max_rel_se_diff", "se_tmb", "se_julia",
  "tolerance", "note", "drmtmb_code_hash"
)
old <- read.delim(
  out_path, sep = "\t", stringsAsFactors = FALSE, check.names = FALSE,
  colClasses = "character", na.strings = character(0), quote = ""
)
for (col in setdiff(base_order, names(old))) old[[col]] <- NA_character_
old <- old[, base_order]

new_chr <- as.data.frame(lapply(new_tab, as.character), stringsAsFactors = FALSE)
new_chr <- new_chr[, base_order]
for (i in seq_len(nrow(new_chr))) {
  hit <- which(old$cell_id == new_chr$cell_id[i])
  if (length(hit) == 1L) old[hit, ] <- new_chr[i, ] else old <- rbind(old, new_chr[i, ])
}

write.table(old, out_path, sep = "\t", row.names = FALSE, quote = FALSE, na = "NA")
cat("\nwrote ", out_path, " (", nrow(old), " total rows)\n", sep = "")
cat(sprintf(
  "SUMMARY: %d PARITY_PASS, %d REFUSED_BY_DRMTMB, %d OTHER (of %d cells)\n",
  sum(new_tab$status == "PARITY_PASS"),
  sum(new_tab$status == "REFUSED_BY_DRMTMB"),
  sum(!new_tab$status %in% c("PARITY_PASS", "REFUSED_BY_DRMTMB")),
  nrow(new_tab)
))
