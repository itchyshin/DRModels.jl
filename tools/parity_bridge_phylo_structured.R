# parity_bridge_phylo_structured.R -- R-bridge (`engine = "tmb"` vs
# `engine = "julia"`) same-target parity receipts for:
#   (a) `phylo_gamma_beta_binomial`:
#       - phylo_gamma_bridge    (Gamma(link = "log"), phylo(1 | species, tree = tree), sigma ~ 1)
#       - phylo_binomial_bridge (binomial(link = "logit"), phylo(1 | species, tree = tree), mu-only)
#       - phylo_beta_bridge     (beta_family(), phylo(1 | species, tree = tree), sigma ~ 1)
#   (b) `general_covariance_structured`:
#       - gaussian_animal_bridge  (gaussian(), animal(1 | id, A = A), sigma ~ 1)
#       - gaussian_spatial_bridge (gaussian(), spatial(1 | id, coords = coords), sigma ~ 1)
#
# Closes two scorecard gaps:
#   1. `parity-phylo-nongaussian.tsv` previously fitted native `DRModels.drm()`
#      via manual JuliaCall rather than `drmTMB(..., engine = "julia")`, and
#      predated native `binomial() + phylo()` comparator support.
#   2. `parity-classc.tsv` previously banked only `relmat()` cells under
#      `general_covariance_structured`, leaving `animal()` and `spatial()`
#      without same-target bridge receipts (`drmTMB/tools/write-parity-matrix.R`
#      lines 773 and 779).
#
# Appends or updates ONLY its own `cell_id` rows in
# `docs/dev-log/evidence/parity-classc.tsv`, preserving all pre-existing rows
# byte-for-byte, and stamps `drmtmb_code_hash()` (#473).
#
#   DRM_JL_PATH=$PWD OPENBLAS_NUM_THREADS=1 Rscript tools/parity_bridge_phylo_structured.R

suppressMessages(library(drmTMB))
stopifnot(requireNamespace("ape", quietly = TRUE))

tol        <- 1e-4
se_rel_tol <- 1e-3
sd_floor   <- 1e-6
out_path   <- "docs/dev-log/evidence/parity-classc.tsv"

one_line <- function(x) {
  txt <- trimws(paste(x, collapse = " "))
  txt <- gsub("\u2716", "x", txt)
  txt <- gsub("\u2139", "i", txt)
  txt <- iconv(txt, from = "UTF-8", to = "ASCII", sub = " ")
  gsub("[\\s\\t]+", " ", trimws(txt), perl = TRUE)
}

structured_sd <- function(fit) {
  v <- tryCatch(fit$sdpars$mu, error = function(e) NULL)
  if (is.null(v) || length(v) == 0L) return(NA_real_)
  hits <- v[grepl("phylo\\(|relmat\\(|animal\\(|spatial\\(", names(v))]
  if (length(hits) == 0L) return(unname(v[[1L]]))
  unname(hits[[1L]])
}

se_mu_or_all <- function(fit, mu_only = FALSE) {
  tryCatch({
    V <- as.matrix(stats::vcov(fit))
    v <- diag(V)
    if (isTRUE(mu_only)) {
      lbl <- rownames(V)
      if (!is.null(lbl)) {
        keep <- grepl("^mu[:_]", lbl)
        if (any(keep)) v <- v[keep]
      }
    }
    ifelse(v > 0, sqrt(v), NA_real_)
  }, error = function(e) NULL)
}

fmt_se <- function(x) if (is.null(x) || !length(x)) "NA" else paste(sprintf("%.6g", x), collapse = ";")

run_bridge_cell <- function(capability_id, cell_id, label, native_expr, julia_expr,
                            mu_only_se = FALSE) {
  res <- list(
    capability_id = capability_id, cell_id = cell_id, label = label,
    status = NA_character_, max_abs_coef_diff = NA_real_,
    loglik_tmb = NA_real_, loglik_julia = NA_real_, loglik_diff = NA_real_,
    max_abs_se_diff = NA_real_, max_rel_se_diff = NA_real_,
    se_tmb = "NA", se_julia = "NA", tolerance = tol, note = ""
  )

  ft <- tryCatch(eval(native_expr), error = function(e) {
    res$note <<- one_line(paste0("native: ", conditionMessage(e))); NULL
  })
  fj <- tryCatch(eval(julia_expr), error = function(e) {
    res$note <<- one_line(paste(res$note, paste0("julia: ", conditionMessage(e)))); NULL
  })

  if (is.null(ft)) {
    res$status <- "NATIVE_FAILED"
    cat(sprintf("%-30s %-24s %-14s %s\n", capability_id, cell_id, res$status, res$note))
    return(as.data.frame(res, stringsAsFactors = FALSE))
  }
  if (is.null(fj)) {
    res$status <- "JULIA_FAILED"
    cat(sprintf("%-30s %-24s %-14s %s\n", capability_id, cell_id, res$status, res$note))
    return(as.data.frame(res, stringsAsFactors = FALSE))
  }

  conv_t <- isTRUE(is_converged(ft))
  conv_j <- isTRUE(is_converged(fj))
  stopifnot(conv_t, conv_j)

  sd_t <- structured_sd(ft)
  sd_j <- structured_sd(fj)
  stopifnot(is.finite(sd_t), is.finite(sd_j), sd_t > 5 * sd_floor, sd_j > 5 * sd_floor)

  ct <- if (isTRUE(mu_only_se)) as.numeric(fixef(ft)$mu) else unlist(fixef(ft))
  cj <- if (isTRUE(mu_only_se)) as.numeric(fixef(fj)$mu) else unlist(fixef(fj))
  k <- min(length(ct), length(cj))
  res$max_abs_coef_diff <- max(abs(ct[seq_len(k)] - cj[seq_len(k)]))
  res$loglik_tmb <- as.numeric(stats::logLik(ft))
  res$loglik_julia <- as.numeric(stats::logLik(fj))
  res$loglik_diff <- abs(res$loglik_tmb - res$loglik_julia)

  st <- se_mu_or_all(ft, mu_only = mu_only_se)
  sj <- se_mu_or_all(fj, mu_only = mu_only_se)
  res$se_tmb <- fmt_se(st); res$se_julia <- fmt_se(sj)
  se_verdict <- "SE_NOT_COMPARED"
  if (!is.null(st) && !is.null(sj)) {
    ks <- min(length(st), length(sj))
    d <- abs(st[seq_len(ks)] - sj[seq_len(ks)])
    res$max_abs_se_diff <- max(d)
    res$max_rel_se_diff <- max(d / pmax(abs(st[seq_len(ks)]), abs(sj[seq_len(ks)])))
    se_verdict <- sprintf(
      "%s (%d SE(s), max rel %.3e vs bar %.0e)",
      if (res$max_rel_se_diff < se_rel_tol) "SE_PASS" else "SE_FAIL",
      ks, res$max_rel_se_diff, se_rel_tol
    )
  }

  agree <- res$max_abs_coef_diff < tol && res$loglik_diff < tol
  res$status <- if (agree) "PARITY_PASS" else "PARITY_FAIL"
  res$note <- sprintf(
    "converged=%s/%s; structured SD tmb=%.4f julia=%.4f; %d coefficient(s) compared; %s",
    if (conv_t) "TRUE" else "FALSE",
    if (conv_j) "TRUE" else "FALSE",
    sd_t, sd_j, k, se_verdict
  )
  cat(sprintf("%-30s %-24s %-14s coef=%.3e ll=%.3e se_rel=%.3e\n",
              capability_id, cell_id, res$status,
              res$max_abs_coef_diff, res$loglik_diff, res$max_rel_se_diff))
  as.data.frame(res, stringsAsFactors = FALSE)
}

make_grafen_unit_tree <- function(n_tip, seed, power = 0.7) {
  set.seed(seed)
  tr <- ape::compute.brlen(ape::rcoal(n_tip), method = "Grafen", power = power)
  tr$tip.label <- paste0("sp_", seq_len(n_tip))
  tr$edge.length <- tr$edge.length / max(diag(ape::vcv.phylo(tr)))
  tr
}

rows <- list()

## ---------------------------------------------------------------------
## (a) phylo_gamma_beta_binomial via drmTMB(..., engine = "julia")
## ---------------------------------------------------------------------
{
  p <- 24L; m <- 4L
  tree <- make_grafen_unit_tree(p, seed = 513L, power = 0.7)
  C <- ape::vcv.phylo(tree, corr = TRUE)
  u <- drop(t(chol(C)) %*% stats::rnorm(p)) * 0.75
  names(u) <- tree$tip.label
  species <- factor(rep(tree$tip.label, each = m), levels = tree$tip.label)
  n <- p * m
  x <- stats::rnorm(n)
  eta <- 0.4 + 0.45 * x + u[as.character(species)]
  shape_g <- 10
  phi_b <- 12
  mu_b <- stats::plogis(eta)
  dat_gb <- data.frame(
    x = x,
    species = species,
    y_gamma = stats::rgamma(n, shape = shape_g, rate = shape_g / exp(eta)),
    y_beta = pmin(pmax(stats::rbeta(n, mu_b * phi_b, (1 - mu_b) * phi_b), 1e-4), 1 - 1e-4)
  )

  rows[[length(rows) + 1L]] <- run_bridge_cell(
    "phylo_gamma_beta_binomial", "phylo_gamma_bridge",
    "Gamma (log link), phylo(1 | species, tree = tree) mean intercept, sigma ~ 1 (R bridge)",
    quote(drmTMB(bf(y_gamma ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
                 family = stats::Gamma(link = "log"), data = dat_gb, engine = "tmb")),
    quote(drmTMB(bf(y_gamma ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
                 family = stats::Gamma(link = "log"), data = dat_gb, engine = "julia"))
  )

  rows[[length(rows) + 1L]] <- run_bridge_cell(
    "phylo_gamma_beta_binomial", "phylo_beta_bridge",
    "Beta (logit link), phylo(1 | species, tree = tree) mean intercept, sigma ~ 1 (R bridge)",
    quote(drmTMB(bf(y_beta ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
                 family = drmTMB::beta_family(), data = dat_gb, engine = "tmb")),
    quote(drmTMB(bf(y_beta ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
                 family = drmTMB::beta_family(), data = dat_gb, engine = "julia"))
  )
}

{
  p <- 32L; m <- 10L
  tree <- make_grafen_unit_tree(p, seed = 514L, power = 0.7)
  C <- ape::vcv.phylo(tree, corr = TRUE)
  u <- drop(t(chol(C)) %*% stats::rnorm(p)) * 0.9
  names(u) <- tree$tip.label
  species <- factor(rep(tree$tip.label, each = m), levels = tree$tip.label)
  n <- p * m
  x <- stats::rnorm(n)
  eta <- -0.15 + 0.55 * x + u[as.character(species)]
  dat_bin <- data.frame(
    y_binom = stats::rbinom(n, 1L, stats::plogis(eta)),
    x = x,
    species = species
  )

  rows[[length(rows) + 1L]] <- run_bridge_cell(
    "phylo_gamma_beta_binomial", "phylo_binomial_bridge",
    "Binomial (logit link), phylo(1 | species, tree = tree) mean intercept (R bridge)",
    quote(drmTMB(bf(y_binom ~ x + phylo(1 | species, tree = tree)),
                 family = stats::binomial(link = "logit"), data = dat_bin, engine = "tmb")),
    quote(drmTMB(bf(y_binom ~ x + phylo(1 | species, tree = tree)),
                 family = stats::binomial(link = "logit"), data = dat_bin, engine = "julia"))
  )
}

## ---------------------------------------------------------------------
## (b) general_covariance_structured: animal(1 | id, A = A) and
##     spatial(1 | id, coords = coords) via drmTMB(..., engine = "julia")
## ---------------------------------------------------------------------
{
  set.seed(20260908L)
  n_id <- 20L; n_each <- 6L
  id_levels <- paste0("id", seq_len(n_id))
  A_raw <- outer(seq_len(n_id), seq_len(n_id), function(i, j) 0.50 ^ abs(i - j))
  diag(A_raw) <- diag(A_raw) + 0.15
  A <- stats::cov2cor(A_raw)
  dimnames(A) <- list(id_levels, id_levels)
  u_anim <- drop(t(chol(A)) %*% stats::rnorm(n_id)) * 0.75
  names(u_anim) <- id_levels
  id <- factor(rep(id_levels, each = n_each), levels = id_levels)
  n <- length(id)
  x <- stats::rnorm(n)
  dat_anim <- data.frame(
    y = 0.35 + 0.60 * x + u_anim[as.character(id)] + stats::rnorm(n, 0, 0.35),
    x = x,
    id = id
  )

  rows[[length(rows) + 1L]] <- run_bridge_cell(
    "general_covariance_structured", "gaussian_animal_bridge",
    "Gaussian, animal(1 | id, A = A) mean intercept, sigma ~ 1 (R bridge)",
    quote(drmTMB(bf(y ~ x + animal(1 | id, A = A), sigma ~ 1),
                 family = stats::gaussian(), data = dat_anim, engine = "tmb")),
    quote(drmTMB(bf(y ~ x + animal(1 | id, A = A), sigma ~ 1),
                 family = stats::gaussian(), data = dat_anim, engine = "julia"))
  )

  grid_df <- expand.grid(east = seq_len(5L), north = seq_len(4L))
  coords <- cbind(east = as.numeric(grid_df$east), north = as.numeric(grid_df$north))
  rownames(coords) <- id_levels
  D <- as.matrix(stats::dist(coords))
  med_d <- stats::median(D[D > 0])
  K_sp <- exp(-D / med_d) + diag(1e-6, nrow(D))
  set.seed(20260909L)
  u_sp <- drop(t(chol(K_sp)) %*% stats::rnorm(n_id)) * 0.75
  names(u_sp) <- id_levels
  x_sp <- stats::rnorm(n)
  dat_sp <- data.frame(
    y = 0.30 + 0.55 * x_sp + u_sp[as.character(id)] + stats::rnorm(n, 0, 0.35),
    x = x_sp,
    id = id
  )

  rows[[length(rows) + 1L]] <- run_bridge_cell(
    "general_covariance_structured", "gaussian_spatial_bridge",
    "Gaussian, spatial(1 | id, coords = coords) mean intercept, sigma ~ 1 (R bridge)",
    quote(drmTMB(bf(y ~ x + spatial(1 | id, coords = coords), sigma ~ 1),
                 family = stats::gaussian(), data = dat_sp, engine = "tmb")),
    quote(drmTMB(bf(y ~ x + spatial(1 | id, coords = coords), sigma ~ 1),
                 family = stats::gaussian(), data = dat_sp, engine = "julia"))
  )
}

new_tab <- do.call(rbind, rows)
stopifnot(all(new_tab$status == "PARITY_PASS"))

.tools_dir <- tryCatch({
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(sub("^--file=", "", f[1])) else "tools"
}, error = function(e) "tools")
source(file.path(.tools_dir, "drmtmb_provenance_lib.R"))
new_tab$drmtmb_code_hash <- drmtmb_code_hash()

base_order <- c("capability_id", "cell_id", "label", "status", "max_abs_coef_diff",
                "loglik_tmb", "loglik_julia", "loglik_diff",
                "max_abs_se_diff", "max_rel_se_diff", "se_tmb", "se_julia",
                "tolerance", "note", "drmtmb_code_hash")
old <- utils::read.delim(out_path, sep = "\t", stringsAsFactors = FALSE,
                         check.names = FALSE, colClasses = "character",
                         na.strings = character(0), quote = "")
for (col in setdiff(base_order, names(old))) old[[col]] <- "NA"
old <- old[, base_order]

new_chr <- as.data.frame(
  lapply(new_tab[, base_order], function(col) ifelse(is.na(col), "NA", as.character(col))),
  stringsAsFactors = FALSE, check.names = FALSE
)
for (i in seq_len(nrow(new_chr))) {
  hit <- which(old$cell_id == new_chr$cell_id[i])
  if (length(hit) == 1L) old[hit, ] <- new_chr[i, ] else old <- rbind(old, new_chr[i, ])
}

dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
utils::write.table(old, out_path, sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("\nwrote %s (%d total rows; %d/%d new cells PARITY_PASS)\n",
            out_path, nrow(old), sum(new_tab$status == "PARITY_PASS"), nrow(new_tab)))
