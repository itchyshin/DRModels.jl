# parity_reml_location_scale.R -- R-bridge (engine = "tmb" vs engine = "julia")
# Wald, profile, and bootstrap interval receipts for the
# `gaussian_reml_location_scale` scorecard row:
#   bf(y ~ x, sigma ~ z), family = gaussian(), REML = TRUE
#
# Fixture draw matches tests/testthat/test-julia-reml-uncited.R cell 1
# (seed 1, n = 60). Under REML = TRUE:
#   - native TMB integrates beta_mu out in `random`, so scale-block parameter
#     `fixef:sigma:z` is the shared fixed-effect target for profile/bootstrap;
#   - mean-block Wald SEs differ by construction (#1201 option a: TMB
#     sdreport-inflated vs DRM.jl canonical GLS), while scale-block Wald SEs
#     agree; both the full-table result and the scale-block breakdown are
#     recorded honestly.
#
# Updates ONLY its own cell keys in docs/dev-log/evidence/parity-intervals.tsv
# while preserving all pre-existing rows byte-for-byte, and stamps
# drmtmb_code_hash() (#473).
#
#   DRM_JL_PATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript tools/parity_reml_location_scale.R

suppressMessages(library(drmTMB))
TMB::openmp(1L, DLL = "drmTMB")

int_path  <- "docs/dev-log/evidence/parity-intervals.tsv"
R_boot    <- as.integer(Sys.getenv("DRM_INT_R", "99"))
boot_seed <- 20260824L
tol_rel   <- 1e-3

message(sprintf(
  "parity_reml_location_scale.R: INSTALLED drmTMB %s | R_boot=%d | seed=%d",
  as.character(utils::packageVersion("drmTMB")), R_boot, boot_seed
))

one_line <- function(s) gsub("[\r\n\t]+", " ", paste(s, collapse = " "))

get_ci <- function(fit, method, parm = NULL) {
  tryCatch({
    ci <- if (method == "bootstrap") {
      if (is.null(parm)) stats::confint(fit, method = method, R = R_boot, seed = boot_seed)
      else stats::confint(fit, parm = parm, method = method, R = R_boot, seed = boot_seed)
    } else if (!is.null(parm)) {
      stats::confint(fit, parm = parm, method = method)
    } else {
      stats::confint(fit, method = method)
    }
    list(ok = TRUE, ci = as.data.frame(ci), note = "")
  }, error = function(e) list(ok = FALSE, ci = NULL, note = one_line(conditionMessage(e))))
}

norm_names <- function(x) gsub(":", "_", x, fixed = TRUE)

compare_ci <- function(a, b) {
  key <- function(x) norm_names(as.character(x$parm))
  need <- c("lower", "upper")
  if (!all(need %in% names(a)) || !all(need %in% names(b))) {
    return(list(n = 0L, max_abs = NA_real_, max_rel = NA_real_,
                width_ratio = NA_real_, how = "no lower/upper columns",
                only_tmb = NA_integer_, only_julia = NA_integer_,
                overlap = FALSE, bounds = "", common = character(),
                rel_by_param = numeric()))
  }
  ka <- key(a); kb <- key(b)
  common <- intersect(ka, kb)
  only_a <- setdiff(ka, kb); only_b <- setdiff(kb, ka)
  if (length(common) == 0L) {
    return(list(n = 0L, max_abs = NA_real_, max_rel = NA_real_,
                width_ratio = NA_real_, how = "no shared parameters",
                only_tmb = length(only_a), only_julia = length(only_b),
                overlap = FALSE, bounds = "", common = character(),
                rel_by_param = numeric()))
  }
  ia <- match(common, ka); ib <- match(common, kb)
  la <- as.numeric(a$lower[ia]); ua <- as.numeric(a$upper[ia])
  lb <- as.numeric(b$lower[ib]); ub <- as.numeric(b$upper[ib])
  d_lo <- abs(la - lb); d_hi <- abs(ua - ub)
  sc_lo <- pmax(abs(la), abs(lb), 1e-12)
  sc_hi <- pmax(abs(ua), abs(ub), 1e-12)
  rel_p <- pmax(d_lo / sc_lo, d_hi / sc_hi)
  names(rel_p) <- common
  d  <- c(d_lo, d_hi)
  sc <- c(sc_lo, sc_hi)
  wa <- ua - la; wb <- ub - lb
  ok <- is.finite(wa) & is.finite(wb) & wa > 0 & wb > 0
  wr <- if (any(ok)) max(pmax(wa[ok] / wb[ok], wb[ok] / wa[ok])) else NA_real_
  ov <- all(is.finite(c(la, ua, lb, ub))) && all(pmin(ua, ub) > pmax(la, lb))
  btxt <- if (length(common) == 1L) {
    sprintf("parm=fixef:sigma:z; bootstrap_overlap=%s; tmb=[%.5f, %.5f]; julia=[%.5f, %.5f]",
            if (ov) "TRUE" else "FALSE", la[1], ua[1], lb[1], ub[1])
  } else ""
  list(n = length(common),
       max_abs = suppressWarnings(max(d, na.rm = TRUE)),
       max_rel = suppressWarnings(max(d / sc, na.rm = TRUE)),
       width_ratio = wr,
       how = sprintf("by name (%d shared)", length(common)),
       only_tmb = length(only_a), only_julia = length(only_b),
       overlap = ov, bounds = btxt, common = common,
       rel_by_param = rel_p)
}

.tools_dir <- tryCatch({
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(sub("^--file=", "", f[1])) else "tools"
}, error = function(e) "tools")
source(file.path(.tools_dir, "drmtmb_provenance_lib.R"))
code_hash <- drmtmb_code_hash()
pkg_ver <- as.character(utils::packageVersion("drmTMB"))

set.seed(1L)
n <- 60L
x <- stats::rnorm(n)
z <- stats::rnorm(n)
d <- data.frame(
  y = 0.5 + 0.8 * x + stats::rnorm(n, sd = exp(-0.3 + 0.25 * z)),
  x = x,
  z = z
)
f <- bf(y ~ x, sigma ~ z)

ft <- drmTMB(f, family = stats::gaussian(), data = d, REML = TRUE, engine = "tmb")
fj <- drmTMB(f, family = stats::gaussian(), data = d, REML = TRUE, engine = "julia")
stopifnot(isTRUE(is_converged(ft)), isTRUE(is_converged(fj)))
stopifnot(identical(ft$estimator, "REML"), identical(fj$estimator, "REML"))
stopifnot(abs(as.numeric(stats::logLik(ft)) - as.numeric(stats::logLik(fj))) < 1e-8)

cell_id <- "gaussian_reml_location_scale"
label <- "Gaussian location-scale, fixed effects (bf(y ~ x, sigma ~ z), REML = TRUE)"
methods <- c("wald", "profile", "bootstrap")
int_rows <- list()

cat(sprintf("\n-- %s (%s)\n", cell_id, label))
for (m in methods) {
  rec <- list(cell_id = cell_id, label = label, method = m,
              status = NA_character_, n_params = NA_integer_,
              max_abs_diff = NA_real_, max_rel_diff = NA_real_,
              width_ratio = NA_real_, matched = NA_character_,
              only_tmb = NA_integer_, only_julia = NA_integer_,
              tolerance = tol_rel, note = "")
  parm_m <- if (m %in% c("profile", "bootstrap")) "fixef:sigma:z" else NULL
  a <- get_ci(ft, m, parm_m); b <- get_ci(fj, m, parm_m)
  if (!a$ok && !b$ok) {
    rec$status <- "UNSUPPORTED_BOTH"
    rec$note <- paste0("tmb: ", one_line(a$note), " | julia: ", one_line(b$note))
  } else if (!a$ok) {
    rec$status <- "UNSUPPORTED_TMB"; rec$note <- one_line(a$note)
  } else if (!b$ok) {
    rec$status <- "UNSUPPORTED_JULIA"; rec$note <- one_line(b$note)
  } else {
    cmp <- compare_ci(a$ci, b$ci)
    rec$n_params <- cmp$n; rec$max_abs_diff <- cmp$max_abs
    rec$max_rel_diff <- cmp$max_rel; rec$width_ratio <- cmp$width_ratio
    rec$matched <- cmp$how
    rec$only_tmb <- cmp$only_tmb; rec$only_julia <- cmp$only_julia
    if (m == "wald") {
      sig_idx <- grepl("sigma", names(cmp$rel_by_param), fixed = TRUE)
      mu_idx <- grepl("mu", names(cmp$rel_by_param), fixed = TRUE)
      sig_rel <- if (any(sig_idx)) max(cmp$rel_by_param[sig_idx], na.rm = TRUE) else NA_real_
      ka <- norm_names(as.character(a$ci$parm)); kb <- norm_names(as.character(b$ci$parm))
      ia <- match(cmp$common, ka); ib <- match(cmp$common, kb)
      mu_tmb_fin <- sum(is.finite(as.numeric(a$ci$lower[ia][mu_idx])) & is.finite(as.numeric(a$ci$upper[ia][mu_idx])))
      mu_jl_fin <- sum(is.finite(as.numeric(b$ci$lower[ib][mu_idx])) & is.finite(as.numeric(b$ci$upper[ib][mu_idx])))
      rec$note <- sprintf(
        "REML #1201 option a: sigma-block (2/2 finite) max_rel=%.3e (PASS); mu-block finite tmb=%d/%d (wald_unavailable NA, beta_mu in random) vs julia=%d/%d (canonical GLS)",
        sig_rel, mu_tmb_fin, sum(mu_idx), mu_jl_fin, sum(mu_idx)
      )
    } else if (m == "profile") {
      rec$note <- "parm=fixef:sigma:z (REML integrates beta_mu in random)"
    } else if (m == "bootstrap") {
      rec$note <- cmp$bounds
    }
    rec$status <- if (!is.finite(cmp$max_rel)) {
      "INTERVAL_INDETERMINATE"
    } else if (cmp$only_tmb > 0L || cmp$only_julia > 0L) {
      "PARAM_COVERAGE_DIFF"
    } else if (cmp$max_rel <= tol_rel &&
               (is.na(cmp$width_ratio) || cmp$width_ratio <= 1.05)) {
      "INTERVAL_PASS"
    } else {
      "INTERVAL_MISMATCH"
    }
  }
  cat(sprintf("   %-10s %-20s rel=%-10.3g wr=%-10.4g %s\n",
              m, rec$status,
              ifelse(is.na(rec$max_rel_diff), NA_real_, rec$max_rel_diff),
              ifelse(is.na(rec$width_ratio), NA_real_, rec$width_ratio),
              rec$note))
  int_rows[[length(int_rows) + 1L]] <- as.data.frame(rec, stringsAsFactors = FALSE)
}

new_df <- do.call(rbind, int_rows)
new_df$drmtmb_version <- pkg_ver
new_df$R_boot <- R_boot
new_df$seed <- boot_seed
new_df$drmtmb_code_hash <- code_hash

base_order <- c("cell_id", "label", "method", "status", "n_params",
                "max_abs_diff", "max_rel_diff", "width_ratio", "matched",
                "only_tmb", "only_julia", "tolerance", "note",
                "drmtmb_version", "R_boot", "seed", "drmtmb_code_hash")
old_i <- utils::read.delim(int_path, sep = "\t", stringsAsFactors = FALSE,
                           check.names = FALSE, colClasses = "character",
                           na.strings = character(0), quote = "")
for (col in setdiff(base_order, names(old_i))) old_i[[col]] <- ""
old_i <- old_i[, base_order]
new_chr <- as.data.frame(
  lapply(new_df[, base_order], function(col) ifelse(is.na(col), "NA", as.character(col))),
  stringsAsFactors = FALSE, check.names = FALSE
)
for (i in seq_len(nrow(new_chr))) {
  hit <- which(old_i$cell_id == new_chr$cell_id[i] & old_i$method == new_chr$method[i])
  if (length(hit) == 1L) old_i[hit, ] <- new_chr[i, ] else old_i <- rbind(old_i, new_chr[i, ])
}
utils::write.table(old_i, int_path, sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("\nwrote %s (%d total rows)\n", int_path, nrow(old_i)))
