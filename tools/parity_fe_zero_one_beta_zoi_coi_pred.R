# parity_fe_zero_one_beta_zoi_coi_pred.R -- R-bridge (engine = "tmb" vs engine = "julia")
# Wald, profile, and parametric bootstrap interval parity receipt for
# `fe_zero_one_beta_zoi_coi_pred` (`bf(y ~ x, sigma ~ z, zoi ~ w, coi ~ v), family = zero_one_beta()`).
#
# Updates ONLY its own cell keys in docs/dev-log/evidence/parity-intervals.tsv
# while preserving all pre-existing rows byte-for-byte, and stamps
# drmtmb_code_hash() (#473).

suppressMessages(library(drmTMB))
TMB::openmp(1L, DLL = "drmTMB")

int_path  <- Sys.getenv("DRM_INT_OUT", "docs/dev-log/evidence/parity-intervals.tsv")
R_boot    <- as.integer(Sys.getenv("DRM_INT_R", "99"))
boot_seed <- 20260824L
tol_rel   <- 1e-3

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

compare_ci <- function(a, b, parm_label = "fixef:sigma:z") {
  key <- function(x) norm_names(as.character(x$parm))
  ka <- key(a); kb <- key(b)
  common <- intersect(ka, kb)
  only_a <- setdiff(ka, kb); only_b <- setdiff(kb, ka)
  if (length(common) == 0L) {
    return(list(n = 0L, max_abs = NA_real_, max_rel = NA_real_, width_ratio = NA_real_,
                how = "no shared parameters", only_tmb = length(only_a), only_julia = length(only_b),
                overlap = FALSE, bounds = "", only_a = only_a, only_b = only_b))
  }
  ia <- match(common, ka); ib <- match(common, kb)
  la <- as.numeric(a$lower[ia]); ua <- as.numeric(a$upper[ia])
  lb <- as.numeric(b$lower[ib]); ub <- as.numeric(b$upper[ib])
  d  <- c(abs(la - lb), abs(ua - ub))
  sc <- c(pmax(abs(la), abs(lb)), pmax(abs(ua), abs(ub)))
  wa <- ua - la; wb <- ub - lb
  ok <- is.finite(wa) & is.finite(wb) & wa > 0 & wb > 0
  wr <- if (any(ok)) max(pmax(wa[ok] / wb[ok], wb[ok] / wa[ok])) else NA_real_
  ov <- all(is.finite(c(la, ua, lb, ub))) && all(pmin(ua, ub) > pmax(la, lb))
  btxt <- if (length(common) == 1L) {
    sprintf("parm=%s; bootstrap_overlap=%s; tmb=[%.5f, %.5f]; julia=[%.5f, %.5f]",
            parm_label, if (ov) "TRUE" else "FALSE", la[1], ua[1], lb[1], ub[1])
  } else ""
  list(n = length(common),
       max_abs = suppressWarnings(max(d, na.rm = TRUE)),
       max_rel = suppressWarnings(max(d / pmax(sc, 1e-12), na.rm = TRUE)),
       width_ratio = wr,
       how = sprintf("by name (%d shared)", length(common)),
       only_tmb = length(only_a), only_julia = length(only_b),
       overlap = ov, bounds = btxt, only_a = only_a, only_b = only_b)
}

.tools_dir <- tryCatch({
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(sub("^--file=", "", f[1])) else "tools"
}, error = function(e) "tools")
source(file.path(.tools_dir, "drmtmb_provenance_lib.R"))
code_hash <- drmtmb_code_hash()
pkg_ver <- as.character(utils::packageVersion("drmTMB"))

set.seed(20270108L)
n <- 500L
x <- stats::rnorm(n)
z <- stats::rnorm(n)
w <- stats::rnorm(n)
v <- stats::rnorm(n)
mu <- stats::plogis(0.30 + 0.60 * x)
sigma <- exp(-1.00 + 0.30 * z)
phi <- 1 / (sigma^2)
zoi <- stats::plogis(-1.00 + 0.50 * w)
coi <- stats::plogis(0.25 + 0.55 * v)
infl <- stats::rbinom(n, 1L, zoi)
one <- stats::rbinom(n, 1L, coi)
yb <- stats::rbeta(n, mu * phi, (1 - mu) * phi)
y <- ifelse(infl == 1L, as.numeric(one), yb)
d <- data.frame(y = y, x = x, z = z, w = w, v = v)
f <- bf(y ~ x, sigma ~ z, zoi ~ w, coi ~ v)

ft <- drmTMB(f, family = zero_one_beta(), data = d, engine = "tmb")
fj <- drmTMB(f, family = zero_one_beta(), data = d, engine = "julia")
stopifnot(isTRUE(is_converged(ft)), isTRUE(is_converged(fj)))
ll_diff <- abs(as.numeric(stats::logLik(ft)) - as.numeric(stats::logLik(fj)))
stopifnot(ll_diff < 1e-6)

cell_id <- "fe_zero_one_beta_zoi_coi_pred"
label <- "Zero-one-inflated beta (mu ~ x, sigma ~ z, zoi ~ w, coi ~ v), fixed effects"
parm_target <- "fixef:sigma:z"
methods <- c("wald", "profile", "bootstrap")
int_rows <- list()

cat(sprintf("\n-- %s (ll_diff=%.3e)\n", cell_id, ll_diff))
for (m in methods) {
  rec <- list(cell_id = cell_id, label = label, method = m,
              status = NA_character_, n_params = NA_integer_,
              max_abs_diff = NA_real_, max_rel_diff = NA_real_,
              width_ratio = NA_real_, matched = NA_character_,
              only_tmb = NA_integer_, only_julia = NA_integer_,
              tolerance = tol_rel, note = "")
  parm_m <- if (m %in% c("profile", "bootstrap")) parm_target else NULL
  a <- get_ci(ft, m, parm_m); b <- get_ci(fj, m, parm_m)
  if (!a$ok && !b$ok) {
    rec$status <- "UNSUPPORTED_BOTH"; rec$note <- one_line(a$note)
  } else if (!a$ok) {
    rec$status <- "UNSUPPORTED_TMB"; rec$note <- one_line(a$note)
  } else if (!b$ok) {
    rec$status <- "UNSUPPORTED_JULIA"; rec$note <- one_line(b$note)
  } else {
    cmp <- compare_ci(a$ci, b$ci, parm_target)
    rec$n_params <- cmp$n; rec$max_abs_diff <- cmp$max_abs
    rec$max_rel_diff <- cmp$max_rel; rec$width_ratio <- cmp$width_ratio
    rec$matched <- cmp$how; rec$only_tmb <- cmp$only_tmb; rec$only_julia <- cmp$only_julia
    rec$note <- if (m == "profile") {
      sprintf("parm=%s", parm_target)
    } else if (m == "bootstrap") {
      cmp$bounds
    } else if (cmp$only_tmb > 0L) {
      sprintf("only_tmb=[%s]", paste(cmp$only_a, collapse = ", "))
    } else ""
    rec$status <- if (!is.finite(cmp$max_rel)) "INTERVAL_INDETERMINATE"
      else if (cmp$only_tmb > 0L || cmp$only_julia > 0L) "PARAM_COVERAGE_DIFF"
      else if (cmp$max_rel <= tol_rel && (is.na(cmp$width_ratio) || cmp$width_ratio <= 1.05)) "INTERVAL_PASS"
      else "INTERVAL_MISMATCH"
  }
  cat(sprintf("   %-10s %-20s rel=%-10.3g wr=%-10.4g %s\n", m, rec$status,
              ifelse(is.na(rec$max_rel_diff), NA_real_, rec$max_rel_diff),
              ifelse(is.na(rec$width_ratio), NA_real_, rec$width_ratio), rec$note))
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
cat(sprintf("wrote %s (%d total rows)\n", int_path, nrow(old_i)))
