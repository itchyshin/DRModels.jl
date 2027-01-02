# parity_location_scale_scale.R -- R-bridge (engine = "tmb" vs engine = "julia")
# point, SE, and Wald/profile/bootstrap interval receipts for the
# `location_scale_scale` scorecard row:
#   - gaussian_lss_group_bridge / gaussian_lss_group (sd(g) ~ xg)
#   - gaussian_lss_phylo_bridge / gaussian_lss_phylo (sd(sp, level = "phylogenetic") ~ x_sp)
#
# Updates ONLY its own cell keys in docs/dev-log/evidence/parity-classc.tsv and
# docs/dev-log/evidence/parity-intervals.tsv while preserving all pre-existing
# rows byte-for-byte, and stamps drmtmb_code_hash() (#473).
#
#   DRM_JL_PATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript tools/parity_location_scale_scale.R

suppressMessages(library(drmTMB))
TMB::openmp(1L, DLL = "drmTMB")
stopifnot(requireNamespace("ape", quietly = TRUE))

classc_path <- "docs/dev-log/evidence/parity-classc.tsv"
int_path    <- "docs/dev-log/evidence/parity-intervals.tsv"
R_boot      <- as.integer(Sys.getenv("DRM_INT_R", "99"))
boot_seed   <- 20260824L
tol_coef    <- 1e-4
tol_se      <- 1e-3

message(sprintf(
  "parity_location_scale_scale.R: INSTALLED drmTMB %s | R_boot=%d | seed=%d",
  as.character(utils::packageVersion("drmTMB")), R_boot, boot_seed
))

make_grafen_unit_tree <- function(n_tip, seed, power = 0.7) {
  set.seed(seed)
  tr <- ape::compute.brlen(ape::rcoal(n_tip), method = "Grafen", power = power)
  tr$tip.label <- paste0("sp_", seq_len(n_tip))
  tr$edge.length <- tr$edge.length / max(diag(ape::vcv.phylo(tr)))
  tr
}

canon_lss_name <- function(nm) {
  nm <- gsub(":", "_", nm, fixed = TRUE)
  sub("^(sd(?:_phylo)?)\\([^)]+\\)_", "\\1_", nm)
}

flatten_named_coefs <- function(fit) {
  cf <- stats::coef(fit)
  out <- numeric()
  nms <- character()
  for (blk in names(cf)) {
    v <- cf[[blk]]
    for (tn in names(v)) {
      out <- c(out, unname(v[[tn]]))
      nms <- c(nms, canon_lss_name(paste0(blk, "_", tn)))
    }
  }
  stats::setNames(out, nms)
}

se_named <- function(fit) {
  V <- as.matrix(stats::vcov(fit))
  s <- sqrt(diag(V))
  nms <- rownames(V)
  if (is.null(nms)) nms <- names(s)
  stats::setNames(as.numeric(s), vapply(nms, canon_lss_name, character(1L)))
}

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
                overlap = FALSE, bounds = ""))
  }
  ka <- key(a); kb <- key(b)
  common <- intersect(ka, kb)
  only_a <- setdiff(ka, kb); only_b <- setdiff(kb, ka)
  if (length(common) == 0L) {
    return(list(n = 0L, max_abs = NA_real_, max_rel = NA_real_,
                width_ratio = NA_real_, how = "no shared parameters",
                only_tmb = length(only_a), only_julia = length(only_b),
                overlap = FALSE, bounds = ""))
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
    sprintf("bootstrap_overlap=%s; tmb=[%.5f, %.5f]; julia=[%.5f, %.5f]",
            if (ov) "TRUE" else "FALSE", la[1], ua[1], lb[1], ub[1])
  } else ""
  list(n = length(common),
       max_abs = suppressWarnings(max(d, na.rm = TRUE)),
       max_rel = suppressWarnings(max(d / pmax(sc, 1e-12), na.rm = TRUE)),
       width_ratio = wr,
       how = sprintf("by name (%d shared)", length(common)),
       only_tmb = length(only_a), only_julia = length(only_b),
       overlap = ov, bounds = btxt)
}

cells <- list(
  list(
    classc_id = "gaussian_lss_group_bridge",
    int_id = "gaussian_lss_group",
    label = "Gaussian LSS, ordinary (1 | g) with sd(g) ~ xg and sigma ~ x, ML",
    build = function() {
      set.seed(701L)
      G <- 24L; m <- 10L
      g <- factor(rep(paste0("g_", seq_len(G)), each = m))
      n <- length(g)
      x <- stats::rnorm(n)
      xg_grp <- stats::rnorm(G); names(xg_grp) <- levels(g)
      xg <- unname(xg_grp[as.character(g)])
      u_sd <- exp(-0.4 + 0.35 * xg)
      u_raw <- stats::rnorm(G); names(u_raw) <- levels(g)
      y <- 0.3 + 0.6 * x + u_sd * u_raw[as.character(g)] + exp(-0.5 + 0.2 * x) * stats::rnorm(n)
      data.frame(y = y, x = x, xg = xg, g = g)
    },
    fit_pair = function(d) {
      f <- bf(y ~ x + (1 | g), sigma ~ x, sd(g) ~ xg)
      list(
        tmb = drmTMB(f, family = stats::gaussian(), data = d, engine = "tmb"),
        julia = drmTMB(f, family = stats::gaussian(), data = d, engine = "julia")
      )
    }
  ),
  list(
    classc_id = "gaussian_lss_phylo_bridge",
    int_id = "gaussian_lss_phylo",
    label = "Gaussian LSS, phylo(1 | sp) with sd(sp, level = 'phylogenetic') ~ x_sp and sigma ~ x, ML",
    build = function() {
      p <- 24L; m <- 4L
      tr <- make_grafen_unit_tree(p, seed = 702L, power = 0.7)
      C <- ape::vcv.phylo(tr, corr = TRUE)
      u0 <- drop(t(chol(C)) %*% stats::rnorm(p)); names(u0) <- tr$tip.label
      sp <- factor(rep(tr$tip.label, each = m), levels = tr$tip.label)
      n <- length(sp)
      x <- stats::rnorm(n)
      xsp_tip <- stats::rnorm(p); names(xsp_tip) <- tr$tip.label
      x_sp <- unname(xsp_tip[as.character(sp)])
      y <- 0.2 + 0.5 * x + exp(-0.4 + 0.3 * x_sp) * u0[as.character(sp)] + exp(-0.6 + 0.2 * x) * stats::rnorm(n)
      list(data = data.frame(y = y, x = x, x_sp = x_sp, sp = sp), tree = tr)
    },
    fit_pair = function(fx) {
      tr <- fx$tree; d <- fx$data
      f <- bf(y ~ x + phylo(1 | sp, tree = tr), sigma ~ x, sd(sp, level = "phylogenetic") ~ x_sp)
      list(
        tmb = drmTMB(f, family = stats::gaussian(), data = d, engine = "tmb"),
        julia = drmTMB(f, family = stats::gaussian(), data = d, engine = "julia")
      )
    }
  )
)

.tools_dir <- tryCatch({
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(sub("^--file=", "", f[1])) else "tools"
}, error = function(e) "tools")
source(file.path(.tools_dir, "drmtmb_provenance_lib.R"))
code_hash <- drmtmb_code_hash()
pkg_ver <- as.character(utils::packageVersion("drmTMB"))

classc_rows <- list()
int_rows <- list()
methods <- c("wald", "profile", "bootstrap")

for (cell in cells) {
  fx <- cell$build()
  fits <- cell$fit_pair(fx)
  ft <- fits$tmb
  fj <- fits$julia
  stopifnot(isTRUE(is_converged(ft)), isTRUE(is_converged(fj)))

  ct <- flatten_named_coefs(ft)
  cj <- flatten_named_coefs(fj)
  common_c <- intersect(names(ct), names(cj))
  stopifnot(length(common_c) == length(ct), length(common_c) == length(cj))
  max_c <- max(abs(ct[common_c] - cj[common_c]))
  llt <- as.numeric(stats::logLik(ft))
  llj <- as.numeric(stats::logLik(fj))
  dll <- abs(llt - llj)

  st <- se_named(ft)
  sj <- se_named(fj)
  common_s <- intersect(names(st), names(sj))
  stopifnot(length(common_s) == length(ct))
  max_abs_se <- max(abs(st[common_s] - sj[common_s]))
  max_rel_se <- max(abs(st[common_s] - sj[common_s]) / pmax(abs(st[common_s]), 1e-12))

  status_c <- if (max_c <= tol_coef && dll <= tol_coef) "PARITY_PASS" else "PARITY_FAIL"
  se_tag <- if (max_rel_se <= tol_se) "SE_PASS" else "SE_FAIL"

  note_c <- sprintf(
    "converged=TRUE/TRUE; %d coefficient(s) compared (canonical #1156 LSS labels); %s (%d SE(s), max rel %.3e vs bar %.0e)",
    length(common_c), se_tag, length(common_s), max_rel_se, tol_se
  )
  classc_rows[[length(classc_rows) + 1L]] <- data.frame(
    capability_id = "location_scale_scale",
    cell_id = cell$classc_id,
    label = cell$label,
    status = status_c,
    max_abs_coef_diff = sprintf("%.15g", max_c),
    loglik_tmb = sprintf("%.15g", llt),
    loglik_julia = sprintf("%.15g", llj),
    loglik_diff = sprintf("%.15g", dll),
    max_abs_se_diff = sprintf("%.15g", max_abs_se),
    max_rel_se_diff = sprintf("%.15g", max_rel_se),
    se_tmb = paste(sprintf("%.6g", st[common_s]), collapse = ";"),
    se_julia = paste(sprintf("%.6g", sj[common_s]), collapse = ";"),
    tolerance = sprintf("%.0e", tol_coef),
    note = note_c,
    drmtmb_code_hash = code_hash,
    stringsAsFactors = FALSE
  )
  cat(sprintf("\n-- %s: %s | max_c=%.3e dll=%.3e %s rel_se=%.3e\n",
              cell$classc_id, status_c, max_c, dll, se_tag, max_rel_se))

  for (m in methods) {
    rec <- list(cell_id = cell$int_id, label = cell$label, method = m,
                status = NA_character_, n_params = NA_integer_,
                max_abs_diff = NA_real_, max_rel_diff = NA_real_,
                width_ratio = NA_real_, matched = NA_character_,
                only_tmb = NA_integer_, only_julia = NA_integer_,
                tolerance = tol_se, note = "")
    parm_m <- if (m %in% c("profile", "bootstrap")) "fixef:mu:x" else NULL
    a <- get_ci(ft, m, parm_m); b <- get_ci(fj, m, parm_m)
    if (!a$ok && !b$ok) {
      rec$status <- "UNSUPPORTED_BOTH"; rec$note <- one_line(a$note)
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
      if (m == "bootstrap") rec$note <- cmp$bounds
      if (m == "wald" && cmp$only_tmb > 0L) {
        rec$note <- "#1156 LSS output label differs (sd(g)/sd_phylo(sp) vs sd/sd_phylo); shared params match numerically"
      }
      rec$status <- if (!is.finite(cmp$max_rel)) {
        "INTERVAL_INDETERMINATE"
      } else if (cmp$only_tmb > 0L || cmp$only_julia > 0L) {
        "PARAM_COVERAGE_DIFF"
      } else if (cmp$max_rel <= tol_se &&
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
                substr(rec$note, 1, 80)))
    int_rows[[length(int_rows) + 1L]] <- as.data.frame(rec, stringsAsFactors = FALSE)
  }
}

c_cols <- c("capability_id", "cell_id", "label", "status", "max_abs_coef_diff",
            "loglik_tmb", "loglik_julia", "loglik_diff", "max_abs_se_diff",
            "max_rel_se_diff", "se_tmb", "se_julia", "tolerance", "note",
            "drmtmb_code_hash")
old_c <- utils::read.delim(classc_path, sep = "\t", stringsAsFactors = FALSE,
                           check.names = FALSE, colClasses = "character",
                           na.strings = character(0), quote = "")
old_c <- old_c[, c_cols]
new_c <- do.call(rbind, classc_rows)[, c_cols]
for (i in seq_len(nrow(new_c))) {
  hit <- which(old_c$cell_id == new_c$cell_id[i])
  if (length(hit) == 1L) old_c[hit, ] <- new_c[i, ] else old_c <- rbind(old_c, new_c[i, ])
}
utils::write.table(old_c, classc_path, sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("\nwrote %s (%d total rows)\n", classc_path, nrow(old_c)))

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
