# parity_phylo_beta_binomial_intervals.R -- Wald, profile, and bootstrap
# interval parity through engine = "tmb" vs engine = "julia" for the two
# remaining phylo_gamma_beta_binomial members:
#   - phylo_beta_mean     (beta_family() + phylo(1 | species))
#   - phylo_binomial_mean (stats::binomial() + phylo(1 | species))
#
# Appends or updates ONLY its own (cell_id, method) keys in
# docs/dev-log/evidence/parity-intervals.tsv while preserving all pre-existing
# rows byte-for-byte, and stamps drmtmb_code_hash() (#473).
#
#   DRM_JL_PATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript tools/parity_phylo_beta_binomial_intervals.R

suppressMessages(library(drmTMB))
TMB::openmp(1L, DLL = "drmTMB")
stopifnot(requireNamespace("ape", quietly = TRUE))

out_path  <- "docs/dev-log/evidence/parity-intervals.tsv"
R_boot    <- as.integer(Sys.getenv("DRM_INT_R", "99"))
boot_seed <- 20260824L
tol_rel   <- 1e-3

message(sprintf(
  "parity_phylo_beta_binomial_intervals.R: INSTALLED drmTMB %s | R_boot=%d | seed=%d",
  as.character(utils::packageVersion("drmTMB")), R_boot, boot_seed
))

make_grafen_unit_tree <- function(n_tip, seed, power = 0.7) {
  set.seed(seed)
  tr <- ape::compute.brlen(ape::rcoal(n_tip), method = "Grafen", power = power)
  tr$tip.label <- paste0("sp_", seq_len(n_tip))
  tr$edge.length <- tr$edge.length / max(diag(ape::vcv.phylo(tr)))
  tr
}

cells <- list(
  list(
    id = "phylo_beta_mean",
    label = "Beta (logit mu), phylo(1 | species) mean intercept (sigma ~ 1)",
    build = function() {
      p <- 24L; m <- 4L
      tree <- make_grafen_unit_tree(p, seed = 514L, power = 0.7)
      A <- ape::vcv.phylo(tree, corr = TRUE)
      u <- drop(t(chol(A)) %*% stats::rnorm(p)) * 0.75
      names(u) <- tree$tip.label
      species <- factor(rep(tree$tip.label, each = m), levels = tree$tip.label)
      n <- p * m
      x <- stats::rnorm(n)
      mu <- stats::plogis(0.3 + 0.5 * x + u[as.character(species)])
      phi <- 12
      y <- stats::rbeta(n, mu * phi, (1 - mu) * phi)
      y <- pmin(pmax(y, 1e-4), 1 - 1e-4)
      dat <- data.frame(y = y, x = x, species = species)
      list(data = dat, tree = tree)
    },
    fit_pair = function(fx) {
      tree <- fx$tree; dat <- fx$data
      list(
        tmb = drmTMB(bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
                     family = beta_family(), data = dat, engine = "tmb"),
        julia = drmTMB(bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
                       family = beta_family(), data = dat, engine = "julia")
      )
    }
  ),
  list(
    id = "phylo_binomial_mean",
    label = "Binomial (logit), phylo(1 | species) mean intercept (trials)",
    build = function() {
      p <- 24L; m <- 4L
      tree <- make_grafen_unit_tree(p, seed = 515L, power = 0.7)
      A <- ape::vcv.phylo(tree, corr = TRUE)
      u <- drop(t(chol(A)) %*% stats::rnorm(p)) * 0.75
      names(u) <- tree$tip.label
      species <- factor(rep(tree$tip.label, each = m), levels = tree$tip.label)
      n <- p * m
      x <- stats::rnorm(n)
      prob <- stats::plogis(0.2 + 0.6 * x + u[as.character(species)])
      trials <- rep(10L, n)
      succ <- stats::rbinom(n, size = trials, prob = prob)
      fail <- trials - succ
      dat <- data.frame(succ = succ, fail = fail, x = x, species = species)
      list(data = dat, tree = tree)
    },
    fit_pair = function(fx) {
      tree <- fx$tree; dat <- fx$data
      list(
        tmb = drmTMB(bf(cbind(succ, fail) ~ x + phylo(1 | species, tree = tree)),
                     family = stats::binomial(), data = dat, engine = "tmb"),
        julia = drmTMB(bf(cbind(succ, fail) ~ x + phylo(1 | species, tree = tree)),
                       family = stats::binomial(), data = dat, engine = "julia")
      )
    }
  )
)

methods <- c("wald", "profile", "bootstrap")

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

rows <- list()
for (cell in cells) {
  fx <- cell$build()
  fits <- cell$fit_pair(fx)
  ft <- fits$tmb
  fj <- fits$julia
  stopifnot(isTRUE(is_converged(ft)), isTRUE(is_converged(fj)))
  sd_t <- unname(ft$sdpars$mu[[1L]])
  sd_j <- unname(fj$sdpars$mu[[1L]])
  stopifnot(is.finite(sd_t), is.finite(sd_j), sd_t > 0.05, sd_j > 0.05)
  cat(sprintf("\n-- %s (%s) | converged=TRUE/TRUE | ll_diff=%.3e | sd tmb=%.4f julia=%.4f\n",
              cell$id, cell$label,
              abs(as.numeric(stats::logLik(ft)) - as.numeric(stats::logLik(fj))),
              sd_t, sd_j))

  for (m in methods) {
    rec <- list(cell_id = cell$id, label = cell$label, method = m,
                status = NA_character_, n_params = NA_integer_,
                max_abs_diff = NA_real_, max_rel_diff = NA_real_,
                width_ratio = NA_real_, matched = NA_character_,
                only_tmb = NA_integer_, only_julia = NA_integer_,
                tolerance = tol_rel, note = "")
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
                substr(rec$note, 1, 80)))
    rows[[length(rows) + 1L]] <- as.data.frame(rec, stringsAsFactors = FALSE)
  }
}

new_df <- do.call(rbind, rows)
new_df$drmtmb_version <- as.character(utils::packageVersion("drmTMB"))
new_df$R_boot <- R_boot
new_df$seed <- boot_seed

.tools_dir <- tryCatch({
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(sub("^--file=", "", f[1])) else "tools"
}, error = function(e) "tools")
source(file.path(.tools_dir, "drmtmb_provenance_lib.R"))
new_df$drmtmb_code_hash <- drmtmb_code_hash()

base_order <- c("cell_id", "label", "method", "status", "n_params",
                "max_abs_diff", "max_rel_diff", "width_ratio", "matched",
                "only_tmb", "only_julia", "tolerance", "note",
                "drmtmb_version", "R_boot", "seed", "drmtmb_code_hash")
old <- utils::read.delim(out_path, sep = "\t", stringsAsFactors = FALSE,
                         check.names = FALSE, colClasses = "character",
                         na.strings = character(0), quote = "")
for (col in setdiff(base_order, names(old))) old[[col]] <- ""
old <- old[, base_order]

new_chr <- as.data.frame(
  lapply(new_df[, base_order], function(col) ifelse(is.na(col), "NA", as.character(col))),
  stringsAsFactors = FALSE, check.names = FALSE
)
for (i in seq_len(nrow(new_chr))) {
  hit <- which(old$cell_id == new_chr$cell_id[i] & old$method == new_chr$method[i])
  if (length(hit) == 1L) old[hit, ] <- new_chr[i, ] else old <- rbind(old, new_chr[i, ])
}

dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
utils::write.table(old, out_path, sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("\nwrote %s (%d total rows)\n", out_path, nrow(old)))
