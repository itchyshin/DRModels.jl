# TDD contract for tools/parity_uncited_sd.R refusal positive controls and
# docs/dev-log/evidence/parity-classc.tsv refusal receipts (no Julia required).

script_path <- "tools/parity_uncited_sd.R"
tsv_path <- "docs/dev-log/evidence/parity-classc.tsv"

exprs <- parse(script_path)
env <- new.env(parent = baseenv())
env$tol <- 1e-4
env$logLik <- function(object, ...) object$ll
env$is_converged <- function(object, ...) isTRUE(object$converged)

helper_names <- c("one_line", "empty_row", "report", "run_refusal_cell")
for (e in exprs) {
  if (is.call(e) && identical(as.character(e[[1L]]), "<-") &&
      is.symbol(e[[2L]]) && as.character(e[[2L]]) %in% helper_names) {
    eval(e, envir = env)
  }
}
stopifnot(all(vapply(helper_names, exists, logical(1L), envir = env, inherits = FALSE)))

failures <- character()
check <- function(cond, msg) {
  if (!isTRUE(cond)) failures <<- c(failures, msg)
}

# 1. Source AST contract: run_refusal_cell must check is_converged() and must
#    not truncate `got` with substr().
fn_text <- paste(deparse(env$run_refusal_cell), collapse = "\n")
check(grepl("is_converged", fn_text, fixed = TRUE),
      "run_refusal_cell() must assert is_converged(fit) on positive controls")
check(!grepl("substr\\s*\\(\\s*got", fn_text),
      "run_refusal_cell() must not truncate refusal message `got` with substr()")

# 2. Unit test: conv=1, is_converged=FALSE positive control must NOT pass.
long_msg <- paste0(
  paste(rep("structured refusal detail sentence.", 12L), collapse = " "),
  " FINAL_UNTRUNCATED_SENTENCE."
)
stopifnot(nchar(long_msg) > 420L)
env$long_msg <- long_msg

row_conv1 <- suppressWarnings(env$run_refusal_cell(
  "cap_test", "cell_conv1", "test conv=1 control",
  call("stop", long_msg),
  quote(list(opt = list(convergence = 1L), converged = FALSE, ll = -50.0)),
  "fake conv=1 control"
))
check(!identical(row_conv1$status, "REFUSED_BY_DRMTMB"),
      sprintf("conv=1 control must not return REFUSED_BY_DRMTMB (got %s)", row_conv1$status))

# 3. Unit test: conv=0, is_converged=FALSE (degenerate Hessian) must NOT pass.
row_degen <- suppressWarnings(env$run_refusal_cell(
  "cap_test", "cell_degen", "test conv=0 degenerate control",
  call("stop", long_msg),
  quote(list(opt = list(convergence = 0L), converged = FALSE, ll = -50.0)),
  "fake degenerate control"
))
check(!identical(row_degen$status, "REFUSED_BY_DRMTMB"),
      sprintf("conv=0 + is_converged=FALSE control must not return REFUSED_BY_DRMTMB (got %s)", row_degen$status))

# 4. Unit test: conv=0, is_converged=TRUE passes and keeps full >420-char msg.
row_ok <- suppressWarnings(env$run_refusal_cell(
  "cap_test", "cell_ok", "test converged control",
  call("stop", long_msg),
  quote(list(opt = list(convergence = 0L), converged = TRUE, ll = -42.125)),
  "fake converged control"
))
check(identical(row_ok$status, "REFUSED_BY_DRMTMB"),
      sprintf("converged control should return REFUSED_BY_DRMTMB (got %s)", row_ok$status))
check(grepl("FINAL_UNTRUNCATED_SENTENCE\\.", row_ok$note),
      "refusal message >380 chars was truncated in note")
check(grepl("conv=0", row_ok$note, fixed = TRUE) &&
        grepl("is_converged=TRUE", row_ok$note, fixed = TRUE),
      sprintf("converged control note must record conv=0 and is_converged=TRUE (got: %s)", row_ok$note))

# 5. Unit test: non-refused call must return NOT_REFUSED.
row_noref <- suppressWarnings(env$run_refusal_cell(
  "cap_test", "cell_noref", "test non-refused call",
  quote(1L),
  quote(list(opt = list(convergence = 0L), converged = TRUE, ll = -10.0)),
  "fake control"
))
check(identical(row_noref$status, "NOT_REFUSED"),
      sprintf("non-refused call must return NOT_REFUSED (got %s)", row_noref$status))

# 6. Committed TSV contract for the 7 Job 37 refusal cells.
tab <- read.delim(
  tsv_path, sep = "\t", stringsAsFactors = FALSE, check.names = FALSE,
  colClasses = "character", na.strings = character(0), quote = ""
)
refusal_cells <- c(
  "zip_plain_indep_slope_fence",
  "gaussian_structured_q2_sd_fence",
  "count_structured_q2_sd_fence",
  "binomial_phylo_spatial_q2_sd_fence",
  "gaussian_spatial_q2_sd_fence",
  "count_labelled_relmat_q2_sd_fence",
  "nongaussian_sd_miss_include_fence"
)
for (cid in refusal_cells) {
  hit <- which(tab$cell_id == cid)
  check(length(hit) == 1L, sprintf("TSV missing unique row for %s", cid))
  if (length(hit) == 1L) {
    r <- tab[hit, , drop = FALSE]
    check(identical(r$status, "REFUSED_BY_DRMTMB"),
          sprintf("%s: expected REFUSED_BY_DRMTMB, got %s", cid, r$status))
    check(grepl("conv=0", r$note, fixed = TRUE) &&
            grepl("is_converged=TRUE", r$note, fixed = TRUE) &&
            !grepl("conv=1", r$note, fixed = TRUE),
          sprintf("%s: positive control must be conv=0 & is_converged=TRUE", cid))
    ref_part <- sub(" \\|\\| positive control.*$", "", r$note)
    check(grepl("\\.$", ref_part),
          sprintf("%s: refusal text appears truncated (ends with: %s)",
                  cid, substr(ref_part, max(1L, nchar(ref_part) - 40L), nchar(ref_part))))
  }
}

if (length(failures) > 0L) {
  cat("PARITY_UNCITED_SD_TEST_FAIL (", length(failures), " failure(s)):\n", sep = "")
  for (f in failures) cat("  - ", f, "\n", sep = "")
  quit(status = 1L)
}
cat("PARITY_UNCITED_SD_TEST_PASS (all assertions passed)\n")
