# Generic R row driver: Rscript run_row.R <rows.tsv> <row_id> <outdir> <datadir>
args <- commandArgs(TRUE)
rows <- read.delim(args[1], quote = "", comment.char = "", stringsAsFactors = FALSE, na.strings = character(0))
id <- args[2]; outdir <- args[3]; datadir <- args[4]
row <- rows[rows$row_id == id, ]; stopifnot(nrow(row) == 1)
con <- file(file.path(outdir, paste0(id, ".R.tsv")), "w")
emit <- function(...) writeLines(paste(c(...), collapse = "\t"), con)
cl <- function(x) gsub("[\t\n\r]+", " ", paste(x, collapse = " | "))
done <- function(status, msg = "") { emit("status", status, cl(substr(msg, 1, 600))); close(con); quit(save = "no", status = 0) }
if (row$r_code %in% c("", "NA")) done("NOCODE", "no R call for this row")
suppressMessages({ library(drmTMB); library(ape); library(Matrix) })
rd <- function(f, ...) read.csv(file.path(datadir, f), stringsAsFactors = TRUE, ...)
d <- if (nzchar(row$data) && row$data != "none") rd(paste0(row$data, ".csv")) else NULL
nd <- rd("newdata.csv"); tree <- read.tree(file.path(datadir, "tree.nwk"))
Kmat <- as.matrix(read.csv(file.path(datadir, "K.csv"), row.names = 1)); A <- Kmat
cc <- rd("coords.csv"); co <- as.matrix(cc[, c("lon", "lat")]); rownames(co) <- as.character(cc$site)
# A dataset may ship its own tree / K / coords (<data>.nwk, <data>.K.csv, <data>.coords.csv); rows on it use that file.
dsf <- function(ext) file.path(datadir, paste0(row$data, ext))
if (file.exists(dsf(".nwk"))) tree <- read.tree(dsf(".nwk"))
if (file.exists(dsf(".K.csv"))) { Kmat <- as.matrix(read.csv(dsf(".K.csv"), row.names = 1)); A <- Kmat }
if (file.exists(dsf(".coords.csv"))) { cc <- read.csv(dsf(".coords.csv"), stringsAsFactors = TRUE); co <- as.matrix(cc[, c("lon", "lat")]); rownames(co) <- as.character(cc$site) }
OUT <- NULL; fit <- NULL
vnum <- function(x) suppressWarnings(as.numeric(x))
t0 <- proc.time()[["elapsed"]]
res <- tryCatch({ withCallingHandlers(eval(parse(text = row$r_code)), warning = function(w) { emit("warn", cl(conditionMessage(w))); invokeRestart("muffleWarning") }); NULL },
  error = function(e) conditionMessage(e))
emit("runtime", proc.time()[["elapsed"]] - t0)
if (!is.null(res)) done("ERROR", res)
# A quantity that cannot be extracted is reported as `warn SWALLOWED <qty>: <error>` so compare.py can show it.
tryq <- function(q, expr) tryCatch(expr, error = function(e) emit("warn", cl(paste0("SWALLOWED ", q, ": ", substr(conditionMessage(e), 1, 200)))))
if (!is.null(fit) && row$kind == "fit") {
  s <- NULL
  tryq("summary", { s <- summary(fit); cf <- s$coefficients
    for (i in seq_len(nrow(cf))) emit("coef", rownames(cf)[i], cf[i, 1], cf[i, 2])
    p <- s$parameters
    if (!is.null(p) && nrow(p)) for (i in seq_len(nrow(p))) if (!grepl("^fitted:", rownames(p)[i])) emit("par", rownames(p)[i], p$estimate[i], p$std_error[i]) })
  tryq("ordinal", { o <- s$ordinal$theta_raw; if (!is.null(o)) for (i in seq_along(o)) emit("par", paste0("theta_raw:", i), o[i], NA) })
  tryq("logLik", emit("loglik", as.numeric(logLik(fit))))
  tryq("converged", emit("converged", as.character(isTRUE(fit$convergence == 0) || isTRUE(is_converged(fit)))))
  tryq("nobs", emit("nobs", nobs(fit)))
}
if (!is.null(OUT)) for (nm in names(OUT)) { v <- OUT[[nm]]; if (is.null(v)) next
  if (is.character(v) || is.factor(v)) { emit("txt", nm, cl(as.character(v))); next }
  v <- as.numeric(v); if (length(v) == 1) emit("val", nm, v) else for (i in seq_along(v)) emit("val", sprintf("%s[%d]", nm, i), v[i]) }
done("ok")
