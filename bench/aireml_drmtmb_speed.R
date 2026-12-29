# Whole-fit times on data exported with AIREML_DATA by the two Julia speed scripts (#2065).
# Rscript bench/aireml_drmtmb_speed.R out.csv data_dir library case repeats [REML|ML|both] [parameters.csv]
# The optional parameter table uses log SDs and natural correlations. Means under REML are absent from the optimiser vector.
a <- commandArgs(TRUE)
stopifnot(length(a) %in% 5:7)
suppressPackageStartupMessages({library(drmTMB, lib.loc = a[3]); library(ape)})
stopifnot(packageVersion("drmTMB") >= "0.9.0")
case <- a[4]
repeats <- as.integer(a[5])
method <- if (length(a) >= 6) a[6] else "REML"
stopifnot(method %in% c("REML", "ML", "both"), is.finite(repeats), repeats > 0)
methods <- if (method == "both") c("ML", "REML") else method
files <- file.path(a[2], paste0(case, "_", 1:10))
present <- which(file.exists(paste0(files, ".csv")))
if (!length(present) || !identical(present, seq_along(present)))
  stop("Expected consecutively numbered data sets starting at 1 for ", case)
panels <- file.exists(paste0(files[present], "_julia.csv"))
if (any(panels) && !all(panels))
  stop("Missing Julia parameter tables for part of ", case)

parameters <- function(fit, k, method, two) {
  b <- unlist(coef(fit), use.names = FALSE)
  V <- vcov(fit)
  extra <- grepl("^(log_sd_phylo|eta_cor_phylo)$", names(fit$opt$par))
  s <- fit$opt$par[extra]
  stopifnot(length(b) == nrow(V), length(s) == if (two) 3L else 1L,
            identical(names(fit$opt$par), rownames(fit$sdr$cov.fixed)))
  term <- c(rownames(V), if (two) c("log_sd1", "log_sd2", "group_cor") else "log_sd1")
  estimate <- c(b, s)
  se <- sqrt(c(diag(V), diag(fit$sdr$cov.fixed)[extra]))
  if (two) {
    # The two reported correlations use a bounded tanh link. Evaluate
    # the derivative on each fitted scale, including the 0.999999 limit.
    j <- match(c("rho12:(Intercept)", "group_cor"), term)
    term[j[1]] <- "rho12"
    se[j] <- se[j] * 0.999999 * (1 - tanh(estimate[j])^2)
    estimate[j] <- c(predict(fit, dpar = "rho12")[1], unlist(fit$corpars))
  }
  data.frame(case, dataset = k, method, loglik = as.numeric(logLik(fit)),
             term, estimate, se, row.names = NULL)
}

compare_julia <- function(ref, file, method) {
  jl <- read.csv(file)
  jl <- jl[jl$method == method, ]
  algorithms <- if (method == "ML") "lbfgs" else c("lbfgs", "auto")
  stopifnot(setequal(jl$algorithm, algorithms))
  gaps <- lapply(algorithms, function(algo) {
    rows <- jl[jl$algorithm == algo, ]
    stopifnot(!anyDuplicated(rows$term), setequal(rows$term, ref$term))
    cols <- c("loglik", "estimate", "se")
    abs(rows[match(ref$term, rows$term), cols] - ref[cols])
  })
  expected <- ifelse(jl$algorithm == "lbfgs", "lbfgs",
                     if ("group_cor" %in% ref$term) "aireml" else "decomposed")
  values <- do.call(rbind, gaps)
  list(gaps = vapply(values, max, numeric(1)),
       ok = isTRUE(all(as.logical(jl$converged))) && identical(jl$finished, expected) &&
            all(is.finite(as.matrix(values))))
}

out <- params <- NULL
for (k in present) {
  f <- files[k]
  d <- read.csv(paste0(f, ".csv"))
  two <- "y2" %in% names(d)
  tree <- K <- NULL
  has_tree <- file.exists(paste0(f, ".nwk"))
  if (has_tree == file.exists(paste0(f, "_K.csv")))
    stop("Supply exactly one tree or relatedness matrix for ", f)
  if (has_tree) {
    tree <- read.tree(paste0(f, ".nwk"))
  } else {
    K <- as.matrix(read.csv(paste0(f, "_K.csv"), header = FALSE))
    stopifnot(isSymmetric(K, check.attributes = FALSE))
    K <- (K + t(K)) / 2
    dimnames(K) <- list(seq_len(nrow(K)), seq_len(nrow(K)))
  }
  d$id <- factor(d$id, levels = if (is.null(tree)) rownames(K) else tree$tip.label)
  xs <- grep("^x[0-9]*$", names(d), value = TRUE)
  stopifnot(length(xs) > 0L, !anyNA(d), all(tabulate(d$id, nlevels(d$id)) > 0L))
  bar <- if (two) "1 | p | id" else "1 | id"
  term <- if (is.null(tree)) "relmat(%s, K = K)" else "phylo(%s, tree = tree)"
  fm <- function(y) reformulate(c(xs, sprintf(term, bar)), response = y)
  b <- if (two) {
    do.call(bf, list(mu1 = fm("y1"), mu2 = fm("y2"), sigma1 = ~1, sigma2 = ~1, rho12 = ~1))
  } else do.call(bf, list(fm("y"), sigma = ~1))
  for (method in methods) {
    one <- function(i) {
      t <- system.time(fit <- drmTMB(b, family = if (two) biv_gaussian() else gaussian(),
                                    data = d, REML = method == "REML"))
      list(elapsed = t[["elapsed"]], fit = fit, index = i)
    }
    if (k == 1L) one(0L)
    runs <- lapply(seq_len(repeats), one)
    best <- runs[[which.min(vapply(runs, function(r) r$elapsed, numeric(1)))]]
    fit <- best$fit
    ok <- vapply(runs, function(r) r$fit$opt$convergence == 0L &&
                   isTRUE(r$fit$pd_hessian) && is.finite(logLik(r$fit)), logical(1))
    row <- data.frame(case, dataset = k, drmtmb_s = best$elapsed,
        loglik = as.numeric(logLik(fit)), code = fit$opt$convergence,
        method, fastest_repeat = best$index, r_all_ok = all(ok),
        objective_evals = unname(fit$opt$evaluations["function"]),
        gradient_evals = unname(fit$opt$evaluations["gradient"]))
    jl <- paste0(f, "_julia.csv")
    if (file.exists(jl) || length(a) == 7L) {
      ref <- parameters(fit, k, method, two)
      if (length(a) == 7L) params <- rbind(params, ref)
      if (file.exists(jl)) {
        compared <- compare_julia(ref, jl, method)
        row$julia_ok <- compared$ok
        for (nm in names(compared$gaps))
          row[[paste0("max_abs_", nm)]] <- compared$gaps[[nm]]
      }
    }
    out <- rbind(out, row)
  }
}
write.csv(out, a[1], row.names = FALSE, quote = FALSE)
if (length(a) == 7L) write.csv(params, a[7], row.names = FALSE, quote = FALSE)
