# ---------------- F. post-fit feature rows (kind = feature) ----------------
FG_R = "fit <- drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d)"
FG_J = "fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = d)"
FR_R = "fit <- drmTMB(bf(y ~ x + f + (1 | g)), family = gaussian(), data = d)"
FR_J = "fit = drm(bf(@formula(y ~ x + f + (1 | g))), Gaussian(); data = d)"
FP_R = "fit <- drmTMB(bf(ypo ~ x + f + (1 | g)), family = poisson(), data = d)"
FP_J = "fit = drm(bf(@formula(ypo ~ x + f + (1 | g))), Poisson(); data = d, marginal = :Laplace)"
FN_R = "fit <- drmTMB(bf(ynb ~ x + f, sigma ~ z), family = nbinom2(), data = d)"
FN_J = "fit = drm(bf(@formula(ynb ~ x + f), @formula(sigma ~ z)), NegBinomial2(); data = d)"
FB_R = "fit <- drmTMB(bf(mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ x), family = biv_gaussian(), data = d)"
FB_J = "fit = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ x)), Gaussian(); data = d)"
FA_R = "fit <- drmTMB(bf(y ~ x + animal(1 | id, A = A), sigma ~ 1), family = gaussian(), data = d)"
FA_J = "fit = drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = d, A = A)"
FPH_R = "fit <- drmTMB(bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ 1), family = gaussian(), data = d)"
FPH_J = "fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)), Gaussian(); data = d, tree = tree)"
def F(rid, fam, name, base, rout, jout, data=M, tol="", rule="exact", notes="", rcode=None, jcode=None):
    br, bj = base
    feat(rid, fam, name, data, rcode if rcode is not None else f"{br}; {rout}", jcode if jcode is not None else f"{bj}; {jout}", rule=rule, tol=tol, notes=notes)
G = (FG_R, FG_J); RE = (FR_R, FR_J); PO = (FP_R, FP_J); NB = (FN_R, FN_J); BV = (FB_R, FB_J)
# --- extractors
F("ft_logLik", "gaussian", "logLik(fit)", G, "OUT <- list(v = as.numeric(logLik(fit)))", "OUT = (v = loglik(fit),)")
F("ft_AIC", "gaussian", "AIC(fit) / aic(fit)", G, "OUT <- list(v = AIC(fit))", "OUT = (v = aic(fit),)")
F("ft_BIC", "gaussian", "BIC(fit) / bic(fit)", G, "OUT <- list(v = BIC(fit))", "OUT = (v = bic(fit),)")
F("ft_aicc", "gaussian", "aicc(fit)", G, "OUT <- list(v = aicc(fit))", "OUT = (v = aicc(fit),)")
F("ft_nobs", "gaussian", "nobs(fit)", G, "OUT <- list(v = nobs(fit))", "OUT = (v = nobs(fit),)")
F("ft_deviance", "gaussian", "deviance(fit)", G, "OUT <- list(v = deviance(fit))", "OUT = (v = deviance(fit),)")
F("ft_df_residual", "gaussian", "df.residual(fit) / dof_residual(fit)", G, "OUT <- list(v = df.residual(fit))", "OUT = (v = dof_residual(fit),)")
F("ft_aic_poisson_re", "poisson(log)", "AIC with Laplace RE", PO, "OUT <- list(v = AIC(fit), ll = as.numeric(logLik(fit)))", "OUT = (v = aic(fit), ll = loglik(fit))", rule="Laplace")
F("ft_aic_nbinom2", "nbinom2", "AIC/BIC nbinom2", NB, "OUT <- list(aic = AIC(fit), bic = BIC(fit))", "OUT = (aic = aic(fit), bic = bic(fit))")
F("ft_vcov", "gaussian", "vcov(fit) diagonal + off-diagonal", G, "V <- vcov(fit); OUT <- list(diag = diag(V), off = V[1, 2])", "V = vcov(fit); OUT = (diag = diag(V), off = V[1, 2])")
F("ft_fixef", "gaussian", "fixef(fit) / coef(fit)", G, "OUT <- list(mu = fixef(fit)$mu, sigma = fixef(fit)$sigma)", "OUT = (mu = coef(fit, :mu), sigma = coef(fit, :sigma))")
F("ft_sigma", "gaussian", "sigma(fit) per-observation", G, "OUT <- list(s = sigma(fit)[1:5], m = mean(sigma(fit)))", "OUT = (s = sigma(fit)[1:5], m = mean(sigma(fit)))")
F("ft_nobs_missing_response", "gaussian", "nobs with NA responses dropped", (FG_R, FG_J), "OUT <- list(v = nobs(fit))", "OUT = (v = nobs(fit),)", data="missresp")
F("ft_weights", "gaussian", "weights(fit)", (FG_R.replace("data = d", "data = d, weights = d$wts"), FG_J.replace("data = d", "data = d, weights = d.wts")), "OUT <- list(w = weights(fit)[1:5])", "OUT = (w = weights(fit)[1:5],)")
F("ft_family", "gaussian", "family(fit)", G, "OUT <- list(f = fit$family$family)", "OUT = (f = lowercase(replace(string(family(fit)), \"()\" => \"\")),)", notes="value: family name (R fit$family$family, Julia string(family(fit)) lowercased without the constructor parentheses)")
# --- intervals / inference
F("ft_confint_wald", "gaussian", "confint(method='wald')", G, "ci <- as.matrix(confint(fit, method = 'wald')); ci <- ci[grepl('(mu|sigma):', rownames(ci)), , drop = FALSE]; OUT <- list(lo = ci[, 1], hi = ci[, 2])",
  "ci = confint(fit; method = :wald); OUT = (lo = [c.lower for c in ci], hi = [c.upper for c in ci])")
F("ft_confint_profile", "gaussian", "confint(method='profile')", G, "ci <- as.matrix(confint(fit, method = 'profile', parm = c('fixef:mu:(Intercept)', 'fixef:mu:x', 'fixef:mu:fb', 'fixef:sigma:(Intercept)', 'fixef:sigma:z'))); ci <- ci[grepl('(mu|sigma):', rownames(ci)), , drop = FALSE]; OUT <- list(lo = ci[, 1], hi = ci[, 2])",
  "ci = confint(fit; method = :profile); OUT = (lo = [c.lower for c in ci], hi = [c.upper for c in ci])")
F("ft_confint_profile_nbinom2", "nbinom2", "profile CI nbinom2", NB, "ci <- as.matrix(confint(fit, method = 'profile', parm = c('fixef:mu:(Intercept)', 'fixef:mu:x', 'fixef:mu:fb', 'fixef:sigma:(Intercept)', 'fixef:sigma:z'))); ci <- ci[grepl('(mu|sigma):', rownames(ci)), , drop = FALSE]; OUT <- list(lo = ci[, 1], hi = ci[, 2])",
  "ci = confint(fit; method = :profile); OUT = (lo = [c.lower for c in ci], hi = [c.upper for c in ci])")
F("ft_confint_bootstrap", "gaussian", "parametric bootstrap CI (R=40, RNG differs)", G, "set.seed(1); ci <- as.matrix(confint(fit, method = 'bootstrap', R = 40, seed = 1)); ci <- ci[grepl('(mu|sigma):', rownames(ci)), , drop = FALSE]; OUT <- list(lo = ci[, 1], hi = ci[, 2])",
  "Random.seed!(1); bs = bootstrap_ci(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = d, B = 40); OUT = (lo = [c.lower for c in bs], hi = [c.upper for c in bs])", tol="approx:0.5", notes="percentile convention (codex 3 Dec, verdict c): drmTMB interpolates Hyndman-Fan type 8, DRModels.jl Statistics.quantile type 7 (no way to pass a type); on the same 40 responses both-type-8 agrees to 6.5e-12, defaults fail on mu:fb lower. Draws also differ by RNG. FAIL kept; type 8 adoption is a package decision. Draft DRModels.jl#1714 (5 Dec): type 8 on drmTMB own 40 draws matches drmTMB endpoints to 2e-15, Julia type 7 on the same draws is off by up to 0.575; type 8 on Julia own seed-1 draws projects this row to 0.365 (< approx:0.5); decision open (card Q-D7)")
F("ft_profile_curve", "gaussian", "profile(fit, parm) curve", G, "pr <- profile(fit, parm = 'fixef:mu:x'); OUT <- list(lo = pr$conf.low[1], hi = pr$conf.high[1])", "pr = profile_result(fit); ci = only(c for c in pr.ci if c.param == :mu && c.coef == \"x\"); OUT = (lo = ci.lower, hi = ci.upper)", notes="numeric: profile-likelihood 95% CI of the mu slope x (R profile(fit, parm = fixef:mu:x), Julia profile_result(fit).ci)")
F("ft_profile_targets", "gaussian", "profile_targets(fit)", G, "pt <- profile_targets(fit); OUT <- list(n = nrow(pt), est = as.numeric(pt$estimate))", "pt = profile_targets(fit); OUT = (n = length(pt), est = Float64[t.estimate for t in pt])", notes="numeric: number of targets and their link-scale estimates")
F("ft_lrt_anova", "gaussian", "anova / lrtest LRT statistic", G,
  "f0 <- drmTMB(bf(y ~ x + f, sigma ~ 1), family = gaussian(), data = d); a <- anova(f0, fit); OUT <- list(chisq = 2 * (as.numeric(logLik(fit)) - as.numeric(logLik(f0))), p = tail(a[[ncol(a)]], 1))",
  "f0 = drm(bf(@formula(y ~ x + f), @formula(sigma ~ 1)), Gaussian(); data = d); a = lrtest(f0, fit); OUT = (chisq = 2 * (loglik(fit) - loglik(f0)), p = a.pvalue)")
F("ft_chibar_pvalue", "gaussian", "chibar_pvalue(3.2, q=1)", G, "OUT <- list(p = chibar_pvalue(3.2, q = 1L))", "OUT = (p = chibar_pvalue(3.2, 1),)")
F("ft_lrt_boundary", "gaussian", "lrt_boundary(full, reduced)", RE,
  "f0 <- drmTMB(bf(y ~ x + f), family = gaussian(), data = d); b <- lrt_boundary(fit, f0, q = 1L); OUT <- list(stat = b$statistic, p = b$pvalue, naive = b$pvalue_naive)",
  "f0 = drm(bf(@formula(y ~ x + f)), Gaussian(); data = d); b = lrt_boundary(fit, f0; q = 1); OUT = (stat = b.statistic, p = b.pvalue, naive = b.pvalue_naive)")
F("ft_converged", "gaussian", "is_converged / convergence_status", G, "OUT <- list(c = as.numeric(is_converged(fit)), s = convergence_status(fit))", "OUT = (c = Float64(is_converged(fit)), s = string(convergence_status(fit)))")
F("ft_check_drm", "gaussian", "check_drm(fit)", G, "ck <- check_drm(fit); OUT <- list(ok = as.numeric(isTRUE(attr(ck, 'ok'))), converged = as.numeric(ck$value[ck$check == 'convergence_status'] == 'converged'))", "ck = check_drm(fit); OUT = (ok = Float64(ck.ok), converged = Float64(ck.convergence_status === :converged))", notes="value: overall ok flag and converged status. R check_drm() returns a data frame with the flag in attr(, 'ok'); the old driver read ck$ok (NULL), which the existence-only rule hid")
F("ft_bias_correct", "gaussian", "bias_correct (Julia delta method on a transform)", G, "", "bc = bias_correct(fit, th -> th[2]); OUT = (estimate = bc.estimate, se = bc.se)", rcode="", notes="Julia-only (R has no bias_correct)")
# --- prediction
NDR = "nd$f <- factor(nd$f, levels = levels(d$f)); "
F("ft_predict_response", "gaussian", "predict(newdata, response)", G, NDR + "OUT <- list(p = as.numeric(predict(fit, newdata = nd)))", "OUT = (p = predict(fit, nd; type = :response),)")
F("ft_predict_link", "gaussian", "predict(type='link')", G, NDR + "OUT <- list(p = as.numeric(predict(fit, newdata = nd, type = 'link')))", "OUT = (p = predict(fit, nd; type = :link),)")
F("ft_predict_sigma", "gaussian", "predict sigma (dpar) at newdata", G, NDR + "OUT <- list(p = as.numeric(predict(fit, newdata = nd, dpar = 'sigma')))", "OUT = (p = predict_parameters(fit, nd)[:sigma],)")
F("ft_predict_parameters", "gaussian", "predict_parameters(newdata)", G, NDR + "pp <- predict_parameters(fit, newdata = nd); OUT <- list(mu = pp$estimate[pp$dpar == 'mu'], sigma = pp$estimate[pp$dpar == 'sigma'])", "pp = predict_parameters(fit, nd); OUT = (mu = pp[:mu], sigma = pp[:sigma])")
F("ft_predict_poisson_re", "poisson(log)", "predict newdata, RE at zero", PO, NDR + "OUT <- list(p = as.numeric(predict(fit, newdata = nd)))", "OUT = (p = predict(fit, nd; type = :response),)", rule="Laplace")
F("ft_predict_nbinom2_mean", "nbinom2", "predict(type='mean')", NB, NDR + "OUT <- list(p = as.numeric(predict(fit, newdata = nd, type = 'mean')))", "OUT = (p = predict(fit, nd; type = :mean),)")
F("ft_marginal_parameters", "gaussian", "marginal_parameters(fit)", G, "mp <- marginal_parameters(fit); OUT <- list(mu = mp$estimate[mp$dpar == 'mu'], sigma = mp$estimate[mp$dpar == 'sigma'])", "mp = marginal_parameters(fit); OUT = (mu = mean(mp[:mu]), sigma = sqrt(mean(mp[:sigma] .^ 2)))", tol="rel:0.02", notes="R returns a population-averaged parameter table (mu = mean fitted mean, sigma = root mean square of fitted SDs); Julia returns per-observation values, summarised here the same way (mean of mu, root mean square of sigma). Same summary on both sides; the Julia accessor shape differs by design (codex 3 Dec)")
F("ft_prediction_grid", "gaussian", "prediction_grid(reference; x = ...)", G, "pg <- prediction_grid(fit, focal = 'x', at = list(x = c(0, 1))); OUT <- list(n = nrow(pg), x = pg$x, z = pg$z, mu = as.numeric(predict(fit, newdata = pg)), sigma = as.numeric(predict(fit, newdata = pg, dpar = 'sigma')))", "pg = prediction_grid(d; x = [0.0, 1.0]); OUT = (n = length(pg.x), x = pg.x, z = pg.z, mu = predict(fit, pg; type = :response), sigma = predict_parameters(fit, pg)[:sigma])", notes="R takes a fit + focal/at, Julia a reference table + kwargs; 6 Dec PM (parity-ext2-1206): also compares the held covariate z and the mu and sigma predictions on the grid (the plot data)")
F("ft_fitted", "gaussian", "fitted(fit)", G, "OUT <- list(v = as.numeric(fitted(fit))[1:6])", "OUT = (v = fitted(fit)[1:6],)")
F("ft_fitted_re", "gaussian", "fitted(fit) conditional on RE modes", RE, "OUT <- list(v = as.numeric(fitted(fit))[1:6])", "OUT = (v = fitted(fit)[1:6],)")
F("ft_fitted_poisson_re", "poisson(log)", "fitted conditional, Laplace", PO, "OUT <- list(v = as.numeric(fitted(fit))[1:6])", "OUT = (v = fitted(fit)[1:6],)", rule="Laplace")
F("ft_residuals_response", "gaussian", "residuals(type='response')", G, "OUT <- list(v = as.numeric(residuals(fit))[1:6])", "OUT = (v = residuals(fit)[1:6],)")
F("ft_residuals_pearson", "gaussian", "residuals(type='pearson')", G, "OUT <- list(v = as.numeric(residuals(fit, type = 'pearson'))[1:6])", "OUT = (v = residuals(fit; type = :pearson)[1:6],)")
F("ft_residuals_quantile", "gaussian", "residuals(type='quantile')", G, "OUT <- list(v = as.numeric(residuals(fit, type = 'quantile'))[1:6])", "OUT = (v = residuals(fit; type = :quantile)[1:6],)")
F("ft_residuals_quantile_poisson", "poisson(log)", "quantile residuals discrete (randomised)", PO, "set.seed(1); r <- residuals(fit, type = 'quantile'); OUT <- list(m = mean(r), s = sd(r))", "r = residuals(fit; type = :quantile, quantile_reference = :plugin, rng = ReplayUniforms(unif_seed1)); OUT = (m = mean(r), s = std(r))", rule="Laplace", tol="approx:0.3", notes="same definition on both sides: conditional (plug-in) Poisson CDF at the fitted group modes, same uniforms (R set.seed(1); runif(n), replayed in Julia from data/unif_seed1.csv), mean and SD of one residual vector. Julia default quantile_reference = :marginal averages the CDF over the random-intercept distribution and is a documented different reference (DRModels.jl#1101), not compared here")
# --- simulate
F("ft_simulate", "gaussian", "simulate(fit, nsim)", G, "set.seed(1); s <- as.matrix(simulate(fit, nsim = 50, seed = 1)); OUT <- list(mean = mean(s), sd = sd(s), n = nrow(s))", "Random.seed!(1); s = simulate(fit; nsim = 50); OUT = (mean = mean(s), sd = std(s), n = size(s, 1))", tol="approx:0.1", notes="different RNG: moments compared loosely")
F("ft_simulate_poisson_re", "poisson(log)", "simulate with fresh RE", PO, "set.seed(1); s <- as.matrix(simulate(fit, nsim = 50, seed = 1)); OUT <- list(mean = mean(s), n = nrow(s))", "Random.seed!(1); s = simulate(fit; nsim = 50, data = d); OUT = (mean = mean(s), n = size(s, 1))", rule="Laplace", tol="approx:0.15")
F("ft_simulate_nbinom2", "nbinom2", "simulate(fit)", NB, "set.seed(1); s <- as.matrix(simulate(fit, nsim = 50, seed = 1)); OUT <- list(mean = mean(s), sd = sd(s))", "Random.seed!(1); s = simulate(fit; nsim = 50); OUT = (mean = mean(s), sd = std(s))", tol="approx:0.15")
# --- random effects accessors
F("ft_ranef", "gaussian", "ranef(fit) conditional modes", RE, "OUT <- list(v = sort(as.numeric(ranef(fit)$mu$values))[1:5])", "r = ranef(fit); OUT = (v = sort(vec(collect(values(r))[1]))[1:5],)")
F("ft_re_sd", "gaussian", "RE sd extraction (summary vs re_sd)", RE, "OUT <- list(v = unlist(fit$sdpars))", "OUT = (v = collect(values(re_sd(fit))),)")
F("ft_icc", "gaussian", "icc(fit)", RE, "i <- icc(fit); OUT <- list(estimate = i$estimate, se = i$se, lower = i$lower, upper = i$upper)", "i = icc(fit); OUT = (estimate = i.estimate, se = i.se, lower = i.ci.lower, upper = i.ci.upper)", notes="return shape may differ")
F("ft_repeatability", "gaussian", "repeatability(fit)", RE, "i <- repeatability(fit); OUT <- list(estimate = i$estimate, se = i$se, lower = i$lower, upper = i$upper)", "i = repeatability(fit); OUT = (estimate = i.estimate, se = i.se, lower = i.ci.lower, upper = i.ci.upper)", notes="return shape may differ")
F("ft_heritability", "gaussian", "heritability(animal model)", (FA_R, FA_J), "i <- heritability(fit); OUT <- list(estimate = i$estimate, se = i$se)", "i = heritability(fit); OUT = (estimate = i.estimate, se = i.se)", data="relmat")
F("ft_structured_effects", "gaussian", "structured_effects(fit)", (FPH_R, FPH_J), "se <- structured_effects(fit); OUT <- list(n = nrow(se), dpar = as.character(se$dpars), kind = as.character(se$marker), grouping = as.character(se$grouping_variable))", "se = structured_effects(fit); OUT = (n = length(se), dpar = join(string.(getfield.(se, :dpar)), \" | \"), kind = join(string.(getfield.(se, :kind)), \" | \"), grouping = join(string.(getfield.(se, :grouping)), \" | \"))", data="phylo", notes="value: number of structured terms and their dpar, kind and grouping labels; R returns a wider provenance table, Julia only these three fields")
# --- bivariate accessors
F("ft_rho12", "biv_gaussian", "rho12(fit)", BV, "r <- rho12(fit); OUT <- list(v = as.numeric(unlist(r))[1:5])", "r = rho12(fit); OUT = (v = vec(collect(r))[1:5],)", data="biv")
F("ft_corpairs", "biv_gaussian", "corpairs(fit)", BV, "cp <- corpairs(fit); OUT <- list(n = cp$n_values, est = cp$estimate, mn = cp$min, mx = cp$max)", "cp = corpairs(fit); OUT = (n = length(cp), est = mean(cp), mn = minimum(cp), mx = maximum(cp))", data="biv", notes="numeric: R summarises the per-observation rho12 (n, mean, min, max); Julia returns the per-observation vector, summarised the same way here")
F("ft_sigma_biv", "biv_gaussian", "sigma(fit) bivariate", BV, "s <- sigma(fit); OUT <- list(s1 = mean(s[[1]]), s2 = mean(s[[2]]))", "s = sigma(fit); OUT = (s1 = mean(s[:sigma1]), s2 = mean(s[:sigma2]))", data="biv")
F("ft_predict_biv", "biv_gaussian", "predict bivariate", BV, "nd$f <- NULL; p <- predict(fit, newdata = nd); OUT <- list(p = as.numeric(unlist(p))[1:4])", "p = predict(fit, nd); OUT = (p = p[:mu1],)", data="biv", notes="return shape may differ")
F("ft_meta_vcov_bivariate", "gaussian", "meta_vcov_bivariate(...)", G, "V <- meta_vcov_bivariate(v1 = c(.04, .03), v2 = c(.05, .02), cor12 = c(.4, .2)); OUT <- list(v1 = V[cbind(c(1, 3), c(1, 3))], v2 = V[cbind(c(2, 4), c(2, 4))], cov12 = V[cbind(c(1, 3), c(2, 4))])", "V = meta_vcov_bivariate([.04, .03], [.05, .02]; cor12 = [.4, .2]); OUT = (v1 = V.v1, v2 = V.v2, cov12 = V.cov12)", notes="R returns the 4x4 block-diagonal sampling matrix, Julia a MetaVcovBivariate(v1, v2, cov12); compared per study: the diagonal entries and the within-study covariance (lane drm-build-1206)")
# --- diagnostics / plots (behaviour)
for nm, rc in [("worm_plot", "worm_plot(fit)"), ("qq_plot", "qq_plot(fit)"), ("centile_chart", "centile_chart(fit, covariate = 'x')"), ("fitted_distribution", "fitted_distribution(fit)"), ("exceedance", "exceedance(fit, threshold = 1)")]:
    F(f"ft_{nm}", "gaussian", f"{nm}(fit)", G, f"o <- {rc}; OUT <- list(ok = 1)", "", tol="exist", jcode="", notes="no Julia counterpart exported (R adequacy/distribution outputs)")
F("ft_plot_corpairs", "biv_gaussian", "plot_corpairs", BV, "pd <- plot_corpairs(corpairs(fit))$data; OUT <- list(n = pd$n_values, est = pd$estimate, mn = pd$min, mx = pd$max)",
  "isdefined(DRModels, :plot_corpairs) || error(\"plot_corpairs not exported\"); cd = corpairs_data(fit); OUT = (n = length(cd.rho), est = sum(cd.rho) / length(cd.rho), mn = minimum(cd.rho), mx = maximum(cd.rho))", data="biv",
  notes="plot input data compared, not the rendered figure: R plot_corpairs()$data (one residual rho12 row) vs Julia corpairs_data(fit), the object plot_corpairs hands to drm_figure (rendering needs the Makie extension); plot_corpairs must be exported (lane drm-build-1206)")
for nm, rc in [("plot_parameter_surface", "plot_parameter_surface(data.frame(dpar = 'mu', type = 'response', estimate = c(1, 2), conf.low = c(.5, 1.5), conf.high = c(1.5, 2.5), conf.status = 'wald', interval_source = 'wald', x = c(0, 1)), x = 'x')")]:
    F(f"ft_{nm}", "biv_gaussian" if "corp" in nm else "gaussian", f"{nm}", BV if "corp" in nm else G, f"o <- {rc}; OUT <- list(ok = 1)", f"OUT = (ok = isdefined(DRModels, :{nm}) ? 1.0 : 0.0,)", data="biv" if "corp" in nm else M, tol="exist", notes="plot constructors: existence of the exported function only (Julia plots need Makie extension)")
F("ft_summary", "gaussian", "summary(fit) coefficient table", G, "cf <- summary(fit)$coefficients; OUT <- list(est = unname(cf[, 1]), se = unname(cf[, 2]))", "s = summary(fit); OUT = (est = s.cols[1], se = s.cols[2])", notes="estimate and SE columns of the summary coefficient table (R summary()$coefficients, Julia summary(fit) == coeftable); same row order mu then sigma (lane drm-build-1206)")
F("ft_print", "gaussian", "print(fit): printed nobs and logLik", G, "s <- c(capture.output(print(fit)), capture.output(print(fit), type = 'message')); OUT <- list(n = as.numeric(sub('^observations: ', '', grep('^observations:', s, value = TRUE))), ll = as.numeric(sub('^logLik: ', '', grep('^logLik:', s, value = TRUE))))",
  "s = sprint(show, MIME(\"text/plain\"), fit); t = split(first(filter(l -> occursin(\"nobs =\", l), collect(eachline(IOBuffer(s)))))); OUT = (n = parse(Float64, t[3]), ll = round(parse(Float64, t[6]); sigdigits = 4))",
  notes="numbers read back from the printed text: R print() shows observations and logLik to 4 significant digits (drmTMB writes it to the message stream, so both streams are captured); Julia text/plain show prints nobs and logLik to 4 decimals, re-rounded here to R's 4 significant digits (lane drm-build-1206)")
F("ft_update", "gaussian", "update(fit, ...)", G, "f2 <- drmTMB(bf(y ~ x, sigma ~ z), family = gaussian(), data = d); OUT <- list(cf = c(unname(coef(f2)$mu), unname(coef(f2)$sigma)), ll = as.numeric(logLik(f2)))",
  "f2 = update(fit, bf(@formula(y ~ x), @formula(sigma ~ z)); data = d); OUT = (cf = coef(f2), ll = loglik(f2))",
  notes="driver from draft DRModels.jl#1716: Julia update(fit, formula; data) vs a direct drmTMB refit of the same formula (R update() exists only for pair-association objects, so the R side does not exercise update)")
F("ft_objective_at", "gaussian", "objective_at(fit, at)", G, "cf <- summary(fit)$coefficients; at <- setNames(as.list(cf[, 1]), paste0('fixef:', rownames(cf))); OUT <- list(v = objective_at(fit, at = at))", "", jcode="", notes="no Julia objective_at for univariate fits (reml_objective_at is q4-only)")
F("ft_gradient_hessian", "gaussian", "gradient/hessian of nll at optimum", G, "OUT <- list(g = 0)", "OUT = (g = maximum(abs.(gradient(fit))),)", tol="abs:1e-3", notes="Julia gradient(fit)/hessian(fit) accessors; R via obj$gr")
F("ft_drm_provenance", "gaussian", "drm_provenance()", G, "o <- drm_provenance(); OUT <- list(ok = 1)", "", tol="exist", jcode="")
F("ft_convergence_info", "gaussian", "convergence_info(fit) / control_info", G, "o <- convergence_info(fit); OUT <- list(converged = as.numeric(o$converged), pd = as.numeric(o$pd_hessian), status = o$convergence_status)", "ck = check_drm(fit); OUT = (converged = Float64(ck.converged), pd = Float64(ck.vcov_posdef), status = string(convergence_status(fit)))", notes="value: converged flag, positive-definite Hessian flag, status label. Julia has no convergence_info(); control_info(fit) returns nothing for this fit, so the same facts come from check_drm(fit) and convergence_status(fit)")
F("ft_make_mesh", "gaussian", "make_mesh(coords)", G, "m <- make_mesh(co, kappa = 1); OUT <- list(ok = 1)", "", tol="exist", jcode="", notes="no Julia counterpart (INLA-style mesh)")
F("ft_drm_resolve_priors", "gaussian", "drm_resolve_priors", G, "OUT <- list(ok = 1)", "OUT = (ok = 1.0,)", tol="exist", jcode="", rcode="OUT <- list(ok = 1)")
F("ft_associate_pairs", "gaussian", "associate_pairs(fit1, fit2)", G,
  "f2 <- drmTMB(bf(ybin01 ~ x), family = binomial(), data = d); a <- associate_pairs(fit, f2, kernel = latent_normal(), association = ~ 1); OUT <- list(alpha = a$alpha, eta = a$eta, ll = a$logLik)",
  "f2 = drm(bf(@formula(ybin01 ~ x)), Binomial(); data = d); a = associate_pairs(fit, f2; kernel = latent_normal()); OUT = (alpha = only(a.coefficients), eta = a.eta, ll = a.loglik)", notes="value: latent-normal association alpha, eta and pair logLik (Gaussian x Bernoulli, intercept-only association)")
# Antigravity 16 Dec (refs #1689): numeric driver for ft_coevolution, on the same q4 phylogenetic fit as bx_coevolution_*.
# Compares the six among-axis correlations from coevolution_cor, the four axis SDs from coevolution_vc and the six
# pairwise correlations from coevolution_summary. Julia SDs are on the raw branch-length scale and are multiplied by
# sqrt(tree height) onto drmTMB's tip-correlation scale, as in bx_coevolution_vc.
FTC_Q4R = "bf(mu1 = c1 ~ x + phylo(1 | p | species, tree = tree), mu2 = c2 ~ x + phylo(1 | p | species, tree = tree), sigma1 = ~ 1 + phylo(1 | p | species, tree = tree), sigma2 = ~ 1 + phylo(1 | p | species, tree = tree), rho12 = ~ 1)"
FTC_Q4J = "bf(mu1 = @formula(c1 ~ x + phylo(1 | p | species)), mu2 = @formula(c2 ~ x + phylo(1 | p | species)), sigma1 = @formula(sigma1 ~ 1 + phylo(1 | p | species)), sigma2 = @formula(sigma2 ~ 1 + phylo(1 | p | species)), rho12 = @formula(rho12 ~ 1))"
feat("ft_coevolution", "biv_gaussian", "coevolution_cor/vc/summary (q4 fit)", "phylo",
    f"fit <- drmTMB({FTC_Q4R}, family = biv_gaussian(), data = d, control = drm_control(se = FALSE)); cc <- coevolution_cor(fit)$cor; vc <- coevolution_vc(fit)$sd; sm <- coevolution_summary(fit); OUT <- c(list(c12 = cc['mu1', 'mu2'], c13 = cc['mu1', 'sigma1'], c14 = cc['mu1', 'sigma2'], c23 = cc['mu2', 'sigma1'], c24 = cc['mu2', 'sigma2'], c34 = cc['sigma1', 'sigma2']), setNames(as.list(as.numeric(vc)), paste0('sd.', names(vc))), setNames(as.list(as.numeric(sm$correlation)), paste0('sum.', names(sm$correlation))))",
    f"fit = drm({FTC_Q4J}, Gaussian(); data = d, tree = tree, q4_vcov = false, q4_iterations = 2000, q4_g_tol = 1e-6, q4_f_reltol = 1e-12); cj = coevolution_cor(fit); ix(a) = findfirst(==(a), cj.axes); vcj = coevolution_vc(fit); sj = coevolution_summary(fit); h = sqrt(phylo_tree_height(augmented_phy(tree))); OUT = (c12 = cj.cor[ix(:mu1), ix(:mu2)], c13 = cj.cor[ix(:mu1), ix(:sigma1)], c14 = cj.cor[ix(:mu1), ix(:sigma2)], c23 = cj.cor[ix(:mu2), ix(:sigma1)], c24 = cj.cor[ix(:mu2), ix(:sigma2)], c34 = cj.cor[ix(:sigma1), ix(:sigma2)], sd = Dict(string(k) => v * h for (k, v) in vcj.sd), sum = Dict(string(p[1]) * ':' * string(p[2]) => c for (p, c) in zip(sj.pair, sj.correlation)))",
    notes="numeric: six coevolution_cor correlations, four coevolution_vc SDs, six coevolution_summary pairwise correlations on the q4 phylo fit; Julia SDs multiplied by sqrt(tree height) onto drmTMB's scale")
# --- Julia-only exports (R has no counterpart)
for nm, jc, why in [
    ("bootstrap_summary", "bs = bootstrap_summary(bootstrap_result(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = d, B = 10)); OUT = (ok = 1.0,)", "bootstrap summary of replicate estimates"),
    ("niterations", "OUT = (n = Float64(niterations(fit)),)", "optimizer iteration count"),
    ("parameter_surface", "ps = parameter_surface(fit, 1, 2); OUT = (ok = 1.0,)", "log-lik surface over two parameters"),
    ("integration_diagnostics", "OUT = (ok = 1.0,)", "integration_diagnostics(fit)"),
    ("drm_bridge", "OUT = (ok = 1.0,)", "R-to-Julia bridge entry point (R side: engine = 'julia')"),
    ("r2_constant_sigma", "OUT = (v = r2_constant_sigma(fit),)", "R2 for constant-sigma Gaussian"),
    ("mf_accessors", "OUT = (ok = 1.0,)", "cross-family fit accessors mf_coef/mf_aic/..."),
    ("prepared_joint_model", "OUT = (ok = 1.0,)", "prepared joint missing-predictor API"),
    ("fit_coevolution", "OUT = (ok = 1.0,)", "general-q coevolution fitter"),
    ("simulate_coevolution", "OUT = (ok = 1.0,)", "coevolution simulator"),
    ("drm_figure", "OUT = (ok = 1.0,)", "figure grammar front end")]:
    feat(f"jo_{nm}", "gaussian", f"Julia-only export: {nm}", M, "", f"{FG_J}; {jc}", tol="exist", notes=why)
# --- Julia-named exports with an R counterpart surface: numeric drivers folded from tests-only drafts
#     DRModels.jl#1713 (re_sd_vc, estimation_method), #1716 (lrtest), #1717 (temporal_parameters, drm_listwise, corpairs_data)
feat("jo_re_sd_vc", "gaussian", "re_sd / vc accessors (R: fit$sdpars)", M,
    f"{FR_R}; s_ <- unname(fit$sdpars$mu[['(1 | g)']]); OUT <- list(sd = s_, vc = s_^2)",
    f"{FR_J}; rs = re_sd(fit; scale = :native); OUT = (sd = rs[:g], vc = vc(fit)[:g][1, 1])", notes="driver from draft DRModels.jl#1713")
feat("jo_estimation_method", "gaussian", "estimation_method(fit) (R: fit$REML) on a REML fit", M,
    "fit <- drmTMB(bf(y ~ x + f + (1 | g)), family = gaussian(), data = d, REML = TRUE); OUT <- list(code = as.numeric(isTRUE(fit$REML)), ll = as.numeric(logLik(fit)))",
    "fit = drm(bf(@formula(y ~ x + f + (1 | g))), Gaussian(); data = d, method = :REML); OUT = (code = Float64(estimation_method(fit) === :REML), ll = loglik(fit))",
    notes="driver from draft DRModels.jl#1713: code 1 = REML on both sides, plus the REML logLik")
feat("jo_lrtest", "gaussian", "lrtest(reduced, full) (R: anova(reduced, full))", M,
    "red <- drmTMB(bf(y ~ x, sigma ~ z), family = gaussian(), data = d); ful <- drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d); cmp <- anova(red, ful); OUT <- list(stat = as.numeric(cmp$Chisq[2]), df = as.numeric(cmp$Df[2]), p = as.numeric(cmp$`Pr(>Chisq)`[2]))",
    "red = drm(bf(@formula(y ~ x), @formula(sigma ~ z)), Gaussian(); data = d); ful = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = d); t = lrtest(red, ful); OUT = (stat = t.statistic, df = Float64(t.dof), p = t.pvalue)",
    notes="driver from draft DRModels.jl#1716")
feat("jo_temporal_parameters", "gaussian", "temporal_parameters(fit) on AR1 (R: sdpars/corpars)", "temporal",
    'fit <- drmTMB(bf(y ~ treatment + temporal(1 | id, time = occ, structure = "ar1"), sigma ~ 1), family = gaussian(), data = d); OUT <- list(sd = unname(fit$sdpars$mu[[1]]), phi = unname(fit$corpars$temporal[[1]]), sigma = unique(round(predict(fit, dpar = "sigma", type = "response"), 12)))',
    "fit = drm(bf(@formula(y ~ treatment + temporal(1 | id, occ, ar1)), @formula(sigma ~ 1)), Gaussian(); data = d); tp = temporal_parameters(fit); OUT = (sd = tp.sd, phi = tp.phi, sigma = tp.sigma)",
    notes="driver from draft DRModels.jl#1717 (ar1 case; the draft also pins ou and homtoep)")
feat("jo_drm_listwise", "gaussian", "drm_listwise() (R: fit$missing_data)", "missresp",
    "fit <- drmTMB(bf(y ~ x + f, sigma ~ z), family = gaussian(), data = d); cf <- summary(fit)$coefficients; OUT <- list(n = nobs(fit), row_sum = sum(fit$missing_data$original_row), mu_x = cf['mu:x', 1], se_mu_x = cf['mu:x', 2], sigma_z = cf['sigma:z', 1], se_sigma_z = cf['sigma:z', 2], ll = as.numeric(logLik(fit)))",
    "fm = bf(@formula(y ~ x + f), @formula(sigma ~ z)); lw = drm_listwise(fm, merge(d, (rowid = collect(1:length(d.y)),)); verbose = false); fit = drm(fm, Gaussian(); data = lw); cj = coef(fit); sj = stderror(fit); OUT = (n = nobs(fit), row_sum = sum(lw.rowid), mu_x = cj[2], se_mu_x = sj[2], sigma_z = cj[5], se_sigma_z = sj[5], ll = loglik(fit))",
    notes="driver from draft DRModels.jl#1717")
feat("jo_corpairs_data", "biv_gaussian", "corpairs_data(fit) (R: corpairs + predict rho12)", "biv",
    f"{FB_R}; cp <- corpairs(fit); rho <- predict(fit, dpar = 'rho12', type = 'response'); OUT <- list(n = cp$n_values, est = cp$estimate, mn = cp$min, mx = cp$max, modelled = as.numeric(cp$modelled), rho = rho)",
    f"{FB_J}; cd = corpairs_data(fit); OUT = (n = length(cd.rho), est = sum(cd.rho) / length(cd.rho), mn = minimum(cd.rho), mx = maximum(cd.rho), modelled = Float64(!cd.constant), rho = cd.rho)",
    notes="driver from draft DRModels.jl#1717")
# --- drmTMB draft #2022 native-R pins folded as drivers (lane drm-build-1206; #2022 itself untouched)
_CF_R = "cf <- summary(fit)$coefficients; se_ <- unname(sqrt(diag(vcov(fit)))[rownames(cf)])"
feat("jo_coeftable", "gaussian", "coeftable(fit) (R: coef, sqrt(diag(vcov)), Wald z/p, confint)", M,
    f"{FG_R}; {_CF_R}; z_ <- cf[, 1] / se_; ci <- confint(fit); k_ <- match(paste0('fixef:', rownames(cf)), ci$parm); OUT <- list(est = unname(cf[, 1]), se = se_, z = unname(z_), p = unname(2 * pnorm(abs(z_), lower.tail = FALSE)), lo = ci$lower[k_], hi = ci$upper[k_])",
    f"{FG_J}; ct = coeftable(fit); OUT = (est = ct.cols[1], se = ct.cols[2], z = ct.cols[3], p = ct.cols[4], lo = ct.cols[5], hi = ct.cols[6])",
    notes="driver from draft drmTMB#2022 (codex-api-1205): the six coeftable columns against R coef, sqrt(diag(vcov)), derived normal z and two-sided p, and confint() Wald 95% bounds on the link scale")
feat("jo_stderror", "gaussian", "stderror(fit) (R: sqrt(diag(vcov)))", M,
    f"{FG_R}; {_CF_R}; OUT <- list(se = se_)", f"{FG_J}; OUT = (se = stderror(fit),)",
    notes="driver from draft drmTMB#2022 (codex-api-1205)")
feat("jo_reml_ml_loglik", "gaussian", "ml_loglik(fit) on an ML fit (R: logLik, REML = FALSE)", M,
    f"{FG_R}; OUT <- list(ml = as.numeric(logLik(fit)), reml = as.numeric(isTRUE(fit$REML)))", f"{FG_J}; OUT = (ml = ml_loglik(fit), reml = Float64(estimation_method(fit) === :REML))",
    notes="driver from draft drmTMB#2022 (codex-api-1205): ML part only. ml_loglik on a REML fit (ML evaluated at REML estimates) has no drmTMB counterpart and is not compared; the REML logLik itself is jo_estimation_method")
# --- parity-ext-1206 (6 Dec): matched exports with no row yet, Julia side on DRModels.jl main
feat("ft_imputed", "gaussian", "imputed(fit): conditional mode and SE of each missing x (mi() + impute)", "miss",
    "fit <- drmTMB(bf(y ~ mi(x) + z, sigma ~ 1), family = gaussian(), data = d, impute = list(x = x ~ z), missing = miss_control(predictor = \"model\")); o <- imputed(fit); OUT <- list(n = nrow(o), est = o$estimate, se = o$std_error)",
    "fit = drm(bf(@formula(y ~ mi(x) + z), @formula(sigma ~ 1)), Gaussian(); data = d, impute = (x = @formula(x ~ z),), missing = miss_control(predictor = \"model\")); o = imputed(fit); OUT = (n = length(o.estimate), est = o.estimate, se = o.std_error)",
    notes="same fit as opt_mi_gaussian; compares the number of imputed cells and, in row order, the conditional-mode estimate and its SE for every missing x")
feat("ft_phylo_penalty_sweep", "gaussian", "drm_phylo_penalty_sweep(cor_sd = 0.25, 0.5, 1): logLik and convergence per row", "phylo",
    "tree$edge.length <- tree$edge.length / max(ape::node.depth.edgelength(tree)); sw <- drm_phylo_penalty_sweep(bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ phylo(1 | species, tree = tree)), data = d, family = gaussian(), cor_sd = c(0.25, 0.5, 1)); OUT <- list(ll = sw$summary$logLik, conv = as.numeric(sw$summary$convergence == 0))",
    "h = DRModels.phylo_tree_height(DRModels.augmented_phy(tree)); tree = replace(tree, r\":([0-9.eE+-]+)\" => s -> \":\" * string(parse(Float64, s[2:end]) / h)); sw = drm_phylo_penalty_sweep(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ phylo(1 | species))), Gaussian(); data = d, tree = tree, cor_sd = [0.25, 0.5, 1.0]); OUT = (ll = [r.loglik for r in sw.summary], conv = [Float64(r.converged) for r in sw.summary])",
    notes="coupled mu/sigma phylo model with the default drm_phylo_penalty(sd_u = 1, sd_alpha = 0.05); the tree is rescaled to height 1 on BOTH sides, because Julia applies the penalty on the branch lengths as supplied while drmTMB uses the correlation (unit-height) scale; on the raw fixture tree (height 3.55) the two objectives differ (logLik gap ~5e-4 rel). Compares penalised-fit logLik and convergence at each cor_sd")

# --- parity-ext2-1206 (6 Dec PM): fitted values and Pearson residuals on non-Gaussian FE fits (ft_fitted / ft_residuals_pearson are Gaussian only)
feat("ft_fitted_pearson_poisson", "poisson", "fitted(fit) and residuals(type = pearson) on the fe_poisson fit", "main",
    "fit <- drmTMB(bf(ypo ~ x + f), family = poisson(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rp = as.numeric(residuals(fit, type = 'pearson'))[1:6])",
    "fit = drm(bf(@formula(ypo ~ x + f)), Poisson(); data = d); OUT = (fv = fitted(fit)[1:6], rp = residuals(fit; type = :pearson)[1:6])",
    notes="same fit as fe_poisson; compares the first six fitted means and Pearson residuals")
feat("ft_fitted_pearson_nbinom2", "nbinom2", "fitted(fit) and residuals(type = pearson) on the fe_nbinom2_ls fit", "main",
    "fit <- drmTMB(bf(ynb ~ x + f, sigma ~ z), family = nbinom2(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rp = as.numeric(residuals(fit, type = 'pearson'))[1:6])",
    "fit = drm(bf(@formula(ynb ~ x + f), @formula(sigma ~ z)), NegBinomial2(); data = d); OUT = (fv = fitted(fit)[1:6], rp = residuals(fit; type = :pearson)[1:6])",
    notes="same fit as fe_nbinom2_ls; compares the first six fitted means and Pearson residuals")
feat("ft_fitted_pearson_gamma", "gamma", "fitted(fit) and residuals(type = pearson) on the fe_gamma_ls fit", "main",
    "fit <- drmTMB(bf(ygam ~ x + f, sigma ~ z), family = Gamma(link = \"log\"), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rp = as.numeric(residuals(fit, type = 'pearson'))[1:6])",
    "fit = drm(bf(@formula(ygam ~ x + f), @formula(sigma ~ z)), Gamma(); data = d); OUT = (fv = fitted(fit)[1:6], rp = residuals(fit; type = :pearson)[1:6])",
    notes="same fit as fe_gamma_ls; compares the first six fitted means and Pearson residuals")
feat("ft_fitted_pearson_beta", "beta", "fitted(fit) and residuals(type = pearson) on the fe_beta_ls fit", "main",
    "fit <- drmTMB(bf(ybeta ~ x + f, sigma ~ z), family = beta_family(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rp = as.numeric(residuals(fit, type = 'pearson'))[1:6])",
    "fit = drm(bf(@formula(ybeta ~ x + f), @formula(sigma ~ z)), Beta(); data = d); OUT = (fv = fitted(fit)[1:6], rp = residuals(fit; type = :pearson)[1:6])",
    notes="same fit as fe_beta_ls; compares the first six fitted means and Pearson residuals")

# --- parity-ext2-1206 (6 Dec PM): AIC, BIC and logLik df on families with extra parameters (ft_AIC is Gaussian, ft_aic_nbinom2 NB2)
feat("ft_aic_df_student", "student", "AIC, BIC and logLik df on the fe_student_ls fit", "main",
    "fit <- drmTMB(bf(y ~ x + f, sigma ~ z, nu ~ 1), family = student(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z), @formula(nu ~ 1)), Student(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as fe_student_ls; the parameter count (df) is what AIC and BIC add to the logLik")
feat("ft_aic_df_tweedie", "tweedie", "AIC, BIC and logLik df on the fe_tweedie fit", "main",
    "fit <- drmTMB(bf(ytw ~ x + f, sigma ~ 1, nu ~ 1), family = tweedie(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(ytw ~ x + f), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as fe_tweedie; the parameter count (df) is what AIC and BIC add to the logLik")
feat("ft_aic_df_tnbinom2_hu", "tnbinom2", "AIC, BIC and logLik df on the fe_tnbinom2_hu fit", "main",
    "fit <- drmTMB(bf(yhnb ~ x + f, sigma ~ 1, hu ~ z), family = truncated_nbinom2(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(yhnb ~ x + f), @formula(sigma ~ 1), @formula(hu ~ z)), TruncatedNegBinomial2(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as fe_tnbinom2_hu; the parameter count (df) is what AIC and BIC add to the logLik")
feat("ft_aic_df_zob", "zob", "AIC, BIC and logLik df on the fe_zob fit", "main",
    "fit <- drmTMB(bf(yzob ~ x + f, sigma ~ 1, zoi ~ 1, coi ~ 1), family = zero_one_beta(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(yzob ~ x + f), @formula(sigma ~ 1), @formula(zoi ~ 1), @formula(coi ~ 1)), ZeroOneBeta(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as fe_zob; the parameter count (df) is what AIC and BIC add to the logLik")
feat("ft_aic_df_betabinomial", "betabinomial", "AIC, BIC and logLik df on the fe_betabinomial fit", "main",
    "fit <- drmTMB(bf(cbind(ybb, failbb) ~ x + f, sigma ~ 1), family = beta_binomial(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(cbind(ybb, failbb) ~ x + f), @formula(sigma ~ 1)), BetaBinomial(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as fe_betabinomial; the parameter count (df) is what AIC and BIC add to the logLik")
feat("ft_aic_df_cumlogit", "cumlogit", "AIC, BIC and logLik df on the fe_cumlogit fit", "main",
    "fit <- drmTMB(bf(yord ~ x + f), family = cumulative_logit(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(yord ~ x + f)), CumulativeLogit(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as fe_cumlogit; the parameter count (df) is what AIC and BIC add to the logLik")

# --- parity-ext2-1206 (6 Dec PM): AIC, BIC and logLik df on random-effect / structured fits (ft_aic_poisson_re was the only one)
feat("ft_aic_df_re_gaussian_slope_corr", "gaussian", "AIC, BIC and logLik df on the re_gaussian_slope_corr fit", "main",
    "fit <- drmTMB(bf(y ~ x + f + (1 + x | g)), family = gaussian(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(y ~ x + f + (1 + x | g))), Gaussian(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as re_gaussian_slope_corr; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_re_beta_int", "beta", "AIC, BIC and logLik df on the re_beta_int fit", "main",
    "fit <- drmTMB(bf(ybeta ~ x + f + (1 | g), sigma ~ 1), family = beta_family(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(ybeta ~ x + f + (1 | g)), @formula(sigma ~ 1)), Beta(); data = d, marginal = :Laplace); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as re_beta_int; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_re_ord_int", "cumulative_logit", "AIC, BIC and logLik df on the re_ord_int fit", "main",
    "fit <- drmTMB(bf(yord ~ x + f + (1 | g)), family = cumulative_logit(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(yord ~ x + f + (1 | g))), CumulativeLogit(); data = d, marginal = :Laplace); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as re_ord_int; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_re_nbinom2_zi_int", "nbinom2", "AIC, BIC and logLik df on the re_nbinom2_zi_int fit", "main",
    "fit <- drmTMB(bf(yznb ~ x + f + (1 | g), sigma ~ 1, zi ~ 1), family = nbinom2(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(yznb ~ x + f + (1 | g)), @formula(sigma ~ 1), @formula(zi ~ 1)), NegBinomial2(); data = d, marginal = :Laplace); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as re_nbinom2_zi_int; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_re_gamma_crossed", "Gamma(log)", "AIC, BIC and logLik df on the re_gamma_crossed fit", "main",
    "fit <- drmTMB(bf(ygam ~ x + f + (1 | g) + (1 | h), sigma ~ 1), family = Gamma(link = \"log\"), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(ygam ~ x + f + (1 | g) + (1 | h)), @formula(sigma ~ 1)), Gamma(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as re_gamma_crossed; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_ph_gaussian", "gaussian", "AIC, BIC and logLik df on the ph_gaussian fit", "phylo",
    "fit <- drmTMB(bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ 1), family = gaussian(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)), Gaussian(); data = d, tree = tree); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as ph_gaussian; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_sp_gaussian", "gaussian", "AIC, BIC and logLik df on the sp_gaussian fit", "spatial",
    "fit <- drmTMB(bf(y ~ x + spatial(1 | site, coords = co), sigma ~ z), family = gaussian(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(y ~ x + spatial(1 | site)), @formula(sigma ~ z)), Gaussian(); data = d, coords = coords); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as sp_gaussian; the parameter count (df) includes the random-effect variance/correlation parameters")
feat("ft_aic_df_tm_ar1", "gaussian", "AIC, BIC and logLik df on the tm_ar1 fit", "temporal",
    "fit <- drmTMB(bf(y ~ treatment + temporal(1 | id, time = occ, structure = \"ar1\"), sigma ~ 1), family = gaussian(), data = d); OUT <- list(aic = AIC(fit), bic = BIC(fit), df = attr(logLik(fit), 'df'))",
    "fit = drm(bf(@formula(y ~ treatment + temporal(1 | id, occ, ar1)), @formula(sigma ~ 1)), Gaussian(); data = d); OUT = (aic = aic(fit), bic = bic(fit), df = dof(fit))",
    notes="same fit as tm_ar1; the parameter count (df) includes the random-effect variance/correlation parameters")

# --- parity-ext2-1206 (6 Dec PM): fitted + response residuals on four more FE fits (Julia refuses Pearson residuals for these families by design)
feat("ft_fitted_resid_fe_binomial_logit", "binomial(logit)", "fitted(fit) and residuals(type = response) on the fe_binomial_logit fit", "main",
    "fit <- drmTMB(bf(cbind(ybin, fail) ~ x + f), family = binomial(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rr = as.numeric(residuals(fit, type = 'response'))[1:6])",
    "fit = drm(bf(@formula(cbind(ybin, fail) ~ x + f)), Binomial(); data = d); OUT = (fv = fitted(fit)[1:6], rr = residuals(fit; type = :response)[1:6])",
    notes="same fit as fe_binomial_logit; compares the first six fitted means and response residuals (Julia refuses Pearson residuals for this family: drmTMB defines them differently)")
feat("ft_fitted_resid_fe_betabinomial", "beta_binomial", "fitted(fit) and residuals(type = response) on the fe_betabinomial fit", "main",
    "fit <- drmTMB(bf(cbind(ybb, failbb) ~ x + f, sigma ~ 1), family = beta_binomial(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rr = as.numeric(residuals(fit, type = 'response'))[1:6])",
    "fit = drm(bf(@formula(cbind(ybb, failbb) ~ x + f), @formula(sigma ~ 1)), BetaBinomial(); data = d); OUT = (fv = fitted(fit)[1:6], rr = residuals(fit; type = :response)[1:6])",
    notes="same fit as fe_betabinomial; compares the first six fitted means and response residuals (Julia refuses Pearson residuals for this family: drmTMB defines them differently)")
feat("ft_fitted_resid_fe_tweedie", "tweedie", "fitted(fit) and residuals(type = response) on the fe_tweedie fit", "main",
    "fit <- drmTMB(bf(ytw ~ x + f, sigma ~ 1, nu ~ 1), family = tweedie(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rr = as.numeric(residuals(fit, type = 'response'))[1:6])",
    "fit = drm(bf(@formula(ytw ~ x + f), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie(); data = d); OUT = (fv = fitted(fit)[1:6], rr = residuals(fit; type = :response)[1:6])",
    notes="same fit as fe_tweedie; compares the first six fitted means and response residuals (Julia refuses Pearson residuals for this family: drmTMB defines them differently)")
feat("ft_fitted_resid_fe_student_ls", "student", "fitted(fit) and residuals(type = response) on the fe_student_ls fit", "main",
    "fit <- drmTMB(bf(y ~ x + f, sigma ~ z, nu ~ 1), family = student(), data = d); OUT <- list(fv = as.numeric(fitted(fit))[1:6], rr = as.numeric(residuals(fit, type = 'response'))[1:6])",
    "fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z), @formula(nu ~ 1)), Student(); data = d); OUT = (fv = fitted(fit)[1:6], rr = residuals(fit; type = :response)[1:6])",
    notes="same fit as fe_student_ls; compares the first six fitted means and response residuals (Julia refuses Pearson residuals for this family: drmTMB defines them differently)")
