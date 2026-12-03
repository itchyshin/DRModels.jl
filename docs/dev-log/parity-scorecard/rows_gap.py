# ---------------- G. gap rows: bivariate with RE / non-Gaussian bivariate, coevolution, cross-family, bridge ----------------
BI = "biv"
def bivre(rid, fam, feat_, rf, jf, famr="biv_gaussian()", famj="Gaussian()", data=BI, rule="Laplace", notes="", hint="la_laplace"):
    add(rid, fam, feat_, data, f"fit <- drmTMB(bf({rf}), family = {famr}, data = d)", f"fit = drm(bf({jf}), {famj}; data = d)", rule=rule, hint=hint, notes=notes)
S1 = "sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1"; J1 = "sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)"
bivre("bx_biv_gaussian_re_corr", "biv_gaussian", "labelled (1|p|grp) in mu1 and mu2", f"mu1 = y1 ~ x + (1 | p | grp), mu2 = y2 ~ x + (1 | p | grp), {S1}",
      f"mu1 = @formula(y1 ~ x + (1 | p | grp)), mu2 = @formula(y2 ~ x + (1 | p | grp)), {J1}")
bivre("bx_biv_gaussian_re_indep", "biv_gaussian", "independent (1|grp) in mu1 and mu2", f"mu1 = y1 ~ x + (1 | grp), mu2 = y2 ~ x + (1 | grp), {S1}",
      f"mu1 = @formula(y1 ~ x + (1 | grp)), mu2 = @formula(y2 ~ x + (1 | grp)), {J1}")
bivre("bx_biv_lognormal_re", "biv_lognormal", "(1|p|grp) bivariate lognormal", f"mu1 = l1 ~ x + (1 | p | grp), mu2 = l2 ~ x + (1 | p | grp), {S1}",
      f"mu1 = @formula(l1 ~ x + (1 | p | grp)), mu2 = @formula(l2 ~ x + (1 | p | grp)), {J1}", "biv_lognormal()", "LogNormal()", notes="drmTMB documents fixed-effect mu only for biv_lognormal")
bivre("bx_biv_student_re", "biv_student", "(1|p|grp) bivariate Student", f"mu1 = t1 ~ x + (1 | p | grp), mu2 = t2 ~ x + (1 | p | grp), sigma1 = ~ 1, sigma2 = ~ 1, nu = ~ 1, rho12 = ~ 1",
      "mu1 = @formula(t1 ~ x + (1 | p | grp)), mu2 = @formula(t2 ~ x + (1 | p | grp)), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1)",
      "biv_student()", "Student()", notes="drmTMB documents fixed-effect mu only for biv_student")
add("bx_biv_phylo_q2", "biv_gaussian", "phylo(1|p|species) on mu1, mu2 (q=2 coevolution)", "phylo",
    f"fit <- drmTMB(bf(mu1 = y ~ x + phylo(1 | p | species, tree = tree), mu2 = y2 ~ x + phylo(1 | p | species, tree = tree), {S1}), family = biv_gaussian(), data = d)",
    f"fit = drm(bf(mu1 = @formula(y ~ x + phylo(1 | p | species)), mu2 = @formula(y2 ~ x + phylo(1 | p | species)), {J1}), Gaussian(); data = d, tree = tree)", rule="exact", notes="SD scale: R Sigma_a SDs = Julia x sqrt(tree height 3.55)=1.88 (cf. ph_poisson); fixed effects, SEs and logLik agree; R reports non-convergence (boundary correlation 0.99999)")
Q4R = "bf(mu1 = c1 ~ x + phylo(1 | p | species, tree = tree), mu2 = c2 ~ x + phylo(1 | p | species, tree = tree), sigma1 = ~ 1 + phylo(1 | p | species, tree = tree), sigma2 = ~ 1 + phylo(1 | p | species, tree = tree), rho12 = ~ 1)"
Q4J = "bf(mu1 = @formula(c1 ~ x + phylo(1 | p | species)), mu2 = @formula(c2 ~ x + phylo(1 | p | species)), sigma1 = @formula(sigma1 ~ 1 + phylo(1 | p | species)), sigma2 = @formula(sigma2 ~ 1 + phylo(1 | p | species)), rho12 = @formula(rho12 ~ 1))"
add("bx_biv_phylo_q4", "biv_gaussian", "q4 phylo location-scale (mu1,mu2,sigma1,sigma2) ML", "phylo",
    f"fit <- drmTMB({Q4R}, family = biv_gaussian(), data = d, control = drm_control(se = FALSE))",
    f"fit = drm({Q4J}, Gaussian(); data = d, tree = tree, q4_vcov = false, q4_iterations = 2000, q4_g_tol = 1e-6, q4_f_reltol = 1e-12)", rule="exact", notes="SEs not computed on either side (se = FALSE / q4_vcov = false); estimates and logLik only. Julia run with tight q4 controls (q4_iterations 2000, q4_g_tol 1e-6): logLik -233.0709 vs R -233.0722 (R stops at false convergence), so Julia is at least as good, but the 120-obs q4 likelihood is flat and the parameters differ by up to 0.09 in a correlation; data design, not a Julia defect. Default Julia q4 controls stop 0.14 short (DECISIONS)")
feat("bx_coevolution_cor", "biv_gaussian", "coevolution_cor(q4 fit)", "phylo",
    f"fit <- drmTMB({Q4R}, family = biv_gaussian(), data = d, control = drm_control(se = FALSE)); cc <- coevolution_cor(fit)$cor; OUT <- list(c12 = cc['mu1', 'mu2'], c13 = cc['mu1', 'sigma1'], c24 = cc['mu2', 'sigma2'])",
    f"fit = drm({Q4J}, Gaussian(); data = d, tree = tree, q4_vcov = false, q4_iterations = 2000, q4_g_tol = 1e-6, q4_f_reltol = 1e-12); cj = coevolution_cor(fit); ix(a) = findfirst(==(a), cj.axes); OUT = (c12 = cj.cor[ix(:mu1), ix(:mu2)], c13 = cj.cor[ix(:mu1), ix(:sigma1)], c24 = cj.cor[ix(:mu2), ix(:sigma2)])", tol="rel:0.01", notes="Julia axes looked up by name; both sides report non-convergence on this small q4 data set; flat likelihood (logLik within 1.2e-3, Julia >= R), so parameters differ by up to 0.09: optimiser path, not a Julia defect")
feat("bx_coevolution_vc", "biv_gaussian", "coevolution_vc(q4 fit) SDs", "phylo",
    f"fit <- drmTMB({Q4R}, family = biv_gaussian(), data = d, control = drm_control(se = FALSE)); s_ <- coevolution_vc(fit)$sd; OUT <- setNames(as.list(as.numeric(s_)), paste0('sd.', names(s_)))",
    f"fit = drm({Q4J}, Gaussian(); data = d, tree = tree, q4_vcov = false, q4_iterations = 2000, q4_g_tol = 1e-6, q4_f_reltol = 1e-12); vc_ = coevolution_vc(fit); OUT = (sd = Dict(k => v * sqrt(phylo_tree_height(augmented_phy(tree))) for (k, v) in vc_.sd),)", tol="rel:0.01", notes="Julia SDs are raw branch-length scale; multiplied by sqrt(tree height) onto drmTMB's tip-correlation scale (re_sd scale = :drmtmb, #732)")
feat("bx_coevolution_summary", "biv_gaussian", "coevolution_summary(q4 fit)", "phylo",
    f"fit <- drmTMB({Q4R}, family = biv_gaussian(), data = d, control = drm_control(se = FALSE)); s <- coevolution_summary(fit); OUT <- list(ok = 1)",
    f"fit = drm({Q4J}, Gaussian(); data = d, tree = tree, q4_vcov = false, q4_iterations = 2000, q4_g_tol = 1e-6, q4_f_reltol = 1e-12); s = coevolution_summary(fit); OUT = (ok = 1.0,)", tol="exist")
add("bx_xfam_gaussian_poisson", "gaussian x poisson", "cross-family shared latent drm(bf(mu1,mu2), (Gaussian(), Poisson()))", "main", "",
    "fit = drm(bf(mu1 = @formula(y ~ x + f), mu2 = @formula(ypo ~ x + f)), (Gaussian(), Poisson()); data = d)", rule="exact(GH K=32)",
    notes="no native drmTMB comparator for the shared-latent cross-family model (drmTMB's own xfam route is the R-to-Julia bridge); Julia fit exercised only")
add("bx_xfam_gaussian_nbinom2", "gaussian x nbinom2", "cross-family shared latent (Gaussian, NB2)", "main", "",
    "fit = drm(bf(mu1 = @formula(y ~ x + f), mu2 = @formula(ynb ~ x + f)), (Gaussian(), NegBinomial2()); data = d)", rule="exact(GH K=32)", notes="no native drmTMB comparator; Julia fit exercised only")
for rid, fam, ft, why in [
    ("bx_bridge_engine_julia_gaussian", "gaussian", "drmTMB(..., engine = 'julia') bridge vs native", "NOT_RUN: the R-to-Julia bridge needs JuliaCall + a bridge Julia session; not configured on Totoro for this job (bridge is Experimental, DRModels.jl docs: every route experimental)"),
    ("bx_bridge_engine_julia_xfam", "gaussian x poisson", "drmTMB xfam latent route via engine = 'julia'", "NOT_RUN: needs the JuliaCall bridge (see bx_bridge_engine_julia_gaussian)"),
    ("bx_prepared_joint_numeric", "gaussian", "prepared joint missing-predictor API numerics", "NOT_RUN: Experimental explicit-design API with no R counterpart outside the bridge; opt_mi_gaussian covers the formula-level mi() route")]:
    add(rid, fam, ft, "none", "", "", notes=why)
