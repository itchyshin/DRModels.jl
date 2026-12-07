# ---------------- A. fixed-effect families ----------------
M = "main"
fit("fe_gaussian_const", "gaussian", "FE mean, constant sigma", M, "y ~ x + f", "gaussian")
fit("fe_gaussian_ls", "gaussian", "location-scale sigma ~ z", M, "y ~ x + f, sigma ~ z", "gaussian")
fit("fe_gaussian_sigma_multi", "gaussian", "sigma ~ x + f", M, "y ~ x + f, sigma ~ x + f", "gaussian")
fit("fe_gaussian_interaction", "gaussian", "x*f interaction", M, "y ~ x * f, sigma ~ z", "gaussian")
fit("fe_gaussian_weights", "gaussian", "prior weights", M, "y ~ x + f", "gaussian", rkw="weights = wts", jkw="weights = d.wts")
fit("fe_gaussian_reml", "gaussian", "REML", M, "y ~ x + f, sigma ~ z", "gaussian", rkw="REML = TRUE", jkw="method = :REML", rule="exact(REML)")
fit("fe_gaussian_poly", "gaussian", "poly(x,2) term", M, "y ~ poly(x, 2) + f, sigma ~ z", "gaussian")
fit("fe_student_ls", "student", "sigma + nu models", M, "y ~ x + f, sigma ~ z, nu ~ 1", "student", rcode=None, notes="nu compared on nu = 2 + exp(eta); both fits non-converged with nu running to infinity (flat likelihood, ridge: DRModels.jl#937/#969), so nu and its SE are not identifiable")
fit("fe_student_nu_x", "student", "nu ~ x", M, "y ~ x + f, sigma ~ 1, nu ~ z", "student")
fit("fe_skewnormal", "skew_normal", "sigma ~ z, nu ~ 1", M, "ysk ~ x + f, sigma ~ z, nu ~ 1", "skew")
fit("fe_lognormal", "lognormal", "FE + sigma ~ z", M, "yln ~ x + f, sigma ~ z", "lognormal")
fit("fe_gamma_const", "Gamma(log)", "FE constant sigma", M, "ygam ~ x + f", "gamma")
fit("fe_gamma_ls", "Gamma(log)", "sigma ~ z", M, "ygam ~ x + f, sigma ~ z", "gamma")
fit("fe_tweedie", "tweedie", "sigma ~ 1, nu ~ 1", M, "ytw ~ x + f, sigma ~ 1, nu ~ 1", "tweedie")
fit("fe_poisson", "poisson(log)", "FE", M, "ypo ~ x + f", "poisson")
fit("fe_poisson_zi_const", "poisson(log)", "zero-inflation zi ~ 1", M, "yzip ~ x + f, zi ~ 1", "poisson")
fit("fe_poisson_zi_z", "poisson(log)", "zero-inflation zi ~ z", M, "yzip ~ x + f, zi ~ z", "poisson")
fit("fe_poisson_weights", "poisson(log)", "prior weights", M, "ypo ~ x + f", "poisson", rkw="weights = wts", jkw="weights = d.wts")
fit("fe_nbinom2_const", "nbinom2", "FE constant sigma", M, "ynb ~ x + f", "nbinom2")
fit("fe_nbinom2_ls", "nbinom2", "sigma ~ z", M, "ynb ~ x + f, sigma ~ z", "nbinom2")
fit("fe_nbinom2_zi", "nbinom2", "zi ~ z (ZINB)", M, "yznb ~ x + f, sigma ~ 1, zi ~ z", "nbinom2")
fit("fe_nbinom2_hu", "nbinom2", "hu ~ 1 on nbinom2 (Julia accepts; R hurdle is truncated_nbinom2)", M, "yhnb ~ x + f, sigma ~ 1, hu ~ 1", "nbinom2")
fit("fe_tnbinom2", "truncated_nbinom2", "zero-truncated NB2", M, "ytnb ~ x + f, sigma ~ 1", "tnb")
fit("fe_tnbinom2_hu", "truncated_nbinom2", "hurdle NB2 hu ~ z", M, "yhnb ~ x + f, sigma ~ 1, hu ~ z", "tnb")
fit("fe_trunc_poisson", "truncated_poisson", "zero-truncated Poisson (Julia-only family)", M, "ytp ~ x + f", "tpois",
    rcode="stop('truncated_poisson is not an exported drmTMB family')")
fit("fe_poisson_hu", "poisson(log)", "hurdle Poisson hu ~ 1 (Julia-only per docs)", M, "yhnb ~ x + f, hu ~ 1", "poisson")
fit("fe_beta_const", "beta_family", "FE constant sigma", M, "ybeta ~ x + f, sigma ~ 1", "beta")
fit("fe_beta_ls", "beta_family", "sigma ~ z", M, "ybeta ~ x + f, sigma ~ z", "beta")
fit("fe_zob", "zero_one_beta", "zoi ~ 1, coi ~ 1", M, "yzob ~ x + f, sigma ~ 1, zoi ~ 1, coi ~ 1", "zob")
fit("fe_zob_zoi_z", "zero_one_beta", "zoi ~ z", M, "yzob ~ x + f, sigma ~ z, zoi ~ z, coi ~ 1", "zob")
fit("fe_binomial_logit", "binomial(logit)", "cbind(succ, fail)", M, "cbind(ybin, fail) ~ x + f", "binomial")
fit("fe_binomial_01", "binomial(logit)", "0/1 response", M, "ybin01 ~ x + f", "binomial")
fit("fe_binomial_probit", "binomial(probit)", "probit link", M, "cbind(ybin, fail) ~ x + f", "binomial", rfam='binomial(link = "probit")', jfam="Binomial(:probit)")
fit("fe_binomial_cloglog", "binomial(cloglog)", "cloglog link", M, "cbind(ybin, fail) ~ x + f", "binomial", rfam='binomial(link = "cloglog")', jfam="Binomial(:cloglog)")
fit("fe_betabinomial", "beta_binomial", "FE constant sigma", M, "cbind(ybb, failbb) ~ x + f, sigma ~ 1", "bb")
fit("fe_betabinomial_ls", "beta_binomial", "sigma ~ z", M, "cbind(ybb, failbb) ~ x + f, sigma ~ z", "bb")
fit("fe_cumlogit", "cumulative_logit", "ordinal 4 levels", M, "yord ~ x + f", "ord")
fit("fe_categorical", "categorical", "unordered categorical (R only)", M, "yord ~ x + f", "ord", rfam="categorical()", jfam="CategoricalLogit()")
# ---------------- B. bivariate ----------------
B = "biv"
def biv(rid, fam, feat_, rf, jf, famr="biv_gaussian()", famj="Gaussian()", data=B, extra_r="", extra_j="", rule="exact", notes=""):
    add(rid, fam, feat_, data, f"fit <- drmTMB(bf({rf}), family = {famr}, data = d{extra_r})",
        f"fit = drm(bf({jf}), {famj}; data = d{extra_j})", rule=rule, notes=notes)
biv("biv_gaussian_const", "biv_gaussian", "rho12 ~ 1", "mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1",
    "mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)")
biv("biv_gaussian_rho_x", "biv_gaussian", "rho12 ~ x", "mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ x",
    "mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ x)")
biv("biv_gaussian_sigma_z", "biv_gaussian", "sigma1 ~ z, rho12 ~ x", "mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ z, sigma2 = ~ 1, rho12 = ~ x",
    "mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ z), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ x)")
biv("biv_gaussian_reml", "biv_gaussian", "REML", "mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1",
    "mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)",
    extra_r=", REML = TRUE", extra_j=", method = :REML", rule="exact(REML)")
biv("biv_lognormal", "biv_lognormal", "rho12 ~ 1", "mu1 = l1 ~ x, mu2 = l2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1",
    "mu1 = @formula(l1 ~ x), mu2 = @formula(l2 ~ x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)",
    famr="biv_lognormal()", famj="LogNormal()", notes="intercept-only sigma1/sigma2/rho12 on both sides: drmTMB 0.7.0 allows only that form for biv_lognormal (rho12 ~ x is refused by drmTMB, not compared here)")
biv("biv_student", "biv_student", "rho12 ~ 1 (nu ~ 1)", "mu1 = t1 ~ x, mu2 = t2 ~ x, sigma1 = ~ 1, sigma2 = ~ 1, nu = ~ 1, rho12 = ~ 1",
    "mu1 = @formula(t1 ~ x), mu2 = @formula(t2 ~ x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1)",
    famr="biv_student()", famj="Student()", notes="nu not identified (3 Dec re-score): R non-converged, nu runs to the flat ridge (coef -705 on both sides, logLik agree 1e-9) so se:nu differs; same class as fe_student_ls, not labelled KNOWN_GAP (Shinichi decides). intercept-only sigma1/sigma2/nu/rho12 on both sides: drmTMB 0.7.0 allows only that form for biv_student (rho12 ~ x is refused by drmTMB, not compared here)")
# ---------------- C. ordinary random effects (Laplace vs :Laplace) ----------------
L = "Laplace"
fit("re_gaussian_int", "gaussian", "(1|g)", M, "y ~ x + f + (1 | g)", "gaussian", notes="Gaussian marginal is exact")
fit("re_gaussian_int_ls", "gaussian", "(1|g), sigma ~ z", M, "y ~ x + f + (1 | g), sigma ~ z", "gaussian")
fit("re_gaussian_slope_corr", "gaussian", "(1 + x | g) correlated", M, "y ~ x + f + (1 + x | g)", "gaussian")
fit("re_gaussian_slope_indep", "gaussian", "(1|g) + (0 + x|g)", M, "y ~ x + f + (1 | g) + (0 + x | g)", "gaussian")
fit("re_gaussian_crossed", "gaussian", "(1|g) + (1|h) crossed", M, "y ~ x + f + (1 | g) + (1 | h)", "gaussian")
fit("re_gaussian_reml", "gaussian", "(1|g) REML", M, "y ~ x + f + (1 | g)", "gaussian", rkw="REML = TRUE", jkw="method = :REML", rule="exact(REML)")
fit("re_gaussian_sigma_re", "gaussian", "sigma ~ 1 + (1|g) scale RE", M, "y ~ x + f, sigma ~ 1 + (1 | g)", "gaussian", rule=L, marginal=True)
fit("re_gaussian_mu_sigma_re", "gaussian", "(1|g) in mu and (1|h) in sigma", M, "y ~ x + f + (1 | g), sigma ~ 1 + (1 | h)", "gaussian", rule=L, marginal=True)
fit("re_gaussian_sd_z", "gaussian", "sd(g) ~ zg (LSS)", M, "y ~ x + f + (1 | g), sigma ~ z, sd(g) ~ zg", "gaussian", rule=L)
for key, resp, fm, nm in [("student","y","y ~ x + f + (1 | g), sigma ~ 1, nu ~ 1","student-t"),
        ("skew","ysk","ysk ~ x + f + (1 | g), sigma ~ 1, nu ~ 1","skew_normal"),
        ("lognormal","yln","yln ~ x + f + (1 | g), sigma ~ 1","lognormal"),
        ("gamma","ygam","ygam ~ x + f + (1 | g), sigma ~ 1","Gamma(log)"),
        ("tweedie","ytw","ytw ~ x + f + (1 | g), sigma ~ 1, nu ~ 1","tweedie"),
        ("poisson","ypo","ypo ~ x + f + (1 | g)","poisson"),
        ("nbinom2","ynb","ynb ~ x + f + (1 | g), sigma ~ 1","nbinom2"),
        ("beta","ybeta","ybeta ~ x + f + (1 | g), sigma ~ 1","beta"),
        ("zob","yzob","yzob ~ x + f + (1 | g), sigma ~ 1, zoi ~ 1, coi ~ 1","zero_one_beta"),
        ("binomial","ybin","cbind(ybin, fail) ~ x + f + (1 | g)","binomial(logit)"),
        ("bb","ybb","cbind(ybb, failbb) ~ x + f + (1 | g), sigma ~ 1","beta_binomial"),
        ("ord","yord","yord ~ x + f + (1 | g)","cumulative_logit"),
        ("tnb","ytnb","ytnb ~ x + f + (1 | g), sigma ~ 1","truncated_nbinom2")]:
    fit(f"re_{key}_int", nm, "(1|g)", M, fm, key, rule=L, marginal=True)
fit("re_poisson_zi_int", "poisson(log)", "(1|g) + zi ~ 1", M, "yzip ~ x + f + (1 | g), zi ~ 1", "poisson", rule=L, marginal=True)
fit("re_nbinom2_zi_int", "nbinom2", "(1|g) + zi ~ 1", M, "yznb ~ x + f + (1 | g), sigma ~ 1, zi ~ 1", "nbinom2", rule=L, marginal=True)
fit("re_tnb_hu_int", "truncated_nbinom2", "(1|g) + hu ~ 1", M, "yhnb ~ x + f + (1 | g), sigma ~ 1, hu ~ 1", "tnb", rule=L, marginal=True)
fit("re_poisson_slope_corr", "poisson(log)", "(1 + x | g) correlated", "slope", "ypo ~ x + f + (1 + x | g)", "poisson", rule=L, marginal=True)
fit("re_poisson_slope_indep", "poisson(log)", "(1|g) + (0 + x|g)", "slope", "ypo ~ x + f + (1 | g) + (0 + x | g)", "poisson", rule=L, marginal=True)
fit("re_poisson_crossed", "poisson(log)", "(1|g) + (1|h) crossed", M, "ypo ~ x + f + (1 | g) + (1 | h)", "poisson", rule=L, hint="la_laplace")
fit("re_nbinom2_crossed", "nbinom2", "(1|g) + (1|h) crossed", M, "ynb ~ x + f + (1 | g) + (1 | h), sigma ~ 1", "nbinom2", rule=L, hint="la_laplace")
fit("re_binomial_crossed", "binomial(logit)", "(1|g) + (1|h) crossed", M, "cbind(ybin, fail) ~ x + f + (1 | g) + (1 | h)", "binomial", rule=L, hint="la_laplace")
fit("re_binomial_slope_corr", "binomial(logit)", "(1 + x | g) correlated", M, "cbind(ybin, fail) ~ x + f + (1 + x | g)", "binomial", rule=L, marginal=True)
fit("re_binomial_probit_int", "binomial(probit)", "(1|g) probit", M, "cbind(ybin, fail) ~ x + f + (1 | g)", "binomial", rfam='binomial(link = "probit")', jfam="Binomial(:probit)", rule=L, marginal=True)
fit("re_gamma_crossed", "Gamma(log)", "(1|g) + (1|h) crossed", M, "ygam ~ x + f + (1 | g) + (1 | h), sigma ~ 1", "gamma", rule=L, hint="la_laplace")
fit("re_poisson_sd_z", "poisson(log)", "(1|g) + sd(g) ~ zg", M, "ypo ~ x + f + (1 | g), sd(g) ~ zg", "poisson", rule=L, marginal=True,
    notes="Julia called with marginal = :Laplace: drmTMB integrates the random intercept by Laplace, and the Julia default is 41-node adaptive quadrature (codex diagnosis 3 Dec: all checks pass once the integration rule matches)")
fit("re_lognormal_crossed", "lognormal", "(1|g) + (1|h)", M, "yln ~ x + f + (1 | g) + (1 | h), sigma ~ 1", "lognormal", rule="exact")
fit("re_student_crossed", "student", "(1|g) + (1|h)", M, "y ~ x + f + (1 | g) + (1 | h), sigma ~ 1, nu ~ 1", "student", rule=L, hint="la_laplace")
fit("re_beta_crossed", "beta_family", "(1|g) + (1|h)", M, "ybeta ~ x + f + (1 | g) + (1 | h), sigma ~ 1", "beta", rule=L, hint="la_laplace")
fit("re_bb_crossed", "beta_binomial", "(1|g) + (1|h)", M, "cbind(ybb, failbb) ~ x + f + (1 | g) + (1 | h), sigma ~ 1", "bb", rule=L, hint="la_laplace")
# ---------------- D. structured effects ----------------
P = "phylo"; LA = "la_laplace"
fit("ph_gaussian", "gaussian", "phylo(1|species) mean", P, "y ~ x + phylo(1 | species, tree = tree), sigma ~ 1", "gaussian", notes="exact Gaussian marginal")
fit("ph_gaussian_ls", "gaussian", "phylo mean + sigma ~ z", P, "y ~ x + phylo(1 | species, tree = tree), sigma ~ z", "gaussian")
fit("ph_gaussian_sd_z", "gaussian", "phylo + sd(species, phylogenetic) ~ x (LSS)", P, "y ~ x + phylo(1 | species, tree = tree), sigma ~ 1, sd(species, level = \"phylogenetic\") ~ spz", "gaussian",
    jcode='fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1), @formula(sd(species, phylogenetic) ~ spz)), Gaussian(); data = d, tree = tree)')
fit("ph_gaussian_reml", "gaussian", "phylo mean REML", P, "y ~ x + phylo(1 | species, tree = tree), sigma ~ 1", "gaussian", rkw="REML = TRUE", jkw="method = :REML", rule="exact(REML)", notes="coefficients and REML logLik agree to 1e-9; SEs differ by 0.4% under REML only (ML SEs agree in ph_gaussian): small SE-convention difference, not a harness artefact")
fit("ph_gaussian_plus_iid", "gaussian", "phylo(1|species) + (1|species)", P, "y ~ x + phylo(1 | species, tree = tree) + (1 | species), sigma ~ 1", "gaussian")
for key, resp, extra, nm in [("poisson","ypo","","poisson(log)"),("nbinom2","ynb",", sigma ~ 1","nbinom2"),("gamma","ygam",", sigma ~ 1","Gamma(log)"),
        ("beta","ybeta",", sigma ~ 1","beta_family"),("lognormal","yln",", sigma ~ 1","lognormal")]:
    fit(f"ph_{key}", nm, "phylo(1|species) mean", P, f"{resp} ~ x + phylo(1 | species, tree = tree){extra}", key, rule="Laplace" if key != "lognormal" else "exact", hint=LA, notes="SD scale: the non-Gaussian phylo route reports the raw branch-length SD (fit.phylo_scale === :covariance); drmTMB reports the tip-correlation SD = raw x sqrt(tree height 3.55) = 1.885 (re_sd scale = :drmtmb, #732). run_row.jl emits the factor and compare.py applies it, so the SD is compared on drmTMB's scale" if key != "lognormal" else "")
fit("ph_binomial", "binomial(logit)", "phylo(1|species) mean", P, "cbind(ybin, fail) ~ x + phylo(1 | species, tree = tree)", "binomial", rule="Laplace", hint=LA, notes="SD scale: raw Julia SD x sqrt(tree height) = drmTMB SD, applied in compare.py (see ph_poisson)")
fit("ph_bb", "beta_binomial", "phylo(1|species) (drmTMB refuses structured on bb)", P, "cbind(ybin, fail) ~ x + phylo(1 | species, tree = tree), sigma ~ 1", "bb", rule="Laplace", hint=LA)
fit("ph_poisson_sd_z", "poisson(log)", "phylo + sd(species,phylogenetic) ~ fb", P, "ypo ~ x + phylo(1 | species, tree = tree), sd(species, level = \"phylogenetic\") ~ spz", "poisson", rule="Laplace", hint=LA,
    jcode='fit = drm(bf(@formula(ypo ~ x + phylo(1 | species)), @formula(sd(species, phylogenetic) ~ spz)), Poisson(); data = d, tree = tree)', notes="log-SD intercept compared after the additive log(sqrt(tree height)) shift (SD scale convention, see ph_poisson; compare.py); slope on spz matches; logLik agree to 1e-10. Remaining miss: only se:mu:(Intercept), 1.07e-4 relative, just over the 1e-4 Laplace rule (3 Dec re-score)")
fit("ph_poisson_slope", "poisson(log)", "phylo(1 + x | species)", P, "ypo ~ x + phylo(1 + x | species, tree = tree)", "poisson", rule="Laplace", hint=LA, notes="SD names matched by block (sdtarget_<hex> decoded), not by position; slope SD sits on the zero boundary (R 8.9e-6, Julia 7e-7), both non-converged")
R_ = "relmat"
fit("rm_gaussian", "gaussian", "relmat(1|id, K)", R_, "y ~ x + relmat(1 | id, K = Kmat), sigma ~ z", "gaussian")
fit("rm_poisson", "poisson(log)", "relmat(1|id, K)", R_, "ypo ~ x + relmat(1 | id, K = Kmat)", "poisson", rule="Laplace", hint=LA)
fit("rm_nbinom2", "nbinom2", "relmat(1|id, K)", R_, "ynb ~ x + relmat(1 | id, K = Kmat), sigma ~ 1", "nbinom2", rule="Laplace", hint=LA)
fit("rm_gamma", "Gamma(log)", "relmat(1|id, K)", R_, "ygam ~ x + relmat(1 | id, K = Kmat), sigma ~ 1", "gamma", rule="Laplace", hint=LA)
fit("rm_gaussian_reml", "gaussian", "relmat REML", R_, "y ~ x + relmat(1 | id, K = Kmat), sigma ~ 1", "gaussian", rkw="REML = TRUE", jkw="method = :REML", rule="exact(REML)")
fit("an_gaussian", "gaussian", "animal(1|id, A)", R_, "y ~ x + animal(1 | id, A = A), sigma ~ z", "gaussian")
fit("an_poisson", "poisson(log)", "animal(1|id, A)", R_, "ypo ~ x + animal(1 | id, A = A)", "poisson", rule="Laplace", hint=LA)
S = "spatial"
fit("sp_gaussian", "gaussian", "spatial(1|site, coords)", S, "y ~ x + spatial(1 | site, coords = co), sigma ~ z", "gaussian")
fit("sp_poisson", "poisson(log)", "spatial(1|site, coords)", S, "ypo ~ x + spatial(1 | site, coords = co)", "poisson", rule="Laplace", hint=LA)
fit("sp_nbinom2", "nbinom2", "spatial(1|site, coords)", S, "ynb ~ x + spatial(1 | site, coords = co), sigma ~ 1", "nbinom2", rule="Laplace", hint=LA,
    notes="zero-SD boundary fixture (codex 3 Dec, verdict b): the fitted spatial SD sits at the floor (R 1e-5, Julia 1.5e-4), both fits non-converged and the Julia Hessian is singular, so SD and its SE are not identified; logLik agree to 1e-6 and to 1e-12 at a common SD. FAIL kept as observed, not a KNOWN_GAP (DRModels.jl#959). Interior-SD fixture in draft DRModels.jl#1715 (5 Dec; 24 sites x 12, fitted SD about 0.93): PASS under the same tolerances, worst coef:sd:site 5.05e-7, both converged; whether it covers this row is open (card Q-D7 note)")
fit("sp_gamma", "Gamma(log)", "spatial(1|site, coords)", S, "ygam ~ x + spatial(1 | site, coords = co), sigma ~ 1", "gamma", rule="Laplace", hint=LA)
fit("sp_binomial", "binomial(logit)", "spatial(1|site, coords)", S, "cbind(ybin, fail) ~ x + spatial(1 | site, coords = co)", "binomial", rule="Laplace", hint=LA)
fit("sp_gaussian_reml", "gaussian", "spatial REML", S, "y ~ x + spatial(1 | site, coords = co), sigma ~ 1", "gaussian", rkw="REML = TRUE", jkw="method = :REML", rule="exact(REML)")
T = "temporal"
for st in ["ar1", "ou", "homtoep"]:
    tm = "occ" if st != "ou" else "elapsed"
    add(f"tm_{st}", "gaussian", f"temporal(1|id, {st})", T, f'fit <- drmTMB(bf(y ~ treatment + temporal(1 | id, time = {tm}, structure = "{st}"), sigma ~ 1), family = gaussian(), data = d)',
        f"fit = drm(bf(@formula(y ~ treatment + temporal(1 | id, {tm}, {st})), @formula(sigma ~ 1)), Gaussian(); data = d)", notes=("homtoep: Julia temporal_pac stores kappa; harness maps pac = tanh(kappa) (as for AR1 temporal_phi), then all 5 lags agree; R SEs are NA for temporal fits" if st == "homtoep" else "R SEs are NA for temporal fits; only estimates compared"))
M_ = "meta"
fit("meta_gaussian", "gaussian", "meta_V(V=vi) known sampling variance", M_, "yi ~ mod + meta_V(V = vi), sigma ~ 1", "gaussian")
fit("meta_gaussian_sigma_mod", "gaussian", "meta_V + sigma ~ mod (heterogeneity model)", M_, "yi ~ mod + meta_V(V = vi), sigma ~ mod", "gaussian")
fit("meta_gaussian_re", "gaussian", "meta_V + (1|grp)", M_, "yi ~ mod + (1 | grp) + meta_V(V = vi), sigma ~ 1", "gaussian")
fit("meta_gaussian_reml", "gaussian", "meta_V REML", M_, "yi ~ mod + meta_V(V = vi), sigma ~ 1", "gaussian", rkw="REML = TRUE", jkw="method = :REML", rule="exact(REML)")
# ---------------- E. misc model options ----------------
fit("opt_priors_normal_fe", "gaussian", "drm_priors(drm_prior_normal) on fixed effects", M, "y ~ x + f, sigma ~ z", "gaussian",
    rkw='priors = drm_priors(drm_prior_normal(dpar = "mu", coef = "x", mean = 0, sd = 2))', jkw='priors = drm_priors(drm_prior_normal(dpar = "mu", coef = "x", mean = 0, sd = 2))', rule="exact(penalised)")
fit("opt_priors_ridge", "gaussian", "drm_prior_ridge on mu", M, "y ~ x + f, sigma ~ z", "gaussian",
    rkw='priors = drm_priors(drm_prior_ridge(dpar = "mu", coef = "all", intercept = "exclude", lambda = 0.25))', jkw='priors = drm_priors(drm_prior_ridge(dpar = "mu", coef = "all", intercept = "exclude", lambda = 0.25))', rule="exact(penalised)")
fit("opt_priors_sd_gamma", "gaussian", "drm_prior_sd_gamma on RE sd", M, "y ~ x + f + (1 | g)", "gaussian",
    rkw='priors = drm_priors(drm_prior_sd_gamma(dpar = "mu", group = "g", shape = 2, rate = 3))', jkw='priors = drm_priors(drm_prior_sd_gamma(dpar = "mu", group = "g", shape = 2, rate = 3))', rule="exact(penalised)")
fit("opt_missing_response_include", "gaussian", "miss_control(response='include') with NA y", "missresp", "y ~ x + f, sigma ~ 1", "gaussian",
    rkw='missing = miss_control(response = "include")', jkw="", notes="Julia has no missing= control on this route; NaN responses are handled by default (drop)")
fit("opt_missing_response_drop", "gaussian", "NA response dropped (default)", "missresp", "y ~ x + f, sigma ~ 1", "gaussian")
feat("opt_mi_gaussian", "gaussian", "mi(x) Gaussian missing predictor + impute (matched by name)", "miss",
    "fit <- drmTMB(bf(y ~ mi(x) + z, sigma ~ 1), family = gaussian(), data = d, impute = list(x = x ~ z), missing = miss_control(predictor = \"model\")); cf <- summary(fit)$coefficients; g <- function(n) cf[n, 1]; OUT <- list(mu_int = g('mu:(Intercept)'), mu_mix = g('mu:mi(x)'), mu_z = g('mu:z'), sigma_int = g('sigma:(Intercept)'), mi_int = g('mi_x:(Intercept)'), mi_z = g('mi_x:z'), mi_sd = g('sigma_mi_x:x'), ll = as.numeric(logLik(fit)))",
    "fit = drm(bf(@formula(y ~ mi(x) + z), @formula(sigma ~ 1)), Gaussian(); data = d, impute = (x = @formula(x ~ z),), missing = miss_control(predictor = \"model\")); cj = coef(fit); OUT = (mu_int = cj[1], mu_z = cj[2], mu_mix = cj[3], sigma_int = cj[4], mi_int = cj[5], mi_z = cj[6], mi_sd = exp(cj[7]), ll = loglik(fit))",
    notes="Julia JointDrmFit has no coefnames: coefficients mapped by position (checked against the R names)")
fit("opt_control_start", "gaussian", "drm_control(maxit=)", M, "y ~ x + f, sigma ~ z", "gaussian", rkw="control = drm_control(optimizer = list(iter.max = 500))", jkw="control = DRMControl(maxit = 500)")
fit("opt_penalty_phylo", "gaussian", "drm_phylo_penalty", P, "y ~ x + phylo(1 | species, tree = tree), sigma ~ 1", "gaussian",
    rkw="penalty = drm_phylo_penalty()", jkw="penalty = drm_phylo_penalty()", rule="exact(penalised)")
exec(open(os.path.join(HERE, "rows_feat.py")).read())

exec(open(os.path.join(HERE, "rows_gap.py")).read())

exec(open(os.path.join(HERE, "rows_fix2.py")).read())
