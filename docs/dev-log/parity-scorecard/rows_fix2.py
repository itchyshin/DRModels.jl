# ---------------- G. second fixtures for single-dataset PASS rows (lane night-drm-1206n, 7 Dec 2026) ----------------
# Same call shapes as rows A/C, on a second fixture: (1) offset(off) on `main` (the column existed, no row used it);
# (2) prior weights on more families; (3) `main2`, a second dataset with its own seed and unbalanced groups (gen_data.R, last block).
for rid, fam, feat_, fm, key in [
        ("fe_gaussian_offset", "gaussian", "offset(off), sigma ~ z", "y ~ x + f + offset(off), sigma ~ z", "gaussian"),
        ("fe_poisson_offset", "poisson(log)", "offset(off)", "ypo ~ x + f + offset(off)", "poisson"),
        ("fe_nbinom2_offset", "nbinom2", "offset(off), sigma ~ z", "ynb ~ x + f + offset(off), sigma ~ z", "nbinom2"),
        ("fe_gamma_offset", "Gamma(log)", "offset(off)", "ygam ~ x + f + offset(off)", "gamma"),
        ("fe_binomial_offset", "binomial(logit)", "offset(off) on the logit scale", "cbind(ybin, fail) ~ x + f + offset(off)", "binomial"),
        ("fe_beta_offset", "beta_family", "offset(off) on the logit scale", "ybeta ~ x + f + offset(off), sigma ~ 1", "beta"),
        ("fe_lognormal_offset", "lognormal", "offset(off), sigma ~ z", "yln ~ x + f + offset(off), sigma ~ z", "lognormal")]:
    fit(rid, fam, feat_, M, fm, key, notes="second fixture: offset column off (coefficient fixed at 1) on the main data")
fit("re_poisson_int_offset", "poisson(log)", "(1|g) + offset(off)", M, "ypo ~ x + f + offset(off) + (1 | g)", "poisson", rule="Laplace", marginal=True,
    notes="second fixture of re_poisson_int: offset column off")
fit("fe_nbinom2_weights", "nbinom2", "prior weights", M, "ynb ~ x + f, sigma ~ z", "nbinom2", rkw="weights = wts", jkw="weights = d.wts", notes="second fixture of the prior-weight rows")
fit("fe_gamma_weights", "Gamma(log)", "prior weights", M, "ygam ~ x + f, sigma ~ z", "gamma", rkw="weights = wts", jkw="weights = d.wts", notes="second fixture of the prior-weight rows")
fit("re_gaussian_int_weights", "gaussian", "(1|g) with prior weights", M, "y ~ x + f + (1 | g)", "gaussian", rkw="weights = wts", jkw="weights = d.wts", notes="second fixture of the prior-weight rows, with a random intercept")
M2 = "main2"
N2 = "second dataset main2 (seed 20261207, n = 240, 12 unbalanced groups of 2 to 43 rows) for the row of the same name without _s2"
for rid, fam, feat_, fm, key in [
        ("fe_gaussian_ls_s2", "gaussian", "location-scale sigma ~ z", "y ~ x + f, sigma ~ z", "gaussian"),
        ("fe_lognormal_s2", "lognormal", "FE + sigma ~ z", "yln ~ x + f, sigma ~ z", "lognormal"),
        ("fe_gamma_ls_s2", "Gamma(log)", "sigma ~ z", "ygam ~ x + f, sigma ~ z", "gamma"),
        ("fe_poisson_s2", "poisson(log)", "FE", "ypo ~ x + f", "poisson"),
        ("fe_nbinom2_ls_s2", "nbinom2", "sigma ~ z", "ynb ~ x + f, sigma ~ z", "nbinom2"),
        ("fe_binomial_logit_s2", "binomial(logit)", "cbind(succ, fail)", "cbind(ybin, fail) ~ x + f", "binomial"),
        ("fe_beta_ls_s2", "beta_family", "sigma ~ z", "ybeta ~ x + f, sigma ~ z", "beta"),
        ("fe_cumlogit_s2", "cumulative_logit", "ordinal 4 levels", "yord ~ x + f", "ord"),
        ("re_gaussian_int_s2", "gaussian", "(1|g)", "y ~ x + f + (1 | g)", "gaussian"),
        ("re_gaussian_int_ls_s2", "gaussian", "(1|g), sigma ~ z", "y ~ x + f + (1 | g), sigma ~ z", "gaussian"),
        ("re_gaussian_slope_corr_s2", "gaussian", "(1 + x | g) correlated", "y ~ x + f + (1 + x | g)", "gaussian")]:
    fit(rid, fam, feat_, M2, fm, key, notes=N2)
for rid, fam, fm, key in [
        ("re_poisson_int_s2", "poisson", "ypo ~ x + f + (1 | g)", "poisson"),
        ("re_nbinom2_int_s2", "nbinom2", "ynb ~ x + f + (1 | g), sigma ~ 1", "nbinom2"),
        ("re_binomial_int_s2", "binomial(logit)", "cbind(ybin, fail) ~ x + f + (1 | g)", "binomial"),
        ("re_gamma_int_s2", "Gamma(log)", "ygam ~ x + f + (1 | g), sigma ~ 1", "gamma"),
        ("re_ord_int_s2", "cumulative_logit", "yord ~ x + f + (1 | g)", "ord")]:
    fit(rid, fam, "(1|g)", M2, fm, key, rule="Laplace", marginal=True, notes=N2)

# Post-fit feature rows repeated on main2: the same R and Julia calls as the named row, on the second dataset.
_byid = {r["row_id"]: r for r in ROWS}
for _rid in ["ft_deviance", "ft_vcov", "ft_confint_wald", "ft_predict_response", "ft_predict_sigma", "ft_residuals_pearson",
             "ft_residuals_quantile", "ft_fitted_re", "ft_ranef", "ft_re_sd", "ft_predict_poisson_re", "ft_fitted_poisson_re",
             "ft_predict_nbinom2_mean", "ft_confint_profile_nbinom2"]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=M2, notes=N2 + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)

# Batch 2 (7 Dec): families and crossed terms on main2's extra columns.
for rid, fam, feat_, fm, key in [
        ("fe_tweedie_s2", "tweedie", "sigma ~ 1, nu ~ 1", "ytw ~ x + f, sigma ~ 1, nu ~ 1", "tweedie"),
        ("fe_zob_s2", "zero_one_beta", "zoi ~ 1, coi ~ 1", "yzob ~ x + f, sigma ~ 1, zoi ~ 1, coi ~ 1", "zob"),
        ("fe_betabinomial_ls_s2", "beta_binomial", "sigma ~ z", "cbind(ybb, failbb) ~ x + f, sigma ~ z", "bb"),
        ("re_gaussian_crossed_s2", "gaussian", "(1|g) + (1|h) crossed", "yc ~ x + f + (1 | g) + (1 | h)", "gaussian"),
        ("re_lognormal_crossed_s2", "lognormal", "(1|g) + (1|h)", "yln ~ x + f + (1 | g) + (1 | h), sigma ~ 1", "lognormal")]:
    fit(rid, fam, feat_, M2, fm, key, notes=N2)
for rid, fam, fm, key in [
        ("re_beta_int_s2", "beta", "ybeta ~ x + f + (1 | g), sigma ~ 1", "beta"),
        ("re_lognormal_int_s2", "lognormal", "yln ~ x + f + (1 | g), sigma ~ 1", "lognormal"),
        ("re_tweedie_int_s2", "tweedie", "ytw ~ x + f + (1 | g), sigma ~ 1, nu ~ 1", "tweedie"),
        ("re_zob_int_s2", "zero_one_beta", "yzob ~ x + f + (1 | g), sigma ~ 1, zoi ~ 1, coi ~ 1", "zob")]:
    fit(rid, fam, "(1|g)", M2, fm, key, rule="Laplace", marginal=True, notes=N2)
fit("re_poisson_crossed_s2", "poisson(log)", "(1|g) + (1|h) crossed", M2, "ypoc ~ x + f + (1 | g) + (1 | h)", "poisson", rule="Laplace", hint="la_laplace", notes=N2)
fit("re_binomial_crossed_s2", "binomial(logit)", "(1|g) + (1|h) crossed", M2, "cbind(ybinc, failc) ~ x + f + (1 | g) + (1 | h)", "binomial", rule="Laplace", hint="la_laplace", notes=N2 + "; response ybinc carries both the g and the h effect")
fit("re_poisson_sd_z_s2", "poisson(log)", "(1|g) + sd(g) ~ zg", M2, "ypo ~ x + f + (1 | g), sd(g) ~ zg", "poisson", rule="Laplace", marginal=True, notes=N2 + "; zg = group mean of z")

# Batch 3 (7 Dec): the same calls on biv2 (new seed, n = 220).
NB2_ = "second dataset biv2 (seed 20261208, n = 220, rho12 falling in x) for the row of the same name without _s2"
_byid = {r["row_id"]: r for r in ROWS}
for _rid, _d, _n in [(k, "biv2", NB2_) for k in ["biv_gaussian_const", "biv_gaussian_rho_x", "biv_gaussian_sigma_z", "biv_gaussian_reml", "biv_lognormal", "ft_rho12", "ft_sigma_biv", "ft_predict_biv"]]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=_d, notes=_n + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)

# Batch 4 (7 Dec): the same calls on second structured fixtures, each with its own tree / K / coords
# (gen_data.R last block, seed 20261209; run_row.R/.jl load <data>.nwk, <data>.K.csv, <data>.coords.csv for rows on that dataset).
_byid = {r["row_id"]: r for r in ROWS}
_S4 = {"phylo_t2": "second dataset phylo_t2 (seed 20261209): its own 60-tip coalescent tree phylo_t2.nwk, 4 rows per species, phylo SD 0.8",
       "relmat_k2": "second dataset relmat_k2 (seed 20261209): its own 40 x 40 relatedness matrix relmat_k2.K.csv, 5 rows per id, SD 0.8",
       "spatial_c2": "second dataset spatial_c2 (seed 20261209): its own 50 sites on a 20 x 15 square (spatial_c2.coords.csv), 4 rows per site, SD 0.8"}
for _d, _ids in [("phylo_t2", ["ph_gaussian", "ph_gaussian_ls", "ph_gaussian_sd_z", "ph_gaussian_plus_iid", "ph_poisson", "ph_nbinom2", "ph_gamma", "ph_beta", "ph_binomial", "ft_aic_df_ph_gaussian"]),
                 ("relmat_k2", ["rm_gaussian", "rm_poisson", "rm_nbinom2", "rm_gamma", "an_gaussian", "an_poisson", "ft_heritability"]),
                 ("spatial_c2", ["sp_gaussian", "sp_poisson", "sp_gamma", "sp_binomial", "ft_aic_df_sp_gaussian"])]:
    for _rid in _ids:
        _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=_d, notes=_S4[_d] + "; same R and Julia calls as " + _rid)
        ROWS.append(_r)

# Batch 5 (7 Dec): option and inference rows repeated on main2 (same R and Julia calls).
_byid = {r["row_id"]: r for r in ROWS}
for _rid in ["opt_priors_normal_fe", "opt_priors_ridge", "opt_priors_sd_gamma", "opt_control_start", "ft_confint_profile", "ft_lrt_anova", "ft_lrt_boundary"]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=M2, notes=N2 + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)

# Batch 6 (7 Dec): second slope, temporal, meta-analysis and missing-data fixtures (gen_data.R last block, seed 20261210).
_S6 = {"slope_s2": "second dataset slope_s2 (seed 20261210): 30 groups, 360 rows, true slope SD 0.35, intercept-slope correlation -0.3",
       "temporal_t2": "second dataset temporal_t2 (seed 20261210): 36 ids x 7 occasions, AR(1) 0.4, elapsed = 1.5 x occ, unbalanced treatment",
       "meta_m2": "second dataset meta_m2 (seed 20261210): k = 80, vi in 0.01 to 0.3, 15 groups with a true group effect",
       "miss_m2": "second dataset miss_m2 (seed 20261210): n = 200, x correlated with z, 50 x missing",
       "missresp_m2": "second dataset missresp_m2 (seed 20261210): main2's y, x, z, f with 35 responses missing"}
for _d, _ids in [("slope_s2", ["re_poisson_slope_corr", "re_poisson_slope_indep"]),
                 ("temporal_t2", ["tm_ar1", "tm_ou", "tm_homtoep", "ft_aic_df_tm_ar1", "jo_temporal_parameters"]),
                 ("meta_m2", ["meta_gaussian", "meta_gaussian_sigma_mod", "meta_gaussian_re"]),
                 ("miss_m2", ["opt_mi_gaussian", "ft_imputed", "bx_prepared_joint_numeric"]),
                 ("missresp_m2", ["opt_missing_response_include", "opt_missing_response_drop", "ft_nobs_missing_response", "jo_drm_listwise"])]:
    for _rid in _ids:
        _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=_d, notes=_S6[_d] + "; same R and Julia calls as " + _rid + ("; " + _r["notes"] if _r["notes"] else ""))
        ROWS.append(_r)

# Batch 7 (7 Dec): more single-fixture PASS rows on `main`, repeated on main2 (same R and Julia calls).
_byid = {r["row_id"]: r for r in ROWS}
for _rid in ["fe_gaussian_const", "fe_gaussian_sigma_multi", "fe_gaussian_interaction", "fe_gaussian_reml", "fe_gaussian_poly", "fe_student_ls", "fe_student_nu_x",
             "fe_gamma_const", "fe_nbinom2_const", "fe_beta_const", "fe_zob_zoi_z", "fe_binomial_probit", "fe_binomial_cloglog", "fe_betabinomial",
             "re_gaussian_slope_indep", "re_gaussian_reml", "re_gaussian_sigma_re", "re_student_int", 
             "re_binomial_probit_int", "re_beta_crossed", 
             "ft_logLik", "ft_AIC", "ft_BIC", "ft_aicc", "ft_nobs", "ft_df_residual", "ft_aic_poisson_re", "ft_aic_nbinom2", "ft_fixef", "ft_sigma",
             "ft_chibar_pvalue", "ft_converged", "ft_predict_link", "ft_predict_parameters", "ft_marginal_parameters", "ft_prediction_grid", "ft_fitted",
             "ft_residuals_response", "ft_residuals_quantile_poisson", "ft_simulate", "ft_simulate_poisson_re", "ft_simulate_nbinom2", "ft_summary", "ft_print",
             "ft_update", "ft_gradient_hessian", "jo_re_sd_vc", "jo_estimation_method", "jo_lrtest", "jo_coeftable", "jo_stderror", "jo_reml_ml_loglik",
             "ft_fitted_pearson_poisson", "ft_fitted_pearson_nbinom2", "ft_fitted_pearson_gamma", "ft_fitted_pearson_beta", "ft_aic_df_student",
             "ft_aic_df_tweedie", "ft_aic_df_zob", "ft_aic_df_betabinomial", "ft_aic_df_cumlogit", "ft_aic_df_re_gaussian_slope_corr", "ft_aic_df_re_beta_int",
             "ft_aic_df_re_ord_int", "ft_fitted_resid_fe_binomial_logit", "ft_fitted_resid_fe_betabinomial",
             "ft_fitted_resid_fe_tweedie", "ft_fitted_resid_fe_student_ls", "bx_bridge_engine_julia_gaussian", "bx_bridge_engine_julia_xfam"]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=M2, notes=N2 + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)

# Batch 8 (7 Dec): rows that need columns main2 lacks, on main2b = main2 plus weights, offset, skew-normal,
# zero-inflated, truncated, hurdle and 0/1 columns (gen_data.R last block, seed 20261211; main2.csv unchanged).
NB8 = "second dataset main2b (main2 plus wts, off, ysk, yzip, yznb, ytnb, yhnb, ybin01; seed 20261211) for the row of the same name without _s2"
for _rid in ["fe_gaussian_weights", "fe_skewnormal", "fe_poisson_zi_const", "fe_poisson_zi_z", "fe_poisson_weights", "fe_nbinom2_zi", "fe_tnbinom2",
             "fe_tnbinom2_hu", "fe_binomial_01", "re_skew_int", "re_tnb_int", "re_poisson_zi_int", "re_nbinom2_zi_int", "re_tnb_hu_int", "ft_weights",
             "ft_aic_df_tnbinom2_hu", "ft_aic_df_re_nbinom2_zi_int", "fe_gaussian_offset", "fe_poisson_offset", "fe_nbinom2_offset", "fe_gamma_offset",
             "fe_binomial_offset", "fe_beta_offset", "fe_lognormal_offset", "re_poisson_int_offset", "fe_nbinom2_weights", "fe_gamma_weights", "re_gaussian_int_weights"]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data="main2b", notes=NB8 + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)

# Batch 8c: crossed rows on main2c (main2 with ynb, ygam, ybb redrawn to carry the h effect; on main2 itself sd:h sits at zero).
NC8 = "second dataset main2c (main2 with ynb, ygam, ybb redrawn with the crossed h effect; seed 20261211) for the row of the same name without _s2"
for _rid in ["re_nbinom2_crossed", "re_gamma_crossed", "re_bb_crossed", "ft_aic_df_re_gamma_crossed"]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data="main2c", notes=NC8 + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)

# Batch 9 (7 Dec): the last single-fixture PASS rows. phylo_t2 / phylo_t2b (own tree), biv2, and main3 (seed 20261212).
_byid = {r["row_id"]: r for r in ROWS}
_S9 = {"phylo_t2": _S4["phylo_t2"], "biv2": NB2_,
       "phylo_t2b": "second dataset phylo_t2b (phylo_t2 plus y2 with a correlated phylogenetic effect; same tree as phylo_t2; seed 20261212)",
       "main3": "second dataset main3 (seed 20261212): 30 groups, n = 450, a true correlated random slope in ybin and a group SD rising with zg"}
for _rid, _d in [("opt_penalty_phylo", "phylo_t2"), ("ft_phylo_penalty_sweep", "phylo_t2"), ("ft_plot_corpairs", "biv2"), ("jo_corpairs_data", "biv2"),
                 ("bx_biv_phylo_q2", "phylo_t2b"), ("re_gaussian_sd_z", "main3"), ("re_binomial_slope_corr", "main3")]:
    _r = dict(_byid[_rid]); _r.update(row_id=_rid + "_s2", data=_d, notes=_S9[_d] + "; same R and Julia calls as " + _rid + ("; " + _r["notes"] if _r["notes"] else ""))
    ROWS.append(_r)
