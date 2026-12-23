# Parity scorecard decisions (DRModels.jl vs drmTMB)

## D1. ph_gaussian_reml: plug-in REML standard errors are kept by design (3 Dec 2026, 3 PM)

Decision (Shinichi, relayed 3 Dec 3 PM): DRModels.jl keeps the plug-in REML standard errors. No default is changed.

Evidence in the scorecard row `ph_gaussian_reml`: the coefficients and the REML logLik agree to 1e-9. The standard errors differ by 0.25 to 0.4% (worst `se:mu:x`, max_rel_diff 0.00392). The ML version of the same model (`ph_gaussian`) has agreeing SEs, so the gap comes only from how the two packages compute SEs under REML.

Status: the row stays FAIL. It is a known, accepted convention difference, not a harness artefact and not a hidden bug. The tolerance is not loosened and the row is not reclassified.

## D2. Codex row diagnoses of 3 Dec 2026 and what the harness changed (4 Dec 2026, claim lead-1204)

No package code, tolerance, default or golden changed. Final statuses are in `scorecard-2026-12-03.csv` (regenerated at this commit); before/after is in the PR #1689 body. Diagnoses are Codex's (out dirs `codex-parity-1203/out/<row>/`).

| row | before | verdict | harness change | remaining (rec), needs Shinichi |
|---|---|---|---|---|
| `re_poisson_sd_z` | FAIL | (b) harness picked Julia's default 41-node adaptive quadrature for a Laplace row | Julia called with `marginal = :Laplace` | none |
| `ft_marginal_parameters` | FAIL | accessor shape differs by design: drmTMB reduces over observations, Julia returns per-observation values; R sigma is the root mean square | Julia summary now `sqrt(mean(sigma .^ 2))`, same summary on both sides | whether Julia should offer a population-averaged `marginal_parameters` as a separate API |
| `ft_residuals_quantile_poisson` | FAIL | (c) intentional reference difference: drmTMB conditional (plug-in) CDF, Julia default marginal CDF (DRModels.jl#1101) | Julia called with `quantile_reference = :plugin` and R's own `runif` uniforms replayed (`gen_data.R` writes `data/unif_seed1.csv`; `ReplayUniforms` in `run_row.jl`) | none (Julia default stays, per #1101) |
| `ph_poisson_sd_z` | FAIL | Codex skipped: resolved by the sqrt(tree height) scale fix | `compare.py` applies the same factor, additively on the log scale, to the `sd_phylo` intercept of non-Gaussian rows only (Gaussian already agrees unshifted: `ph_gaussian_sd_z` stays PASS) | one residual miss in the re-score: `se:mu:(Intercept)` 1.07e-4 relative against the 1e-4 Laplace rule; logLik agree to 1e-10. Left as observed, no tolerance change |
| `biv_lognormal`, `biv_student` | ERROR_R | drmTMB 0.7.0 accepts only intercept-only sigma/rho (and nu) for these families | both sides now intercept-only | `biv_lognormal` now PASS. `biv_student` FAIL: nu is not identified (R non-converged, nu on the flat ridge on both sides, logLik agree to 1e-9), only `se:nu` differs; same class as the `fe_student_ls` KNOWN_GAP, not labelled one here (Shinichi decides) |
| `sp_nbinom2` | FAIL | (b) fixture artefact at the zero-SD boundary: spatial SD at the floor (R 1e-5, Julia 1.5e-4), both fits non-converged, Julia Hessian singular. logLik agree to 1e-12 at a common SD (R: 8.8e-7 at Julia's floor) | row note only; FAIL kept as observed; NOT a KNOWN_GAP | add a separate interior-SD spatial fixture under the same tolerances (follow-up); clamp/convergence reporting policy stays with DRModels.jl#959 |
| `ft_confint_bootstrap` | FAIL | (c) percentile convention: drmTMB Hyndman-Fan type 8, Julia `Statistics.quantile` default type 7 (`src/inference.jl`, `_bootstrap_summary_rows`) | row note only. A shared-response, same-percentile check is not possible in the harness: `bootstrap_ci` takes no responses and no percentile type, and a package change is out of scope | (rec) adopt type 8 in Julia after a package-wide review of bootstrap callers; then verify with shared simulated responses (Codex: both-type-8 on shared draws agrees to 6.5e-12) |

## D3. Rows that do not apply to DRModels.jl (4 Dec 2026)

`str_twolevel_gaussian` is GLLVM-only; `fam_delta_beta` and `ext_update` are GLLVM-only. They have no DRM row and are n/a here, not gaps.

## D4. ft_icc and ft_repeatability: HOLD (4 Dec 2026)

Both stay FAIL and are not touched in this PR. The decision on the confidence-interval centre convention is HELD for Shinichi; no harness, tolerance or package change until he decides.

Re-score (Totoro, full 232 rows, 4 Dec 2026): PASS 150 -> 154, FAIL 15 -> 13, ERROR_R 2 -> 0, KNOWN_GAP 3 unchanged; PASS among PASS+FAIL 90.9% -> 92.2%.

## D5. bx_biv_phylo_q4 recorded as KNOWN_GAP (Shinichi, 4 Dec 2026, 7:38 PM; lane decisions-1204n)

Decision (Shinichi 4 Dec: flat-ridge residual 4.87e-4, accepted): `bx_biv_phylo_q4` is a KNOWN_GAP. The tolerance stays 1e-4 and #1709 (q4 warm restart) is accepted as the fix. Implemented as one line in `known_gaps.tsv`; no tolerance, driver or package change. The row relabels only while it is FAIL.

Caveat, measured: #1709 is an open draft on main and is not in this branch (not merged here by design). The re-score on this tree, without #1709, gives max_rel_diff 0.0948 (`coef:cor:mu2-sigma2`), not the 4.87e-4 quoted in the decision (taken from an earlier lane note, not re-measured here). The label is accurate to the decision; the number is only valid once #1709 lands. Not checked: whether R or Julia is closer to the true optimum along the flat direction.

## D6. Extend the #1649 floor to #1689 (Shinichi 4 Dec 7:38 PM: extend #1649 floor to #1689)

The floor approved on 3 Dec for GLLVModels.jl #1649 (`compare.py`, commit b0145dc9a) is applied here exactly in kind, scorecard only:

1. Absolute floor: non-logLik quantities with max(|a|,|b|) < 0.05 get an absolute tolerance of at least 1e-4. It is a `max` with the row's own atol, so `approx:` and `abs:` rows are never tightened. logLik is unchanged.
2. Documented skip: `nu:(Intercept)` (the df, 2 + exp(eta)) above 1e3 on either side is not compared, and the skip is written in the row notes. DRM has no `d.df.*` key; `nu:(Intercept)` is the analogue. The SE of nu is still compared (as in #1649, where the SE stayed compared).

Re-score (Totoro, full 232 rows, 4 Dec 2026): PASS 157 -> 159, FAIL 13 -> 12, KNOWN_GAP 3 -> 2. Changes: `fe_student_ls` and `ph_poisson_slope` KNOWN_GAP -> PASS (the floor now passes them; a stale label correctly drops); `bx_biv_phylo_q4` FAIL -> KNOWN_GAP (D5). `biv_student` stays FAIL (convergence mismatch R=FALSE, Julia=true, plus the SE of nu); the nu skip did not change that. Note for review: `fe_student_ls`'s KNOWN_GAP reason said nu and its SE are not identified; with the floor it is PASS, so that reason is now unused (row stays listed in `known_gaps.tsv`, harmless; remove it if you prefer).

Harness note: the three embedded-Julia bridge rows (`bx_bridge_engine_julia_gaussian`, `bx_bridge_engine_julia_xfam`, `bx_prepared_joint_numeric`) segfault under parallel xargs without `LD_PRELOAD=<julia>/lib/julia/libunwind.so.8`; they were re-run with it and PASS.

## D7. Re-score of 5 Dec 2026: #1714 and #1715 evidence folded in, #1707 checked (lane drm-red-1205d)

Scorecard only. No package code, tolerance, default or golden changed; no status changed.

1. `ft_confint_bootstrap` and `sp_nbinom2`: row notes now cite Cursor's draft PRs. #1714 pins the percentile convention on drmTMB's own 40 draws (type 8 matches drmTMB to 2e-15; Julia's type 7 is off by up to 0.575). #1715 adds an interior-SD spatial NB2 fixture that passes under the same tolerances (worst `coef:sd:site` 5.05e-7). Both rows stay FAIL here. The open questions (adopt type 8; whether the interior fixture covers `sp_nbinom2`) are on Shinichi's card, Q-D7.
2. `rm_gaussian_reml`, `sp_gaussian_reml`, `meta_gaussian_reml`: re-run on Totoro with the Julia side at draft #1707 (`1e68a5a0a`) and the canonical data (`main.csv` SHA-256 `0753572d...dd69`). All three PASS: worst max_rel_diff 3.15e-7 (`rm`, `se:sigma:(Intercept)`), REML logLik equal, `converged` true on both sides. This branch does not contain #1707, so the three rows stay FAIL in this CSV until #1707 lands.
3. `ph_gaussian_reml` (D1): the SE gap was measured. Julia reports the plug-in `(X'V^-1 X)^-1` SEs (0.3577424, 0.0679575). drmTMB adds the `J Sth J'` term for the uncertainty in the variance parameters, which equals the full joint (beta, theta) inverse (0.3586276, 0.0682247); reproduced to 1e-8. D1 stands.

Full re-score (Totoro, 232 rows, head 45c69da2d plus these notes): PASS 159, FAIL 12, KNOWN_GAP 2, MISSING_IN_R 27, MISSING_IN_JULIA 14, EXISTS_ONLY 14, REFUSED_BOTH 4. Same counts as 4 Dec; every number in the CSV reproduced exactly. With #1707 the count would be PASS 162, FAIL 9.

## D8. Re-score of 6 Dec 2026: tests-only drafts folded as drivers, source drafts folded as a projection (lane drm-day-1206)

No package code, tolerance, default or golden changed.

1. Seven rows get numeric drivers taken from tests-only drafts: `ft_update` (#1716), `jo_lrtest` (#1716), `jo_re_sd_vc` and `jo_estimation_method` (#1713), `jo_temporal_parameters`, `jo_drm_listwise` and `jo_corpairs_data` (#1717). All seven compare native drmTMB output with DRModels.jl on the scorecard's own data, and all seven PASS on Totoro at this branch's package code (head eba61e12f): worst max_rel_diff 3.5e-10 (`ft_update`), 2.5e-11 (`jo_re_sd_vc`), 8.4e-15 (`jo_estimation_method`), 1.7e-15 (`jo_lrtest`), 1.1e-10 (`jo_temporal_parameters`), 7.4e-7 (`jo_drm_listwise`), 2.2e-4 on one near-zero `rho12` value (`jo_corpairs_data`, within the exact rule's absolute floor). The `ft_update` R side is a direct refit, because drmTMB's `update()` covers pair-association objects only. Counts: PASS 159 -> 166, MISSING_IN_R 27 -> 21, MISSING_IN_JULIA 14 -> 13. Only these seven CSV rows changed; the other 225 are the D7 numbers (same package code, same data, `main.csv` SHA-256 `0753572d...`).
2. drmTMB draft #2024 (`jo_mf_accessors`, `bx_xfam_gaussian_poisson`, `bx_xfam_gaussian_nbinom2`) was not folded. Its R drivers call `drmTMB(..., engine = "julia")`, so both columns would be DRModels.jl. This is on the card as Q-D9. drmTMB draft #2022 (`jo_coeftable`, `jo_stderror`, `jo_reml_ml_loglik`) is a native-R candidate for the same treatment, but another lane holds those rows, so it is left for them.
3. Projection with the three source drafts. On Totoro, a local-only merge of this branch with #1695 (`bf5f1fc70`), #1707 (`1e68a5a0a`) and #1718 (`1e53952f9`), all 232 rows: `re_student_crossed`, `ph_poisson_sd_z`, `rm_gaussian_reml`, `sp_gaussian_reml` and `meta_gaussian_reml` go FAIL -> PASS (worst 1.24e-6, `re_student_crossed` `se:nu:(Intercept)`). No other row changed status or any number. (The three JuliaCall bridge rows need `LD_PRELOAD=<julia>/lib/julia/libunwind.so.8`; re-run with it, they PASS as before.) With those three drafts and item 1 together, the count would be PASS 171, FAIL 7. The seven remaining FAILs are skip-listed or waiting on the card: `biv_student`, `ph_gaussian_reml` (D1), `ft_icc`, `ft_repeatability`, `bx_coevolution_cor`, `sp_nbinom2` and `ft_confint_bootstrap` (Q-D7).

## D9. Re-score of 6 Dec 2026 (afternoon): seven more rows get numeric drivers (lane drm-build-1206)

No package code, tolerance, default or golden changed. Every new driver uses the scorecard's default `exact` rule (rtol 1e-4, atol 1e-6).

1. drmTMB draft #2022 (codex-api-1205, tests-only) pins three Julia accessors to native drmTMB output. Its R side is folded here as drivers, the way D8 item 1 folded #1713/#1716/#1717; #2022 itself is untouched. `jo_coeftable`: all six coeftable columns (estimate, SE, z, p, Wald 95% bounds) against R `summary()$coefficients`, `sqrt(diag(vcov()))`, the normal z and two-sided p derived from them, and `confint()` (Wald, link scale); 30 quantities, worst 1.35e-5 on the smallest p-value. `jo_stderror`: worst 7.8e-7. `jo_reml_ml_loglik`: ML part only, 2.3e-15; `ml_loglik` on a REML fit has no drmTMB counterpart and stays uncompared (the REML logLik is `jo_estimation_method`). MISSING_IN_R 21 -> 18.
2. Four EXISTS_ONLY rows now compare values. `ft_summary`: estimate and SE columns of the summary table (worst 7.8e-7). `ft_print`: the observation count and logLik read back from the printed text; drmTMB prints logLik to 4 significant digits on the message stream, Julia's `text/plain` show to 4 decimals, re-rounded to 4 significant digits (exact match). `ft_plot_corpairs`: the data each plot draws, R `plot_corpairs()$data` against Julia `corpairs_data(fit)` (what Julia `plot_corpairs` passes to `drm_figure`), plus a check that `plot_corpairs` is exported; the figure itself is not rendered (worst 4.8e-7). `ft_meta_vcov_bivariate`: per-study variances and within-study covariance from R's 4x4 block-diagonal matrix against Julia's `MetaVcovBivariate` fields (worst 9.7e-16). EXISTS_ONLY 14 -> 10.
3. Counts: PASS 166 -> 173 of 232 (74.6%); FAIL 12, MISSING_IN_JULIA 13, KNOWN_GAP 2 and REFUSED_BOTH 4 unchanged. Runs: Totoro, this branch's package code (head ae6275ee0), same data (`main.csv` SHA-256 `0753572d...`). Only these seven CSV rows changed; the three `jo_*` rows move to the end of the feature block in `rows.tsv` and the CSV.
4. Not converted: `ft_plot_parameter_surface` (R draws a user-supplied table of predicted parameters over a covariate; Julia's function of the same name draws a log-likelihood surface over two parameters, so there is no shared value) and `ft_coevolution` (a placeholder duplicating `bx_coevolution_cor/vc/summary`; codex 3 Dec found all 92 accessor numbers equal on a shared covariance). Both are on the card (Q-D10, Q-D11).

## D10. Re-score of 6-7 Dec 2026 (night): second fixtures for single-dataset PASS rows (lane night-drm-1206n)

No package code, tolerance, default or golden changed. Every new row uses the scorecard's default rules (`exact`: rtol 1e-4, atol 1e-6; `Laplace` for the integrated rows).

1. New dataset `main2` (`gen_data.R`, last block, own seed 20261207): n = 240, 12 groups of 2 to 43 rows (unbalanced on purpose), a 70/30 factor, different coefficients from `main`, and a correlated random slope in the Gaussian response. It is appended after every other block, so no other dataset moves: `main.csv` keeps SHA-256 `0753572d...`, and `phylo`, `slope`, `missresp` and `unif_seed1` are byte-identical. `main2.csv` SHA-256 starts `25197e45`.
2. 41 new rows (`rows_fix2.py`), all repeats of rows that already pass on one dataset:
   - offsets (the `off` column of `main`, which no row used before): `fe_{gaussian,poisson,nbinom2,gamma,binomial,beta,lognormal}_offset`, `re_poisson_int_offset`. 8 PASS (worst 8.3e-7).
   - prior weights on more families: `fe_nbinom2_weights`, `fe_gamma_weights`, `re_gaussian_int_weights`. 3 PASS (worst 9.9e-7).
   - 16 fit rows on `main2` (`*_s2`: Gaussian location-scale, lognormal, Gamma, Poisson, NB2, binomial, beta, cumulative logit; Gaussian `(1|g)`, `(1|g)` with sigma ~ z and `(1 + x|g)`; Laplace `(1|g)` for Poisson, NB2, binomial, Gamma and cumulative logit). 15 PASS (worst 1.4e-6). `re_gaussian_slope_corr_s2` needed the same `compare.py` name-map entry as `re_gaussian_slope_corr`.
   - 14 post-fit feature rows repeated on `main2` (`ft_*_s2`: deviance, vcov, Wald confint, predict response/sigma, Pearson and quantile residuals, conditional fitted, ranef, re_sd, Poisson RE predict and fitted, NB2 mean predict, NB2 profile confint). 14 PASS.
3. One new FAIL: `re_ord_int_s2`. Estimates, cutpoints, sd(g) and logLik agree with drmTMB to 1e-9, but Julia reports `converged = false`. L-BFGS stopped on its objective-change test at gradient 4.3e-8, above `g_tol = 1e-8`. Fix in draft DRModels.jl#1720 (polish from the minimiser on the three cumulative-logit RE routes, as `_optimize_corr_ranef` already does). Projection with #1720's code (`1dc9b40ee`): `re_ord_int_s2` PASS.
4. Counts (Totoro, this branch's package code = main `ffe6b6f33`, 297 rows): PASS 197 -> 237, FAIL 12 -> 13; MISSING_IN_R 18, MISSING_IN_JULIA 13, EXISTS_ONLY 10, REFUSED_BOTH 4 and KNOWN_GAP 2 unchanged. All 256 older rows are identical to the previous CSV in status, worst quantity, max_rel_diff and both logLik columns. The three JuliaCall bridge rows were re-run with `LD_PRELOAD=<julia>/lib/julia/libunwind.so.8` and `DRM_JL_REPO` set, as before, and PASS. With #1720: PASS 238, FAIL 12.

## D11. Second fixtures, batch 2 (7 Dec 2026, lane night-drm-1206n)

No package code, tolerance, default or golden changed.

1. `main2` gets extra columns, drawn after its D10 columns so those stay identical (checked: the D10 columns of the new `main2.csv` equal the old file exactly, and every `_s2` row from D10 re-scores to the same numbers): a second crossed factor `h` (6 levels of 19 to 82 rows), `zg` (group mean of z), `yc` and `ypoc` (Gaussian and Poisson responses carrying both g and h effects), `ytw`, `yzob`, `ybb`/`failbb`, and `ybinc`/`failc` (binomial with g and h). Every other dataset is unchanged (`main.csv` SHA-256 `0753572d...`).
2. 12 new rows, all PASS: `fe_tweedie_s2`, `fe_zob_s2`, `fe_betabinomial_ls_s2`, `re_gaussian_crossed_s2`, `re_lognormal_crossed_s2`, `re_poisson_crossed_s2`, `re_binomial_crossed_s2`, `re_beta_int_s2`, `re_lognormal_int_s2`, `re_tweedie_int_s2`, `re_zob_int_s2`, `re_poisson_sd_z_s2` (worst 1.4e-6). A first version of `re_binomial_crossed_s2` used `ybin`, which has no h effect: sd(h) went to the zero boundary and neither fit converged, a fixture fault rather than a parity gap, so the row now uses `ybinc`.
3. Counts (309 rows): PASS 237 -> 249, FAIL 13 (only `re_ord_int_s2` is new since D9; PASS with draft #1720).

## D12. Second fixtures, batch 3: biv2 (7 Dec 2026, lane night-drm-1206n)

No package code, tolerance, default or golden changed.

1. New dataset `biv2` (`gen_data.R`, last block, own seed 20261208): n = 220, rho12 falling in x (the `biv` data has it rising), different means and scales. Every other dataset is byte-identical.
2. 8 new rows, all PASS: `biv_gaussian_const_s2`, `biv_gaussian_rho_x_s2`, `biv_gaussian_sigma_z_s2`, `biv_gaussian_reml_s2`, `biv_lognormal_s2`, `ft_rho12_s2`, `ft_sigma_biv_s2`, `ft_predict_biv_s2` (worst 4.4e-6, `ft_rho12_s2`).
3. Not added: a second phylogeny fixture. A first try used the same tree, a new seed and 1 to 6 rows per species. Both drmTMB and DRModels.jl failed to converge on most `ph_*` rows, and with the species SD raised from 0.5 to 1.0, drmTMB estimated the Gaussian species SD at 0.10. The species effect is weakly identified on this tree at that sample size, so the data say nothing about parity. A useful second phylogeny fixture probably needs a second tree, which needs a `tree2.nwk` read in both drivers. That is left for a later batch.
4. Counts (317 rows): PASS 249 -> 257, FAIL 13.

## D13. Second fixtures, batch 4: own tree, relatedness matrix and coordinates (7 Dec 2026, lane night-drm-1206n)

No package code, tolerance, default or golden changed.

1. Harness: `run_row.R` and `run_row.jl` now load `<data>.nwk`, `<data>.K.csv` and `<data>.coords.csv` when a dataset ships them, in place of the shared `tree.nwk`, `K.csv` and `coords.csv`. No older dataset has such a file, so every older row runs exactly as before (rows.tsv: the 317 older lines are unchanged; all 63 earlier `_s2` rows were re-run under the new drivers with unchanged status).
2. New datasets (`gen_data.R`, last block, own seed 20261209; older data byte-identical): `phylo_t2` (own 60-tip coalescent tree, 4 rows per species, phylo SD 0.8, plus an iid species effect in `y`), `relmat_k2` (own 40 x 40 relatedness matrix, 5 rows per id), `spatial_c2` (own 50 sites on a 20 x 15 square, 4 rows per site).
3. 22 new rows, the same R and Julia calls as the named rows: `ph_{gaussian, gaussian_ls, gaussian_sd_z, gaussian_plus_iid, poisson, nbinom2, gamma, beta, binomial}_s2`, `ft_aic_df_ph_gaussian_s2`, `rm_{gaussian, poisson, nbinom2, gamma}_s2`, `an_{gaussian, poisson}_s2`, `ft_heritability_s2`, `sp_{gaussian, poisson, gamma, binomial}_s2`, `ft_aic_df_sp_gaussian_s2`. 21 PASS. `compare.py` NAME_MAP gained the `_s2` twins of three existing explicit entries (`ph_gaussian_sd_z`, `sp_binomial`, and `re_poisson_slope_corr` for a later batch).
4. One FAIL: `sp_poisson_s2`, `coef:mu:(Intercept)` relative 2.5e-4 (absolute 3.2e-5 against an SE of 0.72). The drmTMB logLik is 1e-9 higher and does not move under `rel.tol = 1e-14`, so DRModels.jl stops short along a flat direction. Kept as observed; the Julia side is being checked for the missing-polish pattern fixed for cumulative logit in DRModels.jl#1720.
5. Not added: `sp_nbinom2` (card Q-D7, draft #1715 holds its interior-SD fixture), `ph_lognormal` (KNOWN_GAP, #1719), `ph_bb` (R refuses), and the REML structured rows (open FAIL rows).
6. Counts (339 rows): PASS 257 -> 278, FAIL 13 -> 14.

## D14. Second fixtures, batches 5 and 6: options, inference, slope, temporal, meta-analysis and missing data (7 Dec 2026, lane night-drm-1206n)

No package code, tolerance, default or golden changed.

1. Batch 5, on `main2`: `opt_priors_normal_fe_s2`, `opt_priors_ridge_s2`, `opt_priors_sd_gamma_s2`, `opt_control_start_s2`, `ft_confint_profile_s2`, `ft_lrt_anova_s2`, `ft_lrt_boundary_s2`. All PASS.
2. Batch 6, new datasets (`gen_data.R`, last block, own seed 20261210; older data byte-identical): `slope_s2` (30 groups, true slope SD 0.35, intercept-slope correlation -0.3), `temporal_t2` (36 ids x 7 occasions, AR(1) 0.4, elapsed = 1.5 x occ), `meta_m2` (k = 80, 15 groups with a true group effect), `miss_m2` (n = 200, x correlated with z, 50 x missing), `missresp_m2` (the `main2` y, x, z, f with 35 responses missing).
3. 17 rows on them, the same R and Julia calls as the named rows: `re_poisson_slope_{corr, indep}_s2`, `tm_{ar1, ou, homtoep}_s2`, `ft_aic_df_tm_ar1_s2`, `jo_temporal_parameters_s2`, `meta_gaussian{, _sigma_mod, _re}_s2`, `opt_mi_gaussian_s2`, `ft_imputed_s2`, `bx_prepared_joint_numeric_s2` (JuliaCall bridge, run with `LD_PRELOAD` and `DRM_JL_REPO` as before), `opt_missing_response_{include, drop}_s2`, `ft_nobs_missing_response_s2`, `jo_drm_listwise_s2`. All PASS.
4. Counts (363 rows): PASS 278 -> 302, FAIL 14.

## D15. Second fixtures, batches 7 and 8: the remaining single-fixture PASS rows on `main` (7 Dec 2026, lane night-drm-1206n)

No package code, tolerance, default or golden changed.

1. Batch 7: 70 PASS rows on `main` repeated on `main2` with the same R and Julia calls (fixed-effect families and links, random-effect variants, post-fit features, `jo_*` accessors, AIC/df rows, and the two JuliaCall bridge rows, run with `LD_PRELOAD` and `DRM_JL_REPO` as before). All PASS.
2. Batch 8: new datasets (`gen_data.R`, last block, own seed 20261211; `main2.csv` and every older file byte-identical). `main2b` = `main2` plus `wts`, `off`, `ysk`, `yzip`, `yznb`, `ytnb`, `yhnb`, `ybin01`, for 28 rows that need those columns (weights, offsets, skew-normal, zero-inflated, truncated, hurdle, 0/1 binomial). `main2c` = `main2` with `ynb`, `ygam`, `ybb` redrawn to carry the crossed `h` effect, for 4 crossed rows. All 32 PASS.
3. Not added (fixture faults on `main2`, not parity findings): `re_gaussian_sd_z_s2` (drmTMB non-converged with 12 groups for the SD regression; estimates agree), `re_binomial_slope_corr_s2` (the `main2` binomial response has no random slope, so the correlation sits at -1 on both sides; estimates agree, only the convergence flag differs), and the crossed NB2, Gamma and beta-binomial rows on `main2` itself (no `h` effect in those responses, `sd:h` at zero; moved to `main2c`).
4. Finding, no action: on that `main2` boundary fixture (no `h` effect), the DRModels.jl Gamma crossed route ended 0.20 log-likelihood units below drmTMB (-303.035 vs -302.838), both flagged non-converged. With a real `h` effect (`main2c`) the two agree to 1e-12.
5. `compare.py` NAME_MAP gained `re_binomial_slope_corr_s2` (kept although the row is not added, so a later fixture can use it).
6. Counts (465 rows): PASS 302 -> 404, FAIL 14.

## D16. Second fixtures, batch 9: the last single-fixture PASS rows (7 Dec 2026, lane night-drm-1206n)

No package code, tolerance, default or golden changed.

1. New datasets (`gen_data.R`, last block, own seed 20261212; older data byte-identical): `phylo_t2b` (`phylo_t2` plus `y2`, which shares a correlated phylogenetic effect; same tree, written as `phylo_t2b.nwk`) and `main3` (30 groups, n = 450, a true correlated random slope in `ybin`, and a group SD that rises with the group covariate `zg`).
2. 7 rows, the same R and Julia calls as the named rows: `opt_penalty_phylo_s2`, `ft_phylo_penalty_sweep_s2` (phylo_t2), `ft_plot_corpairs_s2`, `jo_corpairs_data_s2` (biv2), `re_gaussian_sd_z_s2`, `re_binomial_slope_corr_s2` (main3; these two were dropped from `main2` in D15 as fixture faults) and `bx_biv_phylo_q2_s2` (phylo_t2b). 6 PASS.
3. One FAIL, kept as observed: `bx_biv_phylo_q2_s2`. drmTMB reaches logLik -519.626 at the boundary (phylo correlation 0.999999, mu2 phylo SD 0.046); DRModels.jl reports converged at an interior point with logLik -520.754, 1.13 units lower (mu2 intercept -0.278 vs -0.245, sigma2 intercept -0.659 vs -0.625). The first draw of `y2` (weaker mu2 signal) gave agreement to 1.2e-5 in logLik, both near the same boundary, so the log-likelihood definitions agree; this draw separates the two optimisers. Not diagnosed. The open question is whether the Julia q2 objective at the drmTMB optimum is lower than at its own end point, in which case the Julia optimiser misses a boundary optimum. Question on the card.
4. Not added: `ph_poisson_slope` (its base row passes with the slope SD on the zero boundary), `bx_coevolution_vc` (q4 family, card-held), `ft_meta_vcov_bivariate` (takes no data).
5. Counts (472 rows): PASS 404 -> 410, FAIL 14 -> 15.

## D17. Follow-up on the two batch-4/9 FAIL rows (7 Dec 2026, lane night-drm-1206n)

No scorecard row, tolerance or expectation changed in this entry.

1. `sp_poisson_s2` (D13): a Julia bug, fixed in draft DRModels.jl#1721. `_fit_poisson_general_laplace` polished its first L-BFGS stop with a finite-difference gradient, which read 4.7e-9 (below `g_tol`) where the analytic gradient was 6.2e-5, so the polish did nothing. With the analytic-gradient polish the row PASSes (5e-7), and every other Poisson phylo / relmat / animal / spatial row gets tighter, with no status change. Projection with #1721: PASS 411, FAIL 14.
2. `bx_biv_phylo_q2_s2` (D16): not a bug in either objective. Evaluated in Julia's own objective, the drmTMB optimum scores logLik -519.6258 (1.13 above Julia's end point, and equal to drmTMB's value to 1e-6). Julia's end point is a genuine interior local optimum: restarts from it stay there. Julia starts with the lower Cholesky entry near zero reach the drmTMB boundary mode (rank-1 phylogenetic covariance, correlation near 1). The fixed start `Lambda0 = [0.25 0.02; 0.02 0.25]` in `_fit_bivariate_q2_structured` falls into the interior basin. A fix would add a second start, which changes how the fitter behaves, so it is a card question (Q-DN1), not a code change here. The row stays FAIL as observed.

## D18. Stacked projection on all 472 rows with the six source drafts (7 Dec 2026, lane day-drm-red-1207)

No scorecard row, tolerance, expectation or default changed. The committed CSV stays the main-based score (DRModels.jl `ffe6b6f33`).

1. Every FAIL row in this CSV already has a source draft or a card entry. Source drafts: `re_student_crossed` (#1695), `rm_gaussian_reml`, `sp_gaussian_reml`, `meta_gaussian_reml` (#1707), `ph_poisson_sd_z` (#1718), `re_ord_int_s2` (#1720), `sp_poisson_s2` (#1721). Card or held: `biv_student`, `ph_gaussian_reml` (D1), `ft_icc`, `ft_repeatability` (D4), `ft_confint_bootstrap`, `sp_nbinom2` (Q-D7), `bx_coevolution_cor` (q4), `bx_biv_phylo_q2_s2` (Q-DN1).
2. Projection. On Totoro, this branch was merged locally (not pushed) with #1695 `bf5f1fc70`, #1707 `1e68a5a0a`, #1718 `1e53952f9`, #1719 `bb2465723`, #1720 `1dc9b40ee` and #1721 `40ca9b70f`. All six merge cleanly. All 472 rows were re-run, R and Julia, with the same data (`main.csv` SHA-256 `0753572d...`). The six JuliaCall bridge rows were re-run with `LD_PRELOAD` and `DRM_JL_REPO`, as before.
3. Result: PASS 410 -> 418, FAIL 15 -> 8, KNOWN_GAP 2 -> 1. Seven rows change status: `re_student_crossed`, `ph_poisson_sd_z`, `rm_gaussian_reml`, `sp_gaussian_reml`, `meta_gaussian_reml`, `re_ord_int_s2` and `sp_poisson_s2` go FAIL -> PASS (worst 1.24e-6), and `ph_lognormal` goes KNOWN_GAP -> PASS (3.5e-7, #1719). No row got worse. Eleven PASS rows get tighter (for example `ph_gaussian` 4.1e-5 -> 2.9e-7 and `opt_penalty_phylo` 6.4e-5 -> 2.7e-7). The eight remaining FAILs are the card and held rows of item 1.
4. #1721 changed after this run (head `1ea3f4cf3`): the analytic polish is kept only when it does not raise the objective (it did on the `branch_length = 0.2` bootstrap fixture, which made CI red), and main's finite-difference polish is the fallback. Re-scored against that head alone: `sp_poisson_s2` PASS (5e-7). `rm_poisson_s2` and `an_poisson_s2` stay PASS but return to main's 1.07e-5 (card Q-DN4). The projected counts are unchanged.

## D19. `bx_coevolution_cor` and `ph_gaussian_reml` recorded as KNOWN_GAP (Brian on recommendation, 15 Dec 2026; lane drm-dec-1215)

Both rows go into `known_gaps.tsv`, one line each. No tolerance, driver or package change. As with D5, the label applies only while a row is FAIL, so a row that starts to pass shows as PASS.

1. `bx_coevolution_cor` (decision card 15 Dec, D12; filed under this file's D5). Both fits stop non-converged on the small q4 data set. The likelihood is flat (logLik within 1.2e-3, Julia at or above R), so `val:c24` differs by 0.0948 on main `dab56d10`. Antigravity measured 0.0806 on #1709's head `1b37417f7` (15 Dec), so the q4 warm restart does not close the gap. This is an optimiser path on a flat ridge, not a Julia defect.
2. `ph_gaussian_reml` (decision card 15 Dec, D13; filed under this file's D1). Keeping the plug-in REML standard errors was decided on 3 Dec. The coefficients and the REML logLik agree to 1e-9, and the worst SE difference is `se:mu:x` at 0.00392.

The committed `scorecard-2026-12-15.csv` was not re-run here, so both rows still read FAIL in it. The next run of `compare.py` relabels them KNOWN_GAP. Not checked: whether R or Julia is nearer the true optimum along the flat q4 direction.
## D20. Scorecard labels decided 17 Dec 2026 (Shinichi, 6:49 AM MT, via Brian in the Engine team; design approval, not a merge)

Applied by Antigravity (lane antigravity-scorecard-labels-1217) on the committed 16 Dec scorecard (`scorecard-2026-12-16.csv`, `SUMMARY-auto-2026-12-16.md` regenerated with `summarize.py`). No re-run, no tolerance, driver or package change.

- `ft_coevolution`: FAIL -> **KNOWN_GAP** (under decision-card item D12, 15 Dec, as for `bx_coevolution_cor` in D19), added to `known_gaps.tsv`. Same flat q4 ridge as `bx_coevolution_cor`: both fits stop non-converged on the small q4 set and `val:c24` differs by 0.0948 on main dab56d10; the row duplicates the `bx_coevolution_*` rows.
- `ft_make_mesh`: MISSING_IN_JULIA -> **KNOWN_GAP**, added to `known_gaps.tsv`. No Julia counterpart to drmTMB's INLA-style `make_mesh`; accepted, not chased. Because the label mechanism relabelled only FAIL rows, `compare.py` now also relabels a listed MISSING_IN_JULIA row (one-line change; a row whose Julia feature appears reverts to its own status). `summarize.py` wording updated to say KNOWN_GAP can be FAIL or accepted MISSING_IN_JULIA.

Totals (472 rows): before PASS 416, FAIL 11, MISSING_IN_JULIA 10, KNOWN_GAP 3; after PASS 416, FAIL 10, MISSING_IN_JULIA 9, KNOWN_GAP 5. PASS share among PASS+FAIL rows 97.4% -> 97.7%. Other statuses unchanged (MISSING_IN_R 18, EXISTS_ONLY 10, REFUSED_BOTH 4).

## D21. Status of open items when this folder was merged (22 Dec 2026)

No full scorecard was re-run for this note, and the committed tables predate the changes below. Five rows were run on 22 Dec against drmTMB 0.9.0: `ph_gaussian`, `ph_gaussian_reml` (2.7e-7), `ft_icc` and `bx_coevolution_vc` (SDs within 0.7%) PASS, and `fe_poisson_hu` is REFUSED_BOTH.

- D4 (`ft_icc`, `ft_repeatability`) is settled: #1821 (merged 19 Dec) centres the delta interval on the plug-in ratio, as drmTMB does.
- `ft_confint_bootstrap` (D2, D7) is settled: #1822 uses Hyndman-Fan type 8 percentiles, as drmTMB does.
- `bx_coevolution_vc`: the four SDs may differ by up to 5% (was 1%), and Julia's log-likelihood may be at most 0.01 below R's (approved by the repository owner, 21 Dec). The likelihood is flat along these SDs.
- `bx_biv_phylo_q2` and `bx_biv_phylo_q2_s2` are recorded as KNOWN_GAP (approved by the repository owner, 22 Dec). Tolerances are unchanged.
- `re_gaussian_mu_sigma_re` was proposed as a KNOWN_GAP on 21 Dec. No approval is recorded, so it stays FAIL.
- `ph_gaussian_reml` (D1, D19): #1091 changes this route to the joint REML standard errors, as drmTMB reports, following an owner decision of 23 Oct 2026. D1 (3 Dec) says the opposite, so the owner needs to confirm which one holds. The `known_gaps.tsv` row stays; it has no effect while the row passes.
- `fe_poisson_hu`: DRModels.jl now refuses `hu` on `Poisson()`, as drmTMB does (#726).

## D22. Three behaviour-only rows converted to numeric drivers (4 Dec 2026, lane red-1204n)

`ft_profile_curve`, `ft_profile_targets` and `ft_corpairs` were EXISTS_ONLY. They now compare values; harness change only, no package code, tolerance (default rtol 1e-4) or expectation changed. Totoro run, same data and seeds: all three PASS (`ft_profile_curve`: profile CI of mu slope x, max rel diff 4.3e-6; `ft_profile_targets`: 5 estimates, 1.5e-10; `ft_corpairs`: n, mean, min, max of rho12, 4.8e-7). Julia `corpairs` returns the per-observation vector while R returns a summary row, so Julia is summarised (mean, min, max) in the row code.

Fresh 4 Dec re-score at #1689 head c13e469c9 (Totoro, no LD_PRELOAD): PASS 154; the 3 bridge rows show NOT_RUN rc=139 only because the embedded-JuliaCall driver needs LD_PRELOAD=<julia>/lib/julia/libunwind.so.8; they PASS with it (157 at the head commit). Every other non-PASS row is excluded (held, documented, or fixed in an open draft PR).

## D23. Five more behaviour-only rows given values (4 Dec 2026, lane red-1204n, batch 2)

Harness change only (`rows_feat.py`); no package code, tolerance (default rtol 1e-4) or expectation changed. Totoro, same data and seeds as the scorecard:

- `ft_check_drm`: PASS. Compares the overall ok flag and the converged status (both 1). The old R driver read `ck$ok`, which is NULL because `check_drm()` returns a data frame with the flag in `attr(ck, "ok")`; the existence-only rule had hidden that driver bug.
- `ft_convergence_info`: PASS. Compares converged, positive-definite Hessian and the status label. Julia has no `convergence_info()`, and `control_info(fit)` returns `nothing` for this fit, so the Julia side now reads `check_drm(fit)` and `convergence_status(fit)`.
- `ft_associate_pairs`: PASS. Latent-normal association alpha, eta and pair logLik (Gaussian x Bernoulli); max rel diff 1.0e-7.
- `ft_structured_effects`: PASS. Number of structured terms (1) plus their dpar, kind and grouping labels (`mu`, `phylo`, `species`, all equal).
- `ft_family`: still EXISTS_ONLY, although the family name now matches (`gaussian` on both sides). `compare.py` turns a differing `txt` field into a FAIL but does not count a matching one as a compared quantity, so a text-only row cannot reach PASS.

Not converted: `bx_coevolution_summary`. It is built on the q4 fit that Shinichi marked KNOWN_GAP on 4 Dec, and `bx_coevolution_cor` and `bx_coevolution_vc` already compare the q4 numbers. `ft_print` and `ft_summary` are text output only.

Question for Shinichi (Q-D23): should `compare.py` count a matching `txt` field as a compared quantity, so that text-only rows such as `ft_family` can PASS? (rec) Yes: count it, because a mismatch already fails the row, so counting matches makes the rule symmetric. This would change the PASS count by one (`ft_family`), so it is a scoring-rule change and is left for you to decide; it is not in this PR.

Merged and re-run on 23 Dec 2026 (D22 and D23 were D5 and D6 on the #1711 branch). Against drmTMB 0.9.0, on this tree: `ft_profile_curve` (4.3e-6), `ft_profile_targets` (1.5e-10), `ft_corpairs` (4.8e-7), `ft_associate_pairs` (1.0e-7), `ft_check_drm`, `ft_convergence_info` and `ft_structured_effects` PASS; `ft_family` stays EXISTS_ONLY. The committed tables predate this, so they still show the old labels. The Q-D23 question is open and `compare.py` is unchanged.

## D24. `ft_confint_bootstrap` on shared draws (23 Dec 2026, #1714)

#1714 was written while the percentile convention was open. It is settled (D21), so its test now requires Julia's own endpoints, taken from drmTMB's 40 draws, to match drmTMB's; the `@test_broken` is gone. The scorecard row itself, where each side draws its own replicates, PASSES on this tree (worst endpoint 0.365, rule `approx:0.5`). Its row note is updated; no driver or tolerance changed.
