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

## D5. Three behaviour-only rows converted to numeric drivers (4 Dec 2026, lane red-1204n)

`ft_profile_curve`, `ft_profile_targets` and `ft_corpairs` were EXISTS_ONLY. They now compare values; harness change only, no package code, tolerance (default rtol 1e-4) or expectation changed. Totoro run, same data and seeds: all three PASS (`ft_profile_curve`: profile CI of mu slope x, max rel diff 4.3e-6; `ft_profile_targets`: 5 estimates, 1.5e-10; `ft_corpairs`: n, mean, min, max of rho12, 4.8e-7). Julia `corpairs` returns the per-observation vector while R returns a summary row, so Julia is summarised (mean, min, max) in the row code.

Fresh 4 Dec re-score at #1689 head c13e469c9 (Totoro, no LD_PRELOAD): PASS 154; the 3 bridge rows show NOT_RUN rc=139 only because the embedded-JuliaCall driver needs LD_PRELOAD=<julia>/lib/julia/libunwind.so.8; they PASS with it (157 at the head commit). Every other non-PASS row is excluded (held, documented, or fixed in an open draft PR).

## D6. Five more behaviour-only rows given values (4 Dec 2026, lane red-1204n, batch 2)

Harness change only (`rows_feat.py`); no package code, tolerance (default rtol 1e-4) or expectation changed. Totoro, same data and seeds as the scorecard:

- `ft_check_drm`: PASS. Compares the overall ok flag and the converged status (both 1). The old R driver read `ck$ok`, which is NULL because `check_drm()` returns a data frame with the flag in `attr(ck, "ok")`; the existence-only rule had hidden that driver bug.
- `ft_convergence_info`: PASS. Compares converged, positive-definite Hessian and the status label. Julia has no `convergence_info()`, and `control_info(fit)` returns `nothing` for this fit, so the Julia side now reads `check_drm(fit)` and `convergence_status(fit)`.
- `ft_associate_pairs`: PASS. Latent-normal association alpha, eta and pair logLik (Gaussian x Bernoulli); max rel diff 1.0e-7.
- `ft_structured_effects`: PASS. Number of structured terms (1) plus their dpar, kind and grouping labels (`mu`, `phylo`, `species`, all equal).
- `ft_family`: still EXISTS_ONLY, although the family name now matches (`gaussian` on both sides). `compare.py` turns a differing `txt` field into a FAIL but does not count a matching one as a compared quantity, so a text-only row cannot reach PASS.

Not converted: `bx_coevolution_summary`. It is built on the q4 fit that Shinichi marked KNOWN_GAP on 4 Dec, and `bx_coevolution_cor` and `bx_coevolution_vc` already compare the q4 numbers. `ft_print` and `ft_summary` are text output only.

Question for Shinichi (Q-D6): should `compare.py` count a matching `txt` field as a compared quantity, so that text-only rows such as `ft_family` can PASS? (rec) Yes: count it, because a mismatch already fails the row, so counting matches makes the rule symmetric. This would change the PASS count by one (`ft_family`), so it is a scoring-rule change and is left for you to decide; it is not in this PR.
