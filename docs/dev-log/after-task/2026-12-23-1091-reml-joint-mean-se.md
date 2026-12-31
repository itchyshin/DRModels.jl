# REML standard errors on the Gaussian phylogenetic-mean route are the joint ones (refs #1091)

## What changed

`bf(y ~ x + phylo(1 | species), sigma ~ 1)`, `Gaussian()`, `method = :REML`
(`_fit_structured_gaussian_sparse_lbfgs` in `src/location_only.jl`).

The covariance of the mean coefficients was the GLS block `(X'V^-1 X)^-1`, with a zero block between
mean coefficients and variance parameters. It is now `(X'V^-1 X)^-1 + G Vvv G'`, with cross block
`G Vvv`. This is the choice of 23 December 2026 (joint, D-336; the plug-in choice of 3 December is
superseded). The code change is one condition: the coupling that the ML arm already added (#978) is
no longer skipped under REML. Estimates, the log-likelihood and the variance-parameter block do not change.

PR #1091 was not merged. Its head sits on the closed PR #1082 and carries 22 commits of other work
(exact REML score, new fixture rows, harness changes) that conflict with this branch in 20 files.
Only the joint standard error was decided, so that part is written fresh here.

## Derivation (done before the code was read against it)

Notation: `V(v) = sigma^2 I + sigma_p^2 S C S'`, `v = (log sigma, log sigma_p)`, `r = y - X b`,
`A(v) = X'V^-1 X`, `p` mean coefficients.

1. ML objective: `l(b, v) = 0.5 [n log 2pi + log|V| + r'V^-1 r]`.
2. The restricted likelihood integrates `b` out with a flat prior. The integral is Gaussian, so it is exact:
   `-log Int exp(-l(b, v)) db = l(bhat(v), v) + 0.5 log|A(v)| - 0.5 p log 2pi =: f(v)`,
   with `bhat(v) = A^-1 X'V^-1 y` (GLS). `f` is what the route minimises over `v`.
3. Write the same thing as a function of the full parameter:
   `R(b, v) = l(b, v) + 0.5 log|A(v)| - 0.5 p log 2pi`.
   The added term does not contain `b`, so `argmin_b R = bhat(v)` and `min_b R = f(v)`. `R` is the
   objective stored on the fit (`fit.nll`), and `R(theta-hat) = -loglik(fit)`.
4. Hessian of `R` at the fitted point:
   - `R_bb = A`
   - `R_bv[:, k] = X'V^-1 V_k V^-1 r`, with `V_1 = 2 sigma^2 I`, `V_2 = 2 sigma_p^2 S C S'`
     (this is `d2 l / db dv`; the log-determinant gives nothing). Its expectation is zero, its value
     at a data set is not.
   - `R_vv = l_vv + 0.5 d2 log|A| / dv dv'`
5. `R_b(bhat(v), v) = 0` for every `v`, so `G := d bhat / dv = -A^-1 R_bv`.
   Then `f'(v) = R_v(bhat(v), v)` and `f''(v) = R_vv + R_vb G = R_vv - R_vb A^-1 R_bv`, the Schur complement.
6. Block inversion of the Hessian of `R`, with `Vvv = (f'')^-1`:

   ```
   Var(bhat)        = A^-1 + G Vvv G'
   Cov(bhat, vhat)  = G Vvv
   Var(vhat)        = Vvv
   ```

7. Why this is drmTMB's number. With `REML = TRUE` drmTMB puts `beta_mu` in TMB's random set beside the
   phylogenetic effects `u`. The Laplace step is exact for this model, so the outer objective is `f(v)` and
   `Var(vhat) = (f'')^-1 = Vvv`. For a random effect `w`, `sdreport` gives
   `Var(w) = [H_ww^-1] + J Vvv J'` with `J = d what / dv`. The `beta_mu` block of the inverse inner Hessian
   over `(u, beta_mu)` is `(X'V^-1 X)^-1 = A^-1`, and `J` for `beta_mu` is `G`. That is line 6.

Reading: `A^-1` is the variance of `bhat` if `v` were known. `G Vvv G'` is the delta-method term for
having estimated `v`. It is a Wald (first-order) covariance, not a Kenward-Roger adjustment.

In the code `G` is `_loconly_beta_jacobian` (central differences of the sparse GLS solution) and `Vvv`
is the inverse of a second difference of the sparse restricted objective, both as before.

## Checks

All on Totoro, Julia 1.13.5, one thread. drmTMB 0.9.0 from `~/prfix-1222/full/dm15/lib`.

Five data sets (`test/fixtures/reml_joint_se_1091/`, written by `test/parity/gen_1091_reml_joint_se.R`):
30 species x 3 rows; 80 species x 1 row with two covariates; 25 species with 1 to 6 rows; 30 species x 4 rows
with 20% missing responses; `ape::carnivora` (112 species, taxonomic tree). All converge in both engines;
REML log-likelihoods agree to 2e-9 or better.

| Data set | Mean SE / drmTMB, before | Mean SE / drmTMB, now | Covariance (mean, log sigma) vs drmTMB, now | Covariance vs inverse Hessian of `R` (central differences of `fit.nll`) |
|---|---|---|---|---|
| rep3 | 0.99998, 0.99952 | 1.00000004, 1.00000001 | 3.8e-7 | 9.4e-7 |
| single2x | 0.99997, 0.99874, 0.99890 | within 1e-8 | 5.9e-7 | 9.3e-6 |
| unbalanced | 1.00000, 0.98483 | 0.99999994, 0.9999986 | 1.1e-5 | 6.1e-5 |
| missing | 0.99997, 0.99516 | within 1.2e-8 | 4.2e-7 | 3.4e-6 |
| carnivora | 0.99236, 0.88537 | 0.99995, 0.99927 | 3.2e-3 | 5.9e-3 |

The test also builds `R(b, v)` densely, takes its Hessian by automatic differentiation, and checks that
(a) its inverse equals `A^-1 + G Vvv G'`, `G Vvv`, `Vvv` (line 6) to 1e-6, (b) drmTMB's covariance matches
that inverse to 1e-4 on all five data sets, carnivora included, and (c) the reported covariance matches it
within the per-case tolerance.

Routes read from the same matrix and checked on every data set: `vcov`, `stderror`, `confint`,
`coeftable` (the table `summary` prints), and `drm_bridge(...)["vcov"]` (the payload R receives).

- Missing responses: the fit with `missing` values equals the fit on the observed rows (estimates to 1e-8,
  covariance to 1e-6), and that case matches drmTMB as in the table.
- Weights: refused on this route under ML and REML (`ArgumentError`), unit weights included. Nothing to report.
- Sigma predictors (`sigma ~ x`) and `algorithm = :em` with REML: refused (`ArgumentError`). Tested.

Fails without the change: `test_1091_reml_joint_mean_se.jl` 105 pass, 25 fail on the base source (five
assertions on each data set); 136 of 136 with the change. `test_reml_reml_phylo_mean.jl` asserted the GLS
block; it now asserts the joint blocks.

Neighbours, all green with the change (26 files): `test_reml_reml_phylo_mean`, `test_946_reml_fd_boundary`,
`test_1170_reml_unitfree_converged`, `test_variance_boundary_724_697`,
`test_gaussian_structured_missing_response`, `test_gaussian_phylo_mean_missing_response`,
`test_reml_surface_contract`, `test_check_drm`, `test_j2_convergence_vcov`, `test_phylo_penalty`,
`test_979_sparse_sigma1_sd_phylo_scale`, `test_bootstrap`, `test_twin_gap_639`, `test_finite_hessian_nan`,
`test_fit_derivatives`, `test_location_only_reml_mme`, `test_vcov_scale_free_flag`, `test_fdhess_sweep2`,
`test_coverage_location_only_labels`, `test_structured_plus_ordinary_bar`, `test_lss_missing_response`,
`test_bridge_option_passthrough`, `test_entry_keyword_refusals`, `test_fitted_phylo_modes`, `test_bridge`.
The full suite was not run here.

## Same mistake elsewhere

Other Gaussian REML routes, one simulated data set each: reported mean SEs against the GLS-only value.

| Route | Result |
|---|---|
| `(1 \| g)`, `(0 + x \| g)` | equal to the inverse Hessian of a dense `R` to 1e-15: joint |
| `(1 + x \| g)` | equal to the inverse Hessian of the stored restricted objective: joint |
| residual-only bivariate (`_fit_bivariate_residual_reml`) | code already adds `G Vphi G'`: joint |
| fixed effects with `sigma ~ x` | above the GLS-only value by 4%; joint (the documented earlier fix) |
| `relmat(1 \| g)`, `animal(1 \| g)`, `(1 \| g) + (1 \| g2)`, `phylo(1 + x \| sp)` | above the GLS-only value by 0.1% to 1%, so not GLS-only. These fits store the ML objective, so the probe could not confirm the exact joint value; not compared with drmTMB here |

No other route reports the GLS-only block. The EM variant is ML only and already joint (#1224).

## Not done

- On `ape::carnivora` the two variance-parameter SEs are 0.16% and 0.37% below drmTMB's, as before this
  change. `Vvv` is a second difference of the sparse restricted objective; the ML arm differences an exact
  score and is at 1e-6. PR #1091 also carried an exact REML score that would close this. It was not part of
  the decision and is left out. It limits the mean SEs on that data set to 0.07%.
- drmTMB's own `confint()` returns `NA` (`wald_unavailable`) for the mean coefficients of a REML fit.
  DRModels gives Wald intervals from the joint SE. Not changed.

## What drmTMB must change afterwards

Line numbers are for drmTMB `main` at `508e262b` (read 23 December 2026). No drmTMB file was edited and no
drmTMB test was run with the new Julia build. Items 1 to 3 concern the phylo-mean route changed here. Items 4
to 6 concern the fixed-effect location-scale route (`y ~ x, sigma ~ z`), which DRModels fixed earlier.

Phylo-mean route:

1. `tests/testthat/test-julia-reml-phylo-mean.R` lines 163 to 184: the comment "DRM.jl reports the canonical
   REML fixed-effect covariance", the hand-built GLS oracle and its 1e-5 assertion (line 183, which now fails;
   the gap on `mu_x` is 1.5e-3 on that fixture), and the cross-engine bound of 2.5e-3 (line 184). Replace with
   a cross-engine bound near 1e-4 on every coefficient.
2. The statement that DRM.jl reports the canonical GLS covariance:
   - `tools/write-reml-route-table.R` lines 76 and 77 (the SE ratios and "ONE documented convention
     difference remains") and lines 395 to 400 (the bullet "SE convention under REML on the phylo-mean cell",
     ending "Documented, not reconciled");
   - the generated `docs/design/261-reml-by-route.md` lines 97, 98 and 362 to 367;
   - `NEWS.md` lines 2941 to 2950.
3. `tools/write-parity-matrix.R` line 445 names the "REML mean-block" convention as a reason for not comparing
   cells; drop that reason.

Fixed-effect location-scale route (the gap of 3.086e-3, "documented, not fixed"):

4. `tools/write-reml-route-table.R` lines 62 and 63; `docs/design/261-reml-by-route.md` lines 79 and 80.
5. `tools/write-parity-matrix.R` lines 827 and 828 ("settle which covariance engine = \"julia\" reports");
   the generated `docs/design/parity-matrix.md` line 112.
6. `R/julia-bridge.R` lines 543 and 582, and in line 544 the sentence that `sigma ~ 1` leaves no
   variance-parameter uncertainty to propagate (not true in general: on the phylo-mean route it does);
   the matching rows in `inst/extdata/julia-capabilities.tsv` lines 37 and 38 and
   `docs/dev-log/dashboard/julia-capabilities.tsv` lines 37 and 38;
   `tests/testthat/test-julia-reml-uncited.R` lines 117 to 131, which expect the mean-block gap to be above
   1e-3 (line 129) and so should fail against a DRModels with the earlier fix (not run here);
   `NEWS.md` lines 2663 to 2668.

Both routes:

7. Open PR drmTMB #1642 ("Label REML mean-block SE convention per engine"): its `se_convention` label
   `"canonical GLS"` for `engine = "julia"`, `drm_reml_se_convention()` and its note in `R/methods.R`,
   the printed label, `tests/testthat/test-reml-se-convention.R`, its NEWS entry, and its removal of the
   mean-block comparison from `test-julia-reml-phylo-mean.R`, `test-julia-reml-uncited.R` and
   `test-julia-reml-biv-residual.R`. It rests on the 11 October choice that neither engine changes, which
   the joint choice replaces. Both engines now report the same thing, so the label has nothing to tell apart;
   the PR should be closed or reduced to restoring tight cross-engine SE tests.
8. The minimum DRModels version pinned for the cross-engine REML tests must move to a version with this change.

The dated receipts under `docs/dev-log/evidence/julia-r-parity/` (`reml/reml-phylo-mean-receipt.md`,
`reml-uncited/receipt.md`) record the old measurements; add a note that they are superseded, do not rewrite them.
