# Wave 77: Gaussian phylogenetic REML with varying residual scale

## 1. Goal

Qualify the model in [#2121](https://github.com/itchyshin/DRModels.jl/issues/2121) and find a public Julia formula for the same restricted likelihood.

## 2. Implemented

The phylogenetic tutorial now shows `sd(species, phylogenetic) ~ 1` alongside a residual SD predictor. The extra formula names the single phylogenetic SD already implied by the random intercept. On the 96-row issue fixture, the dense and sparse Julia fits and pinned drmTMB give a restricted log likelihood of −11.70815595. The Julia test also checks both mean coefficients, both residual-scale coefficients and the phylogenetic SD.

## 3a. Decisions and Rejected Alternatives

Used an ultrametric tree and verified the constant phylogenetic SD on the tip correlation scale. The bare fit needs a change to `src/gaussian_core.jl`, which Wave 77 reserves. The qualification uses the explicit SD formula and exercises both existing REML routes. The R fixture includes ordinary varying-scale ML and constant-scale REML controls.

## 4. Files Touched

- `docs/src/tutorials/phylogenetic-models.md` adds the worked example.
- `test/test_w77_phylo_varying_reml.jl` exercises the Julia fits and computes an independent restricted likelihood.
- `test/fixtures/w77_phylo_varying_reml/generate.R` and `reference.tsv` replay and record the R comparison.
- This report and `docs/dev-log/check-log.d/2026-12-29-w77-phylo-varying-reml.md` record the scope and checks.
- `/tmp/codex-w77/logs/prbody-DRModels.jl.md` contains the five-line summary.

## 5. Checks Run

Built drmTMB from clean checkouts of `99bb72f653ab9517475752b94b8da2b4022c4bb3` on macOS and Totoro. The recorded fit and objective numbers differed by at most 4e-15 across the two builds. Each host reproduced its own fixture byte for byte. The 36 focused and 63 neighboring Julia assertions passed with bounds checking and one BLAS thread. The tutorial example ran and returned a converged REML fit. Test discovery included the new file.

## 6. Tests of the Tests

The R generator refused the different installed drmTMB build of the same package version before creating a fixture. Replacing the tree correlation with independent groups in a scratch copy failed both error-contrast checks. It raised the negative log likelihood at the fitted point by 0.33979. Moving the log residual-scale slope by 0.2 gives a negative log likelihood of 13.31280847 at the shared parameters.

## 7a. Issue Ledger

Refs #2121. The explicit constant-SD formula is qualified for the checked model. The plain Julia formula is still refused by its REML entry gate.

## 8. Consistency Audit

Checked that the pinned R restricts only the mean fixed effects for this model. The independent calculation uses the Gaussian density of orthonormal error contrasts plus half the log determinant of the mean design Gram matrix. The sparse run permutes the rows to exercise species matching by name. The tutorial reports the SD on the same tip correlation scale used by the test.

## 9. What Did Not Go Smoothly

The shared SSH connection temporarily refused further sessions during the Totoro build. A clean local build provided a second comparator. Source pins and numerical agreement were checked separately from the platform-specific namespace fingerprints.

## 10. Known Residuals

Direct admission in `src/gaussian_core.jl` requires an available source lane. A full package or Documenter build was outside the focused checks.

## 11. Team Learning

An intercept-only SD formula can expose an existing REML path for a constant phylogenetic SD. Compare the restricted objective at a displaced scale coefficient so a matching optimum alone cannot hide a wrong restriction.

Memory receipt: The `DRM.jl` routing manifest, the project handover and the completion-claims guard shaped the checks and scope.

Golden Set: Reviewed the completion-overclaim case and limited the claim to the checked formula.

## 12. Cross-Product Coverage

This check covers point fits, log likelihoods and one objective evaluation at a shared displaced parameter point for a complete-response Gaussian model with one phylogenetic location intercept. It does NOT cover other covariance providers, scale random effects, response omissions, predictions on new tips, uncertainty intervals or coverage.
