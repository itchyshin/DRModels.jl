# AI-REML and a one-off decomposition for Gaussian REML

## 1. Goal
Reach the present REML optimum faster for Gaussian models with one structured effect (issue 2065), without
changing the criterion, the estimates or the default. Refs #2065; the issue stays open.

## 2. Implemented
- One response with `relmat`, `animal` or `spatial`: one eigendecomposition of the relatedness matrix, then
  a search over a single ratio of SDs.
- Two responses that share a `phylo`, `relmat`, `animal` or `spatial` effect: an average-information
  (AI-REML) loop with four starts, and a check for a false maximum where a group SD is 0.
- Both need `sigma ~ 1`. Both are an internal switch, off by default. The present L-BFGS engine takes over
  if a new engine fails or does not converge, and the switch records which engine supplied the fit.

## 3a. Decisions and Rejected Alternatives
- The present engine stays as the default and as the fallback. No public option is added here: whether to
  offer one, and for which models, is a separate decision.
- AI-REML was tried for one response and dropped: after the decomposition it added almost nothing.
- L-BFGS with the exact score was tried for two responses and dropped: its search took 5 to 7 times as long.
- `(1 | g)` and one-response `phylo` are left alone: the present fits are already quick.
- Standard errors use the present code. For two responses that is ML curvature by finite differences.
- Assumptions made without asking: none that change results.

## 4. Files Touched
- New: `src/aireml.jl`, `test/test_aireml.jl`, `test/fixtures/aireml_drmtmb/`,
  `docs/src/developer-notes/aireml-gaussian.md`, `news/2065-aireml.md`, `bench/aireml_*`,
  `bench/out/aireml/`, this report and its check-log row.
- Changed: `src/gaussian_structured.jl` and `src/gaussian_bivariate.jl` (the hooks), `src/DRModels.jl`
  (one include), `docs/src/developer-notes/source-map.md` (one row).

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-28-aireml-gaussian.md`.

## 6. Tests of the Tests
Twelve deliberate breaks of the new code were each caught by `test/test_aireml.jl`: eight before the
review, four for the fixes made after it. The score and matrix tests also reject a wrong sign and a wrong
projection.

## 7a. Issue Ledger
- #2065: first two rows of its table done, as an internal switch. Open.
- #2025 (every two-response REML fit is reported as not converged by `convergence_status`): seen, unchanged.

## 8. Consistency Audit
A fresh reviewer tried to break the engines and found nine problems. Seven were fixed. The other two are the
first and second items of section 10. ML and default REML results on a saved set of fits are bit-identical
to those from before the change.

## 9. What Did Not Go Smoothly
- The first two-response loop could stop at a zero group SD that was not a maximum and call itself converged.
  Ordinary data did not show it; small random designs did.
- One early comparison ran drmTMB 0.7.0 in place of 0.9.0. The script now checks the version.
- Bit-identity holds only at one BLAS thread. The check now pins it.

## 10. Known Residuals
- Two responses, residual correlation at the edge (+-0.9999994), 6 to 13 rows: up to 3e-5 lower in
  log-likelihood than the present engine.
- One response: two peaks closer than one step of the scan can be missed (one of 5790 random designs).
- No small set of starts always finds the highest peak. In 1420 small random two-response designs the new
  engine was called converged below the best known value in 12, the present engine in 114. It was below
  the present engine in 3: twice by at most 3e-5, once by 0.006 (a second peak, 10 rows).
- Two-response standard errors were not compared with drmTMB.
- The timing table was measured before the review fixes. Five spot timings afterwards were within 6% of
  the values just before them.

## 11. Team Learning
A search on log-Cholesky parameters needs a separate test at a singular covariance: the score there is
zero whether or not the point is a maximum. Test it with small random designs.

## 12. Cross-Product Coverage
Covers: `drm(...; method = :REML)`, Gaussian, `sigma ~ 1`, one structured intercept, one or two responses,
as listed in section 2. Weights, offsets and missing responses were tried by hand in the review and gave
the same answers as the present engine; no test in the suite pins them with the switch on.

It does NOT cover: ML; predictors or random effects on `sigma`; slopes; a second random effect; `meta_V`;
one-response `phylo`; ordinary `(1 | g)`; q = 4; non-Gaussian families; the R bridge. Not tested with the
switch on: `bootstrap` and `update`.

Memory receipt: the rules that shaped this work were drmTMB design notes 178, 179 and 261 (never call the
q = 4 route AI-REML), decision D-342 (two-response REML standard errors use ML curvature; still open), and
the rule against copying drmTMB source. Golden Set: not run.
