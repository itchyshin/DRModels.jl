# Gaussian log-scale limits and repeatability, 1 January 2027

## 1. Goal
Check whether a Gaussian fit with custom log-scale limits can report repeatability. Refs #2138.

## 2. Implemented
`DRMControl` accepts `logsigma_clamp` and `logsigma_clamp_margin`. The likelihood limits the sum of the fixed and random effects on log σ. The group mode and Laplace curvature use the first and second derivatives of that same function.

## 3a. Decisions and Rejected Alternatives
I made the limits opt-in. Applying them to every Julia fit changed the likelihood in #747 and the convergence flag in #968. Supplying either keyword selects the R settings for the omitted value. Passing `nothing` as the band disables the limit.

## 4. Files Touched
The changes are in `src/control.jl`, `src/comparison.jl`, `src/gaussian_core.jl`, `src/gaussian_ranef.jl`, `src/rescale_response.jl` and `src/heritability.jl`. The new files are `test/test_gaussian_logsigma_clamp.jl`, `news/2138-gaussian-logsigma-clamp.md`, this report and `docs/dev-log/check-log.d/2027-01-01-gaussian-logsigma-clamp.md`. The four-line `PRBODY.md` stays outside the commit.

## 5. Checks Run
On Totoro, one core ran `pkgload::load_all()` on drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b. The 600 rows came from `test/fixtures/musigma_ranef_745/data.csv`. Local checks used `JULIA_NUM_THREADS=1 julia --project=.` and included the files listed in the check log.

## 6. Tests of the Tests
Before implementation the constructor rejected both keywords. The new test also differentiates the group density independently and checks both tails. The fitted intercept was −0.184, inside the band from −0.55 to 0.4, but some groups crossed each end. An intercept-only check would have returned a ratio.

## 7a. Issue Ledger
Refs #2138. The comparison covers fixed effects, a single mean random intercept and independent mean and scale intercepts on the same group.

## 8. Consistency Audit
With margin 0.8 the joint fit gave log likelihood −825.107507 for the narrow band. Both languages refused repeatability. With limits of −2 and 2, or no limit, the result was 0.20315036 with SE 0.04709217. The test also checks the interval endpoints. Only generated R values enter the test.

## 9. What Did Not Go Smoothly
Multiplying the response by 1,000 exposed a second fitting step. When limits affect the standardized optimum, drmTMB retries in the original units with a wider band. The regression test checks the resulting likelihood and both extremes of σ.

## 10. Known Residuals
Other fitters reject explicit limits. The full package suite was not run.

## 11. Team Learning
The fitted group scales decide whether the log-normal residual moment is usable. The fixed intercept alone cannot answer that question.

## 12. Cross-Product Coverage
The comparison covers univariate Gaussian maximum likelihood. It does NOT cover REML, scale-only random effects, correlated or crossed effects, structured effects, group SD formulas, bivariate models or bootstrap refits.
