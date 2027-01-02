## 1. Goal

Check `drm_prior_sd_gamma` on DRModels.jl 5c09e96f7 against drmTMB ef0331db2.

## 2. Implemented

The constructor accepts the five arguments in R order. Callers can name trailing
arguments and keep the Julia defaults. A Boolean rate now raises an error.

## 3a. Decisions and Rejected Alternatives

R rejected `drm_prior_sd_gamma("site", 2.5, 1.7)`. The first position is
`dpar`, so the group-only shorthand proposed in #1933 stays out of this change.
I chose a noninteger shape and unequal rate to expose a swap of those arguments.

## 4. Files Touched

- `src/fixed_priors.jl`
- `test/test_drm_prior_sd_gamma_parity.jl`
- `news/2138-drm-prior-sd-gamma.md`
- `docs/dev-log/check-log.d/2026-12-31-drm-prior-sd-gamma.md`
- `docs/dev-log/after-task/2026-12-31-drm-prior-sd-gamma.md`
- `PRBODY.md` (local only)

## 5. Checks Run

On one Totoro core, `pkgload::load_all()` loaded a fresh clone of drmTMB main.
The Gaussian fit converged with site SD 0.9055208603 and negative log prior
0.6463651522. The data log likelihood was -8.3770152748 and the penalized
objective was 9.0233804270. The temporary clone was removed.

Julia 1.13.5 ran with `JULIA_NUM_THREADS=1` and `--project=. -O1`.
All 305 checks passed across three files in `test/`.

- `test_drm_prior_sd_gamma_parity.jl` (22)
- `test_ranef_sd_refusals_extra.jl` (69)
- `test_ranef_sd_gamma_priors.jl` (214)

On 1 January 2027, merging `origin/main` (`d924c6710`) into #2204 needed no
conflict resolution. All 305 checks passed again. The parity file then passed
23 checks, including a new one for the news example with `"mu"` and named
shape and rate. On one Totoro core, drmTMB `58d51ecda` reproduced all four
fitted parameters and the four values above without any change in tolerance.

## 6. Tests of the Tests

Before the change, each positional call raised a method error and Julia
accepted `rate=true`. R rejected that rate.

## 7a. Issue Ledger

Refs #2138. PR #1933 also changes this constructor.

## 8. Consistency Audit

The prior table and bridge use keywords. The examples in `docs/src/priors.md`
still use shape and rate. No change to the density or optimizer was needed.

## 9. What Did Not Go Smoothly

The first clean R session missed pkgload. Setting the library path explicitly
made the installed packages available.

The news script expects `## Development`, but main uses `## Unreleased`.
The dry run included the fragment once when I changed only that heading in
a temporary copy of the changelog.

## 10. Known Residuals

Reconcile the overlapping positional methods if #1933 also lands.

## 11. Team Learning

Memory receipt: The DRM.jl routing note prompted a check of both main branches.
The live constructor supplied the argument order.

Golden Set: No hub regression in scope.

## 12. Cross-Product Coverage

Covers: One ordinary Gaussian model with a Gamma prior on the site intercept SD.

Does NOT cover: Other constructors, the full package suite or the rest of #2138.
