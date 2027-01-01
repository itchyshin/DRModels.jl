## 1. Goal

Document why Julia omits two `emmeans` methods for staged pair fits.

## 2. Implemented

The parity guide explains what each package does and points readers to
`association(fit)` for the conditional latent correlation. A test checks
both method names.

## 3a. Decisions and Rejected Alternatives

The accepted difference in #2120 leaves the Julia API unchanged. The test
allows methods for unrelated types, following the method checks in
`test_lrtest_statsmodels_shared.jl` and `test_makie_ext_stub.jl`.
No additional assumptions were needed.

## 4. Files Touched

- `docs/src/drmtmb-parity.md`
- `news/2120-pair-association-emmeans.md`
- `test/test_pair_association_emmeans.jl`
- `docs/dev-log/check-log.d/2027-01-01-pair-association-emmeans.md`
- `docs/dev-log/after-task/2027-01-01-pair-association-emmeans.md`
- `PRBODY.md` (local PR summary only)

## 5. Checks Run

`JULIA_NUM_THREADS=1 julia --startup-file=no --project=. test/test_pair_association_emmeans.jl`
passed both checks on Julia 1.13.5 against DRModels.jl base `d924c6710`.

## 6. Tests of the Tests

In an isolated Julia module, a dummy single-argument `recover_data` and
a variadic `emm_basis` each made the corresponding assertion fail.

## 7a. Issue Ledger

Refs #2120. The two entries on tracker #2138 concern R method registration.

## 8. Consistency Audit

Checked drmTMB main at `58d51ecda`. Both [registrations](https://github.com/itchyshin/drmTMB/blob/58d51ecda9ef5fab266a06c7428e5373f7ddaa1b/NAMESPACE#L39-L40)
point to [methods that raise the same error](https://github.com/itchyshin/drmTMB/blob/58d51ecda9ef5fab266a06c7428e5373f7ddaa1b/R/associate-pairs.R#L991-L1003).
In Julia, `src/associate_pairs.jl` defines `association(::PairAssociation)`.
The guide makes no claim about numerical agreement.

## 9. What Did Not Go Smoothly

The parity page has other pending edits. The new section avoids those passages.

## 10. Known Residuals

The R check used source inspection. No fits, full package suite or documentation build ran.

## 11. Team Learning

Memory receipt: The DRM.jl project notes and branch checks prompted a comparison
with both main branches. The staged association notes distinguish registration
from a usable estimate.

Golden Set: No estimator or numerical regression was in scope.

## 12. Cross-Product Coverage

The test covers `emm_basis` and `recover_data` with a first argument of type
`PairAssociation`. It does NOT cover other model types or R dispatch at runtime.
