## 1. Goal

Match the `drm_phylo_penalty` constructor in drmTMB main at `58d51ecda` from DRModels.jl main at `d924c6710`.

## 2. Implemented

Julia now fills unnamed arguments in R order after matching the names. Both call forms reject Boolean scales. The returned `PhyloPenalty` still stores the same four fields.

## 3a. Decisions and Rejected Alternatives

A fixed positional wrapper would bind the second argument to an already named parameter in `drm_phylo_penalty(0.4, 0.75; sd_alpha = 0.025)`. R assigns it to `cor_sd`. The wrapper fills one free slot at a time and leaves validation to the keyword method.

I used a relative tolerance of `1e-14` for rates to allow rounding in the logarithm. The supplied fields must match exactly after conversion to Julia doubles. R's `NULL` maps to `nothing`.

## 4. Files Touched

- `src/phylo_penalty.jl`
- `test/test_2138_drm_phylo_penalty.jl`
- `news/2138-drm-phylo-penalty.md`
- `docs/dev-log/check-log.d/2027-01-01-drm-phylo-penalty.md`
- `docs/dev-log/after-task/2027-01-01-drm-phylo-penalty.md`
- `PRBODY.md` stays outside the commit.

## 5. Checks Run

On one Totoro core, `pkgload::load_all(".")` loaded a fresh checkout of drmTMB. The default rate was 2.9957322735539909. With `sd_u = 0.4` and `sd_alpha = 0.025`, R returned 9.2221986352848404 with and without a correlation scale.

With `JULIA_NUM_THREADS=1 julia --project=.` on Julia 1.13.5, all 175 checks passed across the new constructor test (81), `test_w14_phylo_penalty_tiny_scale.jl` (21) and `test_phylo_penalty.jl` (73).

## 6. Tests of the Tests

Before the change, the test reported 29 failures and one error. Julia accepted `true` for either scale and had no method for `drm_phylo_penalty(0.4)`.

## 7a. Issue Ledger

Refs #2138. Open PR #1935 overlaps on positional arguments. Its sweep changes are separate.

## 8. Consistency Audit

The sweep calls the keyword method. The rate formula, default values and fitting code are unchanged. Julia inferred `PhyloPenalty` for one and three positional arguments and for a mixed call.

## 9. What Did Not Go Smoothly

The first R session could not find pkgload under `--vanilla`. Setting `R_LIBS` to the Totoro user library fixed it. Both temporary clones were removed.

## 10. Known Residuals

A positive threshold of `1e-320` yields an infinite rate in R and Julia. This checks the returned value only. No model was fitted at that threshold.

## 11. Team Learning

Memory receipt: The 27 December phylogenetic penalty note described a separate rule that was absent from Julia main. The branch check caught that difference. No project loading manifest was available.

Golden Set: No memory regression was in scope. A mixed call with a named middle argument exposed the difference between R matching and a fixed positional wrapper.

## 12. Cross-Product Coverage

The comparison covers constructor fields, rates and input checks. It does NOT cover R partial name matching, fitted-model parity or the sweep API.
