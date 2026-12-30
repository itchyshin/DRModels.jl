# A line search without a bracket is a failed fit, not a crash

## 1. Goal
Stop `ArgumentError: Minimizer not bracketed` from ending a two-response fit.

## 2. Implemented
`_GuardedMoreThuente` wraps the MoreThuente line search and turns that one error into a `LineSearchException`, which
Optim handles. The search then stops at its last accepted point and the fit is reported as not converged. All nine
MoreThuente searches in `src/` use it. `test_aireml.jl` now compares the older two-response search with the default only
where both reach the same optimum.

## 3a. Decisions and Rejected Alternatives
- A `try` around each `Optim.optimize` call was rejected: it loses the iterate, and nine places would need the same code.
- Only the exact message is caught. Any other `ArgumentError` is passed on.

## 4. Files Touched
`src/optim_minimum_guard.jl` (the wrapper), `src/reml_q2.jl`, `src/coevolution_q.jl`, `src/fisherz_q4.jl`,
`src/fit_q4_sparse_tmb.jl`, new `test/test_line_search_guard.jl`, `test/test_aireml.jl`, `news/line-search-crash.md`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-line-search-crash.md`.

## 6. Tests of the Tests
The new test first shows that the plain search crashes on the same objective. It then checks the end point, the
convergence flag, that other errors pass through, and that a normal search gives the identical result.

## 7a. Issue Ledger
No issue existed. The GitHub run of #2103 on main at 8928f7ed5 found the crash in shard 2.

## 8. Consistency Audit
480 two-response data sets with units of 1e-3 and 1e3 were fitted on Totoro with both REML searches, on main at 8928f7ed5
and at 0c31f2a25. None crashed, so the crash is rare and depends on the machine. The default search was never below the
older one. The older search stopped at a worse point, labelled `boundary`, in 203. For one response, `algorithm = :em`
and the default agree on 360 `phylo(1 | g)` data sets.

## 9. What Did Not Go Smoothly
#2028 landed while #2103 was being tested, so its improvement to the older search met an outdated test on main.

## 10. Known Residuals
The crash was not reproduced outside GitHub. With responses in very different units, `algorithm = :lbfgs` often stops
at a worse point than the default.

## 11. Team Learning
Retest after a large merge into main, even when Git reports no conflict.

## 12. Cross-Product Coverage
Covers: the wrapper with L-BFGS and BFGS.
It does NOT cover: a model fit that triggers the error.
