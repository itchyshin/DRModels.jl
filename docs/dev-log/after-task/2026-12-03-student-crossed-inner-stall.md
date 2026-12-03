## 1. Goal

Reproduce the parity-scorecard row `re_student_crossed` (Student-t, `y ~ x + f + (1 | g) + (1 | h)`, `sigma ~ 1`, `nu ~ 1`) and repair it if the NaN log-likelihood is an engine defect. The scorecard lives on `claude/parity-scorecard-1202` (draft PR #1689) and was read with `git show` only.

## 2. Implemented

The crossed Student Laplace inner Newton now treats a positive-definite observed Hessian whose gradient is already under the existing line-search floor (`1e-6 * (1 + n)`, #827) as a found mode. Previously the step norm stalled just above `tol * (1 + ||b||)` while the line search kept accepting ~1 ulp moves, the 100-iteration cap returned failure, and the outer objective was the fail-closed sentinel `1e18`. `loglik` then reported NaN and `converged` was false, with the coefficient vector still at the start.

The Laplace formula, the observed Hessian in the Laplace term, and the default `marginal = :LA` are unchanged.

## 3a. Decisions and Rejected Alternatives

Accept the mode on the existing gradient floor only when the observed Hessian is positive definite. An indefinite point with a small gradient is a saddle; the expected-information direction still has to walk away from it. Loosening the step tolerance, replacing the observed Hessian with the expected Hessian, or changing the marginal tag would either paper over the stall or change the estimand. Neither was done.

Open issues #937, #969, and #1073, and open PRs #1208 and #1464, are the Gaussian-limit / boundary / NB2-crossed SE lanes. They do not cover this NaN. Held issues and `src/skewnormal.jl` were not touched.

Assumptions made without asking: the scorecard's recorded drmTMB logLik is the parity target. R 4.3.3 regenerated `gen_data.R` with `set.seed(20261203)`; the Julia fit matched that recorded logLik to `1e-11`, so the regenerated rows are the scorecard rows. drmTMB itself was not reinstalled.

## 4. Files Touched

- `src/student.jl`
- `test/test_student_crossed_re_nan.jl`
- `test/fixtures/student_crossed_re_nan/data.csv`
- `news/student-crossed-inner-stall.md`
- `docs/dev-log/check-log.d/2026-12-03-student-crossed-inner-stall.md`
- `docs/dev-log/after-task/2026-12-03-student-crossed-inner-stall.md`

## 5. Checks Run

Julia 1.11.9, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, local checkout developed into a temporary environment:

- `test/test_student_crossed_re_nan.jl`: 6/6 pass (34.9s).
- `test/test_student_725.jl`: #725 9 + 4 + 1 pass, #827 3 + 3 + 2 pass. The existing singular-Hessian warnings on the boundary cases are unchanged.

## 6. Tests of the Tests

Before the inner-mode change, the same regenerated data returned `loglik = NaN`, `converged = false`, and the start vector (`ν` coefficient `log(10)`, both log SDs equal to the initial log σ). After the change, `loglik = -406.76195342255147` against the scorecard value `-406.76195342254`.

## 7a. Issue Ledger

#1690 is the open issue for this crossed-Student NaN (filed from the scorecard row on #1689). This PR is `refs #1690`. It does not close #1690 or #1689.

## 8. Rose

Claim: the scorecard NaN was the inner Newton failing closed on an already-found mode, and the repaired fit matches drmTMB's recorded log-likelihood without changing the marginal or the Laplace estimand. Evidence: the pre-change fit on the regenerated scorecard data was NaN at the start vector; the post-change fit matches the recorded logLik to `1e-11` with `marginal === :LA` and `converged = true`. No drmTMB source was vendored. The #725/#827 pins were re-run and not loosened.
