## 1. Goal

Find out what a user gets from the two emmeans methods registered for a
staged pair in [#2120](https://github.com/itchyshin/DRModels.jl/issues/2120).

## 2. Implemented

The parity ledger now prints both registrations separately from the export
counts. It reports the measured refusals at the tested R revision only.
The tutorial shows how to get a predicted probability from a fitted margin.

## 3a. Decisions and Rejected Alternatives

I treated the request as permission to record the evidence. Accepting an API
difference is a separate decision. Adding Julia methods just to throw the
same error would suggest that Julia supports an emmeans interface.

## 4. Files Touched

- `tools/parity_ledger.py` and `tools/tests/test_parity_ledger.py`
- `test/fixtures/w78_staged_emmeans/` with `generate.R`, `data.tsv`, `margins.tsv` and `reference.tsv`
- `test/test_w78_staged_emmeans.jl`
- `docs/src/tutorials/bivariate-nongaussian.md`
- `docs/dev-log/check-log.d/2026-12-29-w78-staged-emmeans.md`
- `docs/dev-log/after-task/2026-12-29-w78-staged-emmeans.md`

## 5. Checks Run

With drmTMB 0.9.0 at `99bb72f653ab9517475752b94b8da2b4022c4bb3` and
emmeans 2.0.5, `Rscript --vanilla test/fixtures/w78_staged_emmeans/generate.R`
reproduced all three tables byte for byte. Both public generics dispatched
to drmTMB and gave the same error on all seven fits.

Julia 1.13.5 passed 133 checks in `test/test_w78_staged_emmeans.jl`, 314
in five related test files and 28 for test registration, package loading
and Aqua. The staged tutorial ran and returned probabilities of 0.296,
0.403 and 0.520. The six tests in `python3 -B -m unittest tools/tests/test_parity_ledger.py` passed.

Across ten comparisons, the largest absolute differences were 6.27e-8 or
less on the link scale, 4.77e-8 or less for the latent correlation and
5.12e-11 or less for the log likelihood. The tests allow 1e-6 for each.

## 6. Tests of the Tests

The three new ledger tests failed before implementation. Removing a
registration from the pinned test input raised an error. Adding 0.01 to
the reference correlation in memory failed all ten correlation checks.

## 7a. Issue Ledger

Refs #2120. The evidence is recorded here. The separate API inventory
still needs a decision on whether to accept the two omissions.

## 8. Consistency Audit

The ledger output outside the new section matched the prior output byte
for byte at both `99bb72f65` and `a16ca1732`. The second revision reports
unverified behaviour. An independent review found no issue with this scope.

## 9. What Did Not Go Smoothly

The first check of the deliberate failures used the wrong Julia exception
field names. After correction it counted ten failures and zero errors.

## 10. Known Residuals

This branch has no `predict(::PairAssociation)` method. The example uses
`association(assoc).eta` for the correlation and `predict(m2, newrows)` for
the response probability. The full package suite was outside this run.

## 11. Team Learning

Memory receipt: the parity scorecard's guidance on generated R outputs
applies here. Checking a method by name alone misses a broken registration.
Call the exported generic on a real fit as well.

Golden Set: no retrieval benchmark changed.

## 12. Cross-Product Coverage

Julia and R each fitted the five constant pair types on 144 observations.
Julia checked both margin orders, the bounded link and 15 predictions from
individual margins. R also checked both refusals on a varying association
and an unresolved boundary. This does NOT cover Julia inference for those
two cases, joint bivariate fits or estimated marginal means.
