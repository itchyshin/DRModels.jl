# After task: parity pin for scorecard row ft_confint_bootstrap

Refs #1689 (scorecard), `docs/dev-log/parity-scorecard/DECISIONS.md` D2 on branch `claude/parity-scorecard-1202`.

## Goal

The scorecard row `ft_confint_bootstrap` is FAIL. Codex's verdict (c) attributes it to the percentile convention: drmTMB takes Hyndman-Fan type 8 quantiles, DRModels.jl the `Statistics.quantile` default (type 7). D2 records type 8 for Julia only as a recommendation, "after a package-wide review of bootstrap callers", and lists it under "needs Shinichi". The convention is therefore not decided, so no default changed.

## Changes

- `test/test_parity_1205_confint_bootstrap.jl`: feeds drmTMB's own 40 replicate estimates on the scorecard `main` data through Julia's percentile path (`_bootstrap_summary_rows`). It checks that Julia's endpoints are exactly type 7 and that type 8 on the same draws reproduces drmTMB's endpoints within the scorecard rule `|a - b| <= 1e-6 + 1e-4 max(|a|, |b|)`. Julia default vs drmTMB is `@test_broken` with the D2 reference.
- `test/fixtures/parity_1205_confint_bootstrap/`: data, drmTMB draws and endpoints, the generator script and a `PROVENANCE` note. Generated numbers only.
- No `src/` change and no new argument: adding a percentile-type keyword would touch every `bootstrap_ci` / `bootstrap_summary` / `bootstrap_result` method, which is a public-API question for the maintainer.

## Evidence

- Type 8 on drmTMB's draws vs drmTMB endpoints: max relative difference 2.0e-15 (10 endpoints).
- Julia type 7 on the same draws vs drmTMB endpoints: max relative difference 0.575 (`mu:fb` lower).
- The harness re-score of the row (branch head `45c69da2d`, this VM) reproduces FAIL, `val:lo[3]`, 0.609.
- Scratch measurement, not committed: type 8 applied to Julia's own seed-1 draws would bring the row's worst endpoint to 0.365 relative, under its `approx:0.5` tolerance.

## Remaining gate

Shinichi's decision on the bootstrap percentile convention (DECISIONS proposal in the PR body). If type 8 is adopted, the `@test_broken` turns into an unexpected pass and should become `@test`.

## Update, 23 Dec 2026

Type 8 was adopted in #1822, so the gate above is closed. The test now requires Julia's endpoints on drmTMB's draws to match drmTMB's, and no longer uses `@test_broken`. See `docs/dev-log/parity-scorecard/DECISIONS.md` D24.
