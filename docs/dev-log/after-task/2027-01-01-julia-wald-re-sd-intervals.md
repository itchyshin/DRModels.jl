# After-task: Gaussian `(1 | g)` ML/REML and `(1 + x | g)` ML Wald RE SD interval receipts

## Task goal

Combine the `gaussian_random_intercept_mu`, `gaussian_reml_random_intercept_mu`, and `gaussian_random_slope_mu` interval cells from local commits `d1a3b4469` and `73c857d55` into `tools/parity_intervals.R`, rerun all three cells on Totoro against local `drmTMB` branch `antigravity/julia-wald-re-sd-0101`, and append the 9 measured rows with `drmtmb_code_hash` to `docs/dev-log/evidence/parity-intervals.tsv` (Refs itchyshin/drmTMB#544, Refs itchyshin/drmTMB#1142).

## Files created or changed

- `tools/parity_intervals.R`: added `gaussian_random_slope_mu`, `gaussian_random_intercept_mu`, and `gaussian_reml_random_intercept_mu`, optional `reml = TRUE` dispatch, and the `#473` `drmtmb_code_hash()` stamp.
- `docs/dev-log/evidence/parity-intervals.tsv`: appended 9 measured rows stamped with `drmtmb_version = 0.9.0` and `drmtmb_code_hash = dcd889aab9cd8c433d67c87c56767c7d872f2e343f17bc9aef999d4ed23b980c`.
- `news/julia-wald-re-sd-intervals.md`: single-bullet news fragment (`NEWS.md` untouched).
- `docs/dev-log/check-log.d/2027-01-01-julia-wald-re-sd-intervals.md`: per-slice check-log shard.

## Measured results (Totoro, 1 core, Julia 1.10.12, 96 s)

| Cell | Method | Status | Shared params | `only_tmb` / `only_julia` | `max_abs_diff` | `max_rel_diff` | `width_ratio` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gaussian_random_slope_mu` | wald | `INTERVAL_PASS` | 7 | 0 / 0 | `9.72e-08` | `2.35e-07` | `1.00000033` |
| `gaussian_random_slope_mu` | profile | `INTERVAL_PASS` | 1 | 0 / 0 | `2.75e-08` | `4.79e-08` | `1.00000006` |
| `gaussian_random_slope_mu` | bootstrap | `INTERVAL_MISMATCH` | 1 | 0 / 0 | `1.43e-01` | `2.24e-01` | `1.492` |
| `gaussian_random_intercept_mu` | wald | `INTERVAL_PASS` | 5 | 0 / 0 | `3.98e-08` | `1.33e-07` | `1.00000033` |
| `gaussian_random_intercept_mu` | profile | `INTERVAL_PASS` | 1 | 0 / 0 | `1.51e-11` | `1.73e-11` | `1.00000000` |
| `gaussian_random_intercept_mu` | bootstrap | `INTERVAL_MISMATCH` | 1 | 0 / 0 | `3.64e-02` | `4.14e-02` | `1.261` |
| `gaussian_reml_random_intercept_mu` | wald | `INTERVAL_PASS` | 5 | 0 / 0 | `4.78e-08` | `6.54e-08` | `1.00000033` |
| `gaussian_reml_random_intercept_mu` | profile | `UNSUPPORTED_TMB` | NA | NA / NA | NA | NA | NA |
| `gaussian_reml_random_intercept_mu` | bootstrap | `INTERVAL_MISMATCH` | 1 | 0 / 0 | `1.43e-02` | `1.74e-02` | `1.213` |

## Scope and limitations

- On `gaussian_reml_random_intercept_mu`, native TMB REML marks `fixef:mu:(Intercept)` and `fixef:mu:x` as `NA` (`wald_unavailable`) while Julia returns finite Wald intervals on all 5 parameters; the `max_rel_diff = 6.54e-08` compares the 3 shared finite targets (`fixef:sigma:(Intercept)`, `sigma`, and `sd:mu:(1 | g)`). Native TMB REML also refuses `fixef:mu:x` profile (`missing_tmb_parameter`), so profile records `UNSUPPORTED_TMB`.
- All three bootstrap rows use independent RNG streams across engines, so the deterministic `tol_rel = 1e-3` driver classifies them as `INTERVAL_MISMATCH` even though the intervals overlap (same convention as all existing rows in `parity-intervals.tsv`).
- Single draw per cell; no interval coverage claim. Local commit only; not pushed until push go.
