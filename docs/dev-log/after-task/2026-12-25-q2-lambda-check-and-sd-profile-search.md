# Two-trait covariance check and `profile_sigma_a` search without absolute scales (refs #1785, #1786)

Both changes follow the maintainer's answers of 23 December 2026.

## What changed

- #1785, check: `_q2_lambda_admissible(Λ, D)` is a new two-argument method for the two-trait model. It needs the
  condition number of the correlation matrix below 1e12 and each trait variance above 1e-12 times the residual variance of
  that trait. REML, the matrix form of the ML marginal, the ML `converged` flag and the `status` of both ML fitters use it.
- #1785, unchanged: the one-argument method (raw condition number of `Λ`) still gates the four-trait flags.
- #1785, accuracy: the new check admits states where one trait variance is very large relative to its residual variance.
  The Schur complement `S = H_bb - H_ub' inv(H_uu) H_ub` lost digits there, so it did not agree with a dense
  REML calculation, which was a condition of the answer. `S` is now the residual sum of squares of the same least-squares problem.
- #1785, trait order: with correlated traits, whitening with the lower factor of `Λ` loses digits when trait 2 has the larger variance.
  `_q2_whitening_root` then rotates the factor to an upper triangular one. The ML marginal and the REML profile step both use it.
- #1786: `profile_sigma_a` searches both limits on log(SD) (`_q4_profile_limits`). The floors 1e-4 and 1e-8, the width 1e-3 and
  the 0.05 in the first upper step are gone. The search stops at a width of 0.001 relative to the SD,
  or when the deviance is within 0.01 of the threshold. `lower = 0` needs a solved point at 0.001 times the SD, still under the threshold. If it cannot be solved, `lower` is `NaN`. An upper limit that is not found stays `Inf`.

## Evidence

Totoro, one thread. Comparisons on Julia 1.13.1.

Dense REML and ML in 512-bit arithmetic, tree and relmat. Largest error in log-likelihood units over 144 states (ratios of trait to
residual variance from 1e-11 to 1e16, trait correlation 0, 0.9 or -0.98, residual correlation 0.3). The first version of this change
whitened with the lower factor of `Λ` only, and its test had trait 1 as the larger one in every pair:

| Larger trait | trait correlation | first version | this change |
|---|---|---:|---:|
| trait 1 | any | 7e-14 | 7e-14 |
| trait 2 | 0 | 7e-14 | 7e-14 |
| trait 2, ratio up to 1e10 | 0.9, -0.98 | 2.5e-6 | 7e-14 |
| trait 2, ratio 1e12 | 0.9, -0.98 | 2e-4 | 7e-14 |
| trait 2, ratio 1e14 | 0.9, -0.98 | 2e-2 | 7e-14 |
| trait 2, ratio 1e16 | 0.9, -0.98 | 0.7, or `-Inf` | 7e-14 |

`main` refuses all of these states except the ratio (1e10, 1).

Where the agreement ends, from 1760 further admitted states (both trait orders, equal and unequal residual variances):

| Residual correlation | trait correlation up to 0.98 | 1 - 1e-7 | 1 - 1e-11 |
|---|---:|---:|---:|
| 0.3 or -0.9 | 1e-13 | 2.5e-9 | 2.5e-5 |
| 0.99 | 6e-12 | 2e-9 | 2e-4 |
| 0.99999 | 5e-6 | 1e-5 | 0.5 |

These are the REML errors. The ML errors stay below 1e-11 for residual correlations up to 0.99 and near 1e-5 at 0.99999. Of 1500 random
admitted states, 4 have a REML error above 0.001, the largest 0.7. All 4 have a residual correlation of 0.99999, a trait correlation
within 1e-10 of 1 or -1, and variance ratios above 1e10. The first version had 49 such states, some with `-Inf`.

300 simulated data sets, each fitted by ML and REML on both versions (tree and relmat; no, one or two structured signals):

| | `main` | this change |
|---|---:|---:|
| REML `converged`, traits in equal units | 150 of 150 | 149 of 150 |
| REML `converged`, units 1e3 and 1e-3 | 0 of 150 | 143 of 150 |
| ML `converged`, equal units | 149 of 150 | 148 of 150 |
| ML `converged`, units 1e3 and 1e-3 | 12 of 149 | 105 of 150 |

Log-likelihoods in equal units agree to 1e-5. The two lost flags belong to one data set with no structured signal,
where a trait variance reached the new floor. There `status` moves from `:boundary` (ML) or `:converged` (REML) to `:not_converged`.
One ML fit in units 1e3 and 1e-3 stopped with an `ArgumentError` on `main` and in the first version. It finishes now.

`profile_sigma_a`: the curve of #1786 placed under the real `_q4_profile_axis` gives (0, 1.1e-4) on `main`, where the
upper limit equals the estimate. It gives (9.04e-5, 1.296e-4) here, which is exact to 0.05%. On four simulated fits with 24 species (all four SDs, 0.06 to 0.86),
limits agree with `main` to about 0.001; for the smallest non-zero limit that is
0.0139 against 0.0135. For five SDs estimated at 0.001 to 0.004, the profile was solved at the new, smaller floor, `lower` stays 0 and no limit was lost.

A wider check used SDs below 0.25 (75 axes, 16 species, 3 rows each) on both versions. No limit was lost, and none changed between zero
and non-zero. The upper limit moved by more than 1% on 6 of the 73 axes that have one: 0.381 to 0.200, 0.182 to 0.630, 0.556 to 0.875,
0.261 to 0.245, 0.241 to 0.248 and 0.454 to 0.465. A slower reference profile of these six supports the new value in two (0.630 and 0.248)
and the old value in one (0.261). The other three have a rough likelihood or several optima, so neither value can be trusted. The inner
optimisation causes this, not the search rule. Non-zero lower limits moved by up to 6%, always by less than 0.001.

## Changed results

- Two-trait fits as in the table above. Through `drm()` in equal units (225 data sets, ML and REML), 9 ML fits and 1 REML fit lost
  `converged = true` with unchanged log-likelihoods. The ML fits are 7 of the 75 without a structured signal, 2 of the 75 with a small one
  (SD 0.1), and none of the 75 with an ordinary one. This is the new variance floor.
- Limits of `profile_sigma_a` for small SDs. `deviance_floor` is now read at 0.001 times the SD in every case.
- `profile_sigma_a` takes longer: 10 to 25% for ordinary axes, 1.6 to 1.8 times for an SD near zero.

## Not covered

- `converged = true` does not guarantee the best optimum when traits are in very different units, because the optimiser still depends on units.
  In 60 data sets with units 1e-3 and 1e3, 54 REML and 49 ML fits converge (0 and 27 on `main`). Of these, 10 REML and 6 ML fits have a
  log-likelihood 0.01 to 3 below the equal-unit fit; 15 of the 16 are data without a structured signal. `status` reads `:converged` for the
  10 REML fits, which `main` refused.
- With units 1e3 and 1e-3, two REML fits still end at `-Inf`, and ML `status` is mostly `:not_converged`: finite-difference steps and the gradient rule still depend on units.
- A `q = 4` fit with the response in units of 0.01 or 0.001 did not converge, or its profile did not finish within several minutes, on both
  versions. The search no longer depends on units, but the fits under it do.
- `profile_sigma_a` was not compared with drmTMB's own profile. Coverage was not simulated again.
- The full suite, the docs build and other operating systems.
