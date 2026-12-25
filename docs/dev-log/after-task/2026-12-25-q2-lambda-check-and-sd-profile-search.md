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
- #1786: `profile_sigma_a` searches both limits on log(SD) (`_q4_profile_limits`). The floors 1e-4 and 1e-8, the width 1e-3 and
  the 0.05 in the first upper step are gone. The stopping width is 0.001 relative to the SD. `lower = 0` needs a solved point
  at 0.001 times the SD, still under the threshold. If it cannot be solved, `lower` is `NaN`. An upper limit that is not found stays `Inf`.

## Evidence

Totoro, one thread. Comparisons on Julia 1.13.1.

Dense REML and ML in 512-bit arithmetic, tree and relmat, 176 states (ratios of trait to residual variance from 1e-11 to 1e16):

| Largest error, log-likelihood units | `main` formula | this change |
|---|---:|---:|
| ratio (2e6, 1e-6), the case of #1785 | 2e-9 (refused) | 1e-14 |
| ratio (1e12, 1) | 5e-4 | 7e-14 |
| ratio (1e14, 1) | 0.1 | 3e-14 |
| ratio (1e16, 1) | 1.3, or no value | 4e-14 |
| ratio (1e10, 1e10) or (1e14, 1e14), correlation 1 - 1e-11 | 0.2 | 2e-5 |

300 simulated data sets, each fitted by ML and REML on both versions (tree and relmat; no, one or two structured signals):

| | `main` | this change |
|---|---:|---:|
| REML `converged`, traits in equal units | 150 of 150 | 149 of 150 |
| REML `converged`, units 1e3 and 1e-3 | 0 of 150 | 137 of 150 |
| ML `converged`, equal units | 149 of 150 | 147 of 150 |
| ML `converged`, units 1e3 and 1e-3 | 12 of 149 | 103 of 149 |

Log-likelihoods in equal units agree to 1e-5. The three lost flags are fits with no structured signal whose trait variance ended
below the new floor (ratios 6e-14 to 1e-13). For these, `status` moves from `:boundary` (ML) or `:converged` (REML) to `:not_converged`.

`profile_sigma_a`: the curve of #1786 placed under the real `_q4_profile_axis` gives (0, 1.1e-4) on `main`, where the
upper limit equals the estimate. It gives (9.04e-5, 1.296e-4) here, which is exact to 0.05%. On four simulated fits with 24 species (all four SDs, 0.06 to 0.86),
limits agree with `main` to about 0.001, which was the old tolerance; for the smallest non-zero limit that is
0.0139 against 0.0135. For five SDs estimated at 0.001 to 0.004, the profile was solved at the new, smaller floor, `lower` stays 0 and no limit was lost.

## Changed results

- Two-trait fits as in the table above.
- Limits of `profile_sigma_a` for small SDs. `deviance_floor` is now read at 0.001 times the SD in every case.
- `profile_sigma_a` takes longer: 10 to 25% for ordinary axes, 1.6 to 1.8 times for an SD near zero.

## Not covered

- One ML fit in the comparison stops with an `ArgumentError` on both versions.
- With units 1e3 and 1e-3, four REML fits still end at `-Inf`, and ML `status` is mostly `:not_converged`: finite-difference steps and the gradient rule still depend on units.
- A `q = 4` fit with the response in units of 0.01 or 0.001 did not converge, or its profile did not finish within several minutes, on both
  versions. The search no longer depends on units, but the fits under it do.
- `profile_sigma_a` was not compared with drmTMB's own profile. Coverage was not simulated again.
- The full suite, the docs build and other operating systems.
