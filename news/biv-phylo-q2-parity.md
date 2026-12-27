### Bivariate q=2 phylogenetic coevolution boundary and overflow guards

- `coevo_marginal_cov` (`src/coevolution_q.jl`) no longer throws `SingularException` or constructs a non-finite prior matrix `P` when a Cholesky diagonal entry underflows to zero on a rank-1 boundary (`logL_ii <= -746`) or when `L⁻¹' L⁻¹` overflows; it skips forming the API-only `P` (`nothing`) and returns the exact finite whitened marginal log-likelihood.
- `_q2_reml_ll` and `_q2_profile_and_schur` (`src/reml_q2.jl`) now guard against non-finite or non-positive-definite residual covariance matrices `D` (e.g. overflowing residual log-SDs during line search), returning `-Inf` / `ok = false` cleanly instead of throwing `ArgumentError`.
