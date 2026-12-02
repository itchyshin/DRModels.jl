# 2026-12-02 — CumulativeLogit separation matches Binomial (#1221 remaining)

Shannon here, with Noether (geometry / Inf SEs) and Rose (claim vs evidence). No subagents are running.

PR #1232 added the CumulativeLogit separation *warning* and left estimates, `vcov` and `converged` as an owner decision among (a) match Binomial, (b) `converged = false` only, (c) warning only. The issue body already names (a): Binomial reports Inf SEs, `(-Inf, Inf)` Wald intervals, and `is_converged = false`. The 3-level repro on main was `is_converged = true` with finite SEs of order 1e6 while the 2-level version of the same design was already not converged. This slice implements (a) on the fixed-effect route only.

## What changed

- `_cumulative_separation_check` (was warn-only) copies the Binomial guard onto the stacked binary problem: flagged stacked coordinates get Inf variance and NaN covariances; the warning still names mean coefficients only (`flagged_coefficients == ["x"]` on the issue repro).
- `_fit_cumulative` records `geometry = :binomial_separation`, so `convergence_status` is `:degenerate` with or without SEs (#1186).
- Point estimates, the random-effect / phylo / crossed routes, and the Student ν path (#969) are unchanged.

## Not done (needs Shinichi)

- #969 remaining: SE(ν) = 0 at the Gaussian limit, `:boundary` vs `:degenerate`, and the 0.5χ²₀ + 0.5χ²₁ LRT. The vcov constructor has many call sites; this was queued as an owner decision in #1054 / #1232.

## Verification

Julia 1.10.14, `--threads=1`, `OPENBLAS_NUM_THREADS=1`:

```
Test Summary: | Pass  Total     Time
1221 related  |  333    333  1m20.6s
```

Files: `test_1221_969_boundary_messages.jl`, `test_binomial_separation.jl`, `test_cumulative.jl`, `test_cumulativelogit_contract.jl`, `test_convergence_status.jl`.

## Rose

The claim is: a separated fixed-effect `CumulativeLogit()` fit warns, reports Inf SEs on flagged coordinates, and is `:degenerate` / `is_converged = false`, including `se = false`. The tests in `test/test_1221_969_boundary_messages.jl` are the evidence. No drmTMB source was vendored. The 2-level vs 3-level inconsistency is covered by applying the same screen to both.
