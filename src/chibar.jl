# chibar.jl — chi-bar-square boundary-corrected p-values for variance-component
# likelihood-ratio tests.
#
# Testing a variance component = 0 (e.g. dropping a random effect, σ_b² = 0) is a
# BOUNDARY problem: the null value sits on the edge of the parameter space, so the
# usual χ²(df) reference distribution for the LR statistic is WRONG. Under the
# regularity conditions of Self & Liang (1987) and Stram & Lee (1994), the LR
# statistic for q variance components held at 0 follows a chi-bar-square (χ̄²)
# mixture of χ² distributions, not a single χ²(q). Using the naive χ²(q) p-value
# makes the test CONSERVATIVE (overstated p-values, too few rejections).
#
# Special cases implemented here:
#   * q = 1 — one boundary parameter: χ̄² = 0.5·χ²(0) + 0.5·χ²(1), so the tail
#     p-value is p = 0.5·P(χ²₁ > stat). (The χ²(0) atom is a point mass at 0 and
#     contributes nothing to the upper tail for stat > 0.)
#   * q = 2 — two INDEPENDENT boundary parameters: χ̄² = 0.25·χ²(0) + 0.5·χ²(1)
#     + 0.25·χ²(2), so p = 0.5·P(χ²₁ > stat) + 0.25·P(χ²₂ > stat).
#
# `chibar_pvalue` is that r = 0 mixture. `lrt_boundary` may also be given
# r = dof(full) − dof(reduced) − q regular (interior) restrictions alongside the
# q boundary ones. Self & Liang / Stram & Lee then shift the same weights onto
# χ²(r + k) for k = 0…q, and the naive reference is χ²(r + q), not χ²(q).
# Using the r = 0 tails when r > 0 is anti-conservative.
#
# Assumptions (documented per `chibar_pvalue` / `lrt_boundary`):
#   - The tested parameters lie on the boundary (variances ≥ 0 tested at 0).
#   - For q = 2 the two boundary parameters are mutually INDEPENDENT (zero
#     information correlation), which gives the clean 0.25/0.5/0.25 weights. With
#     correlated components the weights depend on the information matrix and this
#     simple mixture is only approximate.
#   - Unrestricted nuisance parameters are interior (regularity away from the
#     boundary). Extra restrictions that are not boundary variances are the
#     regular degrees of freedom r above, not more boundary components.
#   - ML fits (REML log-likelihoods are not comparable across mean structures —
#     same caveat as `lrtest`).
#
# References:
#   Self, S.G. & Liang, K.-Y. (1987) JASA 82:605–610.
#   Stram, D.O. & Lee, J.W. (1994) Biometrics 50:1171–1177.

using Distributions: Chisq, Normal, ccdf

# There are only two supported mixtures. Keep their exact binary weights fixed:
# an unsupported order must never silently select the two-component mixture.
function _chibar_order(q::Integer)
    if !(q isa Bool) && (q == 1 || q == 2)
        return Int(q)
    end
    throw(ArgumentError(
        "chibar_pvalue: only q = 1 or q = 2 boundary parameters are supported " *
        "(got q = $q). For q = 1 the mixture is 0.5·χ²(0)+0.5·χ²(1); for q = 2 " *
        "(independent components) it is 0.25·χ²(0)+0.5·χ²(1)+0.25·χ²(2)."))
end

function _chibar_statistic(stat::Real)
    stat isa Bool && throw(ArgumentError("chibar_pvalue: stat must be a real LR statistic, not Bool"))
    # Ordinary numeric inputs have a Float64 result, including BigInt and
    # BigFloat. Do not coerce a differentiable Real wrapper to Float64: doing
    # so can either discard its derivatives or throw a conversion error.
    x = float(stat)
    s = x isa AbstractFloat ? Float64(x) : x
    return s <= zero(s) ? zero(s) : s  # also handles -Inf and -0.0; preserve NaN
end

# For vastly separated arguments, avoid intermediate overflow in the incomplete
# gamma backend. The chi-square Chernoff bound on the smaller tail is at most
# exp(-(s-df)^2 / (4*max(s,df))); at 64 this is below Float64 subnormal range.
function _chibar_ccdf(df::Float64, s::Float64)
    isnan(s) && return NaN
    s == 0.0 && return 1.0
    s == Inf && return 0.0
    if abs(s - df) > 64.0 * sqrt(max(s, df))
        return s > df ? 0.0 : 1.0
    end
    # At enormous df the central incomplete-gamma calculation can overflow
    # even though the tail is near one half. Use the first skewness correction
    # to the normal limit; the remaining absolute error is O(1/df). Divide
    # before multiplying so even df near floatmax is safe.
    if df >= 1e16
        z = ((s - df) / sqrt(df)) / sqrt(2.0)
        correction = (sqrt(2.0) / (3.0 * sqrt(df))) * (z^2 - 1.0) *
                     exp(-0.5 * z^2) / sqrt(2π)
        return clamp(ccdf(Normal(), z) + correction, 0.0, 1.0)
    end
    return Float64(ccdf(Chisq(df), s))
end

# Preserve generic Real arithmetic for AD callers. The two unshifted tails
# have elementary/normal representations that avoid a gamma backend requiring
# conversion of the statistic to a machine float.
function _chibar_ccdf(df::Float64, s::Real)
    isnan(s) && return s
    iszero(s) && return one(s)
    isinf(s) && return zero(s)
    df == 1.0 && return 2 * ccdf(Normal(), sqrt(s))
    df == 2.0 && return exp(-s / 2)
    return ccdf(Chisq(df), s)
end

"""
    chibar_pvalue(stat::Real, q::Integer = 1) -> Float64

Chi-bar-square (χ̄²) boundary-corrected upper-tail p-value for a likelihood-ratio
statistic `stat = 2·(ℓ_full − ℓ_reduced)` that tests `q` **variance components =
0**. Because a variance is constrained to be non-negative, testing it at zero is a
**boundary** problem and the naive `χ²(q)` reference distribution is wrong (and
conservative); the correct null is a mixture of `χ²` distributions (Self & Liang
1987; Stram & Lee 1994).

Supported `q`:

- `q = 1` (one boundary parameter): null is `0.5·χ²(0) + 0.5·χ²(1)`, so

      p = 0.5 · P(χ²₁ > stat).

  At `stat = 0` this returns `0.5`; for `stat > 0` it is exactly half the naive
  `χ²(1)` p-value.

- `q = 2` (two **independent** boundary parameters): null is
  `0.25·χ²(0) + 0.5·χ²(1) + 0.25·χ²(2)`, so

      p = 0.5 · P(χ²₁ > stat) + 0.25 · P(χ²₂ > stat).

  At `stat = 0` this returns `0.75`.

# Assumptions
- The `q` tested parameters are variances tested at the boundary `0`.
- For `q = 2`, the two components are **independent** (uncorrelated information);
  otherwise the 0.25/0.5/0.25 weights are only approximate.
- All other parameters are interior (regularity away from the boundary).
- ML fits (as with [`lrtest`](@ref); REML likelihoods are not cross-comparable).

A negative `stat` (the reduced model fit *better* — non-nesting or non-convergence)
is clamped to `0`, returning the boundary value (`0.5` for `q = 1`, `0.75` for
`q = 2`); inspect `stat` directly in that case. This includes `-Inf`; `Inf`
returns `0.0` and `NaN` propagates. Only `q ∈ (1, 2)` are supported; other
values and Boolean arguments throw an `ArgumentError`.

# Example
```julia
stat = 3.5
chibar_pvalue(stat, 1)              # 0.5 * P(χ²₁ > 3.5)
chibar_pvalue(stat, 1) ≈ 0.5 * ccdf(Distributions.Chisq(1), stat)   # true
chibar_pvalue(0.0, 1) == 0.5        # boundary point mass
chibar_pvalue(0.0, 2) == 0.75
```
"""
function chibar_pvalue(stat::Real, q::Integer = 1)
    order = _chibar_order(q)
    s = _chibar_statistic(stat)
    p = 0.5 * _chibar_ccdf(1.0, s)
    return order == 1 ? p : p + 0.25 * _chibar_ccdf(2.0, s)
end

# Same binomial weights as `chibar_pvalue`, on χ²(r + k) for k = 0…q.
# `r = 0` stays in `chibar_pvalue` so the χ²(0) atom is not built as `Chisq(0)`.
function _chibar_shifted_pvalue(stat::Real, q::Integer, r::Integer)
    !(r isa Bool) && r >= 0 || throw(ArgumentError(
        "_chibar_shifted_pvalue: r must be a non-negative integer, not Bool (got r = $r)"))
    iszero(r) && return chibar_pvalue(stat, q)
    order = _chibar_order(q)
    # Add offsets in the distribution's floating-point type, not in r's
    # possibly narrow, unsigned, or already maximal integer type.
    df = Float64(r)
    isfinite(df) || throw(ArgumentError(
        "_chibar_shifted_pvalue: r is too large for finite Float64 degrees of freedom"))
    s = _chibar_statistic(stat)
    if order == 1
        return 0.5 * _chibar_ccdf(df, s) + 0.5 * _chibar_ccdf(df + 1.0, s)
    else
        return 0.25 * _chibar_ccdf(df, s) +
               0.5 * _chibar_ccdf(df + 1.0, s) +
               0.25 * _chibar_ccdf(df + 2.0, s)
    end
end

"""
    lrt_boundary(fit_full::DrmFit, fit_reduced::DrmFit; q::Integer = 1) -> NamedTuple

Boundary-corrected likelihood-ratio test for `q` **variance components = 0**,
comparing two **nested**, **ML**-fitted models. `fit_reduced` is `fit_full`
with those `q` variance components removed (e.g. dropping a random effect
`(1 | g)`), and may also drop further regular parameters. Unlike [`lrtest`](@ref)
— which uses the naive `χ²(Δdof)` reference and is **conservative** for
variance-component tests — this uses the chi-bar-square mixture appropriate to
a parameter on the boundary of its space.

Returns a `NamedTuple` `(; statistic, q, pvalue, pvalue_naive)`:

- `statistic = 2 · (loglik(fit_full) − loglik(fit_reduced))` — the LR statistic.
- `q` — the number of boundary variance components tested (the mixture order).
- `pvalue` — the χ̄² p-value. Let `r = dof(fit_full) − dof(fit_reduced) − q`
  be the number of additional regular (interior) restrictions. When `r = 0`
  this is `chibar_pvalue(statistic, q)` ([`chibar_pvalue`](@ref)). When `r > 0` the same weights
  sit on `χ²(r + k)` for `k = 0…q` (Self & Liang 1987; Stram & Lee 1994):
  `q = 1` is `0.5·χ²(r) + 0.5·χ²(r+1)`; independent `q = 2` is
  `0.25·χ²(r) + 0.5·χ²(r+1) + 0.25·χ²(r+2)`.
- `pvalue_naive = ccdf(Chisq(r + q), max(statistic, 0))` — the naive
  `χ²(r + q)` p-value (`χ²(q)` when `r = 0`). Always `pvalue ≤ pvalue_naive`
  (the boundary correction is less conservative than that chi-square).

# Assumptions
Same as [`chibar_pvalue`](@ref): the `q` dropped parameters are variances tested
at `0`; for `q = 2` they are independent. Any further parameters counted in
`dof(fit_full) − dof(fit_reduced)` are regular restrictions, not more boundary
parameters — pass those in `q` if they are variances at `0`. ML fits. A
negative statistic clamps to `0`: the `r = 0` boundary values (`0.5`, `0.75`),
or `1` when `r > 0` (that mixture has no atom at zero).

# Finite-sample behaviour: Gaussian `(1 | g)` with few groups
The 50:50 mixture is the asymptotic null law, and it is accepted as is for the
Gaussian random-intercept test `lrt_boundary(full, reduced; q = 1)` (dropping
`(1 | g)`). With few groups it is **conservative**: in 500 null replicates
(`sd_b = 0`, 25 groups of 12, `y = 0.4 - 0.5 x + 0.7 ε`, nominal α = 0.05) the
chi-bar p-value rejected in about 3.4% of replicates (17/500), against 1.2% (6/500)
for the naive `lrtest` χ²₁ p-value; 58.6% of the statistics sat on the χ²(0) atom.
The statistics match `drmTMB` on the same data to about 1e-8, so this is the
behaviour of the reference distribution, not of the fit. A `pvalue` just above
0.05 is therefore weak evidence for dropping the random effect, and no mixture
weights are changed.

The same refusals as [`lrtest`](@ref) apply before the statistic is formed:
REML fits whose fixed structure differs, different prior `weights`, a sentinel
log-likelihood, different marginal approximations, a penalized MAP fit, fits on different
observation rows (not only a different `nobs`), and fits from different families where
`fit_reduced`'s family is not a special case of `fit_full`'s (see `lrtest` for the list).

These guards are the same set `lrtest` runs (#1002; pinned in
`test/test_lrt_boundary_guards_1002.jl` and `test/test_compare_unconverged_rows_1002.jl`).
They warn (not refuse) when a compared fit did not pass the shared convergence checks (#1002).
`lrt_boundary` also refuses a pair where `fit_full` does not have more parameters than
`fit_reduced` (swapped arguments, equal models) and a `q` outside
`1:(dof(fit_full) - dof(fit_reduced))`. It does not check that the formulas of
`fit_reduced` are nested in those of `fit_full` (#1002).

# Finite-sample behaviour: Poisson vs NegBinomial2
The 50:50 mixture is the asymptotic null law, and it is accepted as is for the
family nest `lrt_boundary(nb, pois; q = 1)` (`Poisson` ⊂ `NegBinomial2`, where the
extra dispersion `sigma` sits on the boundary). In finite samples it is
**conservative** for this pair: in 500 Poisson-null replicates (n = 250, `y ~
Poisson(exp(0.4 + 0.3 x))`, nominal α = 0.05) the 50:50 p-value rejected in about
3% of replicates (15/500), against 1.8% (9/500) for the naive `lrtest` χ²₁ p-value.
So a `pvalue` just above 0.05 here is not evidence for the Poisson model, and the
test is somewhat low-powered near the boundary; no mixture weights are changed.

# Example
```julia
# Random intercept vs no random effect: dropping (1 | g) removes ONE variance.
full    = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
reduced = drm(bf(@formula(y ~ x),           @formula(sigma ~ 1)), Gaussian(); data)

t = lrt_boundary(full, reduced; q = 1)
t.statistic        # 2·(ℓ_full − ℓ_reduced)
t.pvalue           # χ̄²: 0.5·P(χ²₁ > stat)   — correct for the boundary
t.pvalue_naive     # χ²₁ p-value     — conservative (≈ 2× too large)
```
"""
function lrt_boundary(fit_full::DrmFit, fit_reduced::DrmFit; q::Integer = 1)
    _reml_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _prior_weights_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _sentinel_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _marginal_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _map_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _nobs_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _predictor_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _family_compare_guard(fit_reduced, fit_full, "lrt_boundary")
    _unconverged_compare_warn(fit_reduced, fit_full, "lrt_boundary")
    Δdof = dof(fit_full) - dof(fit_reduced)
    Δdof > 0 || throw(ArgumentError(
        "lrt_boundary: `fit_full` must have more parameters than `fit_reduced` " *
        "(dof(full) = $(dof(fit_full)), dof(reduced) = $(dof(fit_reduced)); " *
        "did you pass the arguments as (fit_reduced, fit_full)?)"))
    q > 0 && q <= Δdof || throw(ArgumentError(
        "lrt_boundary: `q` must satisfy 1 <= q <= dof(full) - dof(reduced) = $Δdof (got q = $q)"))
    order = _chibar_order(q)
    statistic = 2 * (fit_full.loglik - fit_reduced.loglik)   # failed fits were refused above
    # r regular restrictions plus q boundary restrictions (Self & Liang).
    pvalue = _chibar_shifted_pvalue(statistic, order, Δdof - order)
    pvalue_naive = _chibar_ccdf(Float64(Δdof), _chibar_statistic(statistic))
    return (; statistic, q, pvalue, pvalue_naive)
end
