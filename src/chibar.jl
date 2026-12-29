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

using Distributions: Chisq, ccdf
using Printf: @sprintf

"""
    LrtBoundaryResult

Result of a boundary-corrected likelihood-ratio test returned by
[`lrt_boundary`](@ref).

Fields:
- `statistic::Float64` — the likelihood-ratio statistic `2 · (ℓ_full − ℓ_reduced)`.
- `q::Int` — the number of boundary variance components tested.
- `pvalue::Float64` — the chi-bar-square (`χ̄²`) p-value.
- `pvalue_naive::Float64` — the standard `χ²(df_diff)` p-value.
- `df_diff::Int` — the parameter-count difference `dof(fit_full) − dof(fit_reduced)`.

Displays as a readable summary via `show(io, MIME"text/plain"(), res)` and
[`format_lrt_boundary`](@ref), labelling the statistic, `q`, `df_diff`, both
p-values, the reference mixture, and how p-values are calculated when
`statistic < 0`. Field access (`res.statistic`, `res.q`, `res.pvalue`,
`res.pvalue_naive`, `res.df_diff`), symbol indexing (`res[:statistic]`), and
named destructuring work like a `NamedTuple`.
"""
struct LrtBoundaryResult
    statistic::Float64
    q::Int
    pvalue::Float64
    pvalue_naive::Float64
    df_diff::Int
    function LrtBoundaryResult(statistic::Real, q::Integer, pvalue::Real,
                               pvalue_naive::Real, df_diff::Integer)
        qi = Int(q)
        di = Int(df_diff)
        qi > 0 || throw(ArgumentError(
            "LrtBoundaryResult: `q` must be a positive integer (got q = $q)"))
        di >= qi || throw(ArgumentError(
            "LrtBoundaryResult: `df_diff` must satisfy df_diff >= q " *
            "(got df_diff = $df_diff, q = $q)"))
        return new(Float64(statistic), qi, Float64(pvalue), Float64(pvalue_naive), di)
    end
end

LrtBoundaryResult(statistic::Real, q::Integer, pvalue::Real, pvalue_naive::Real) =
    LrtBoundaryResult(statistic, q, pvalue, pvalue_naive, q)

Base.keys(::LrtBoundaryResult) = (:statistic, :q, :pvalue, :pvalue_naive, :df_diff)
Base.haskey(::LrtBoundaryResult, k::Symbol) =
    k === :statistic || k === :q || k === :pvalue || k === :pvalue_naive || k === :df_diff
Base.getindex(r::LrtBoundaryResult, k::Symbol) =
    haskey(r, k) ? getfield(r, k) : throw(KeyError(k))
Base.NamedTuple(r::LrtBoundaryResult) = (
    statistic = r.statistic,
    q = r.q,
    pvalue = r.pvalue,
    pvalue_naive = r.pvalue_naive,
    df_diff = r.df_diff,
)

function _format_lrt_stat(x::Real)
    fx = float(x)
    isfinite(fx) || return isnan(fx) ? "NaN" : (fx > 0 ? "Inf" : "-Inf")
    fx == 0 && return "0.0000"
    abs(fx) < 1e-4 && return @sprintf("%.4g", fx)
    return @sprintf("%.4f", fx)
end

function _format_lrt_pvalue(p::Real)
    fp = float(p)
    isfinite(fp) || return isnan(fp) ? "NaN" : (fp > 0 ? "Inf" : "-Inf")
    fp == 0 && return "0"
    return @sprintf("%.4g", fp)
end

function _lrt_boundary_reference_label(q::Int, r::Int)
    if q == 1
        return "0.5·χ²($r) + 0.5·χ²($(r + 1))"
    elseif q == 2
        return "0.25·χ²($r) + 0.5·χ²($(r + 1)) + 0.25·χ²($(r + 2))"
    else
        return "chi-bar-square mixture (q = $q, r = $r)"
    end
end

function _first_present_property(obj, names::Tuple{Vararg{Symbol}})
    for nm in names
        if hasproperty(obj, nm)
            v = getproperty(obj, nm)
            v === nothing || return v
        end
    end
    return nothing
end

function _extract_lrt_boundary_fields(res, df_diff_override::Union{Nothing,Integer})
    stat_raw = _first_present_property(res, (:statistic, :stat))
    (stat_raw isa Real && !(stat_raw isa Bool)) || throw(ArgumentError(
        "format_lrt_boundary: result must provide a numeric `statistic` (or `stat`) field"))
    statistic = Float64(stat_raw)

    q_raw = _first_present_property(res, (:q,))
    (q_raw isa Integer && !(q_raw isa Bool) && q_raw > 0) || throw(ArgumentError(
        "format_lrt_boundary: result must provide a positive integer `q` field"))
    q = Int(q_raw)

    df_raw = _first_present_property(res, (:df_diff, :df, :dof))
    if df_raw !== nothing
        (df_raw isa Integer && !(df_raw isa Bool)) || throw(ArgumentError(
            "format_lrt_boundary: stored `df_diff`/`df`/`dof` field must be an integer " *
            "(got $(typeof(df_raw)))"))
        stored_df = Int(df_raw)
        if df_diff_override !== nothing && Int(df_diff_override) != stored_df
            throw(ArgumentError(
                "format_lrt_boundary: `df_diff = $df_diff_override` disagrees with the " *
                "result's stored parameter-count difference ($stored_df)"))
        end
        df_diff = stored_df
    else
        if df_diff_override isa Bool
            throw(ArgumentError(
                "format_lrt_boundary: `df_diff` must be an integer (got Bool)"))
        end
        df_diff = df_diff_override === nothing ? q : Int(df_diff_override)
    end
    df_diff >= q || throw(ArgumentError(
        "format_lrt_boundary: parameter-count difference `df_diff` must satisfy " *
        "df_diff >= q (got df_diff = $df_diff, q = $q)"))

    p_raw = _first_present_property(res, (:pvalue, :p_value, :p_chibar))
    (p_raw isa Real && !(p_raw isa Bool)) || throw(ArgumentError(
        "format_lrt_boundary: result must provide a numeric `pvalue` (or `p_value`) field"))
    pvalue = Float64(p_raw)

    pn_raw = _first_present_property(res, (:pvalue_naive, :p_naive, :p_chisq, :pvalue_chisq))
    if pn_raw !== nothing && (!(pn_raw isa Real) || pn_raw isa Bool)
        throw(ArgumentError(
            "format_lrt_boundary: `pvalue_naive` field must be numeric or `nothing` " *
            "(got $(typeof(pn_raw)))"))
    end
    pvalue_naive = pn_raw === nothing ? nothing : Float64(pn_raw)

    return (; statistic, q, df_diff, pvalue, pvalue_naive)
end

"""
    format_lrt_boundary(res; df_diff = nothing) -> String
    format_lrt_boundary(io::IO, res; df_diff = nothing)

Format the result of [`lrt_boundary`](@ref) (either an [`LrtBoundaryResult`](@ref)
or a compatible `NamedTuple`) as a readable multi-line summary.

The formatted text labels:
- the likelihood-ratio statistic (`statistic`),
- the number of boundary variance components (`q`),
- the parameter-count difference (`df_diff`, also read from `df` or `dof` on a
  `NamedTuple`, or passed via the `df_diff` keyword when absent),
- the chi-bar-square (`χ̄²`) reference distribution and p-value (`pvalue`),
- the standard `χ²(df_diff)` p-value (`pvalue_naive`, when present), and
- an explanation of how the p-values are calculated when `statistic < 0`.

`Base.show(io, MIME"text/plain"(), res)` on an [`LrtBoundaryResult`](@ref) calls
this helper directly.

# Example
```julia
t = lrt_boundary(full, reduced; q = 1)
println(format_lrt_boundary(t))
```
"""
function format_lrt_boundary(io::IO, res; df_diff::Union{Nothing,Integer} = nothing)
    f = _extract_lrt_boundary_fields(res, df_diff)
    r = f.df_diff - f.q
    df_label = r == 0 ? string(f.df_diff) :
                        string(f.df_diff, " (", r, " regular + ", f.q, " boundary)")

    rows = Pair{String,String}[
        "LR statistic"                         => _format_lrt_stat(f.statistic),
        "Boundary variance components (q)"     => string(f.q),
        "Parameter-count difference (df_diff)" => df_label,
        "Reference distribution"               => _lrt_boundary_reference_label(f.q, r),
        "p-value (chi-bar-square)"             => _format_lrt_pvalue(f.pvalue),
    ]
    if f.pvalue_naive !== nothing
        push!(rows, "p-value (standard χ²($(f.df_diff)))" => _format_lrt_pvalue(f.pvalue_naive))
    end
    w = maximum(length ∘ first, rows)

    lines = String["Boundary likelihood-ratio test (chi-bar-square)"]
    for (label, val) in rows
        push!(lines, "  " * rpad(label, w) * " = " * val)
    end

    if f.statistic < 0
        push!(lines,
              "  Note: LR statistic is negative (the reduced model achieved a higher",
              "        log-likelihood; check nesting and convergence).")
        if r == 0
            atom_note = f.q == 1 ? " (giving 0.5 for q = 1)" :
                        f.q == 2 ? " (giving 0.75 for q = 2)" : ""
            if f.pvalue_naive !== nothing
                push!(lines,
                      "        Both p-values clamp the statistic to 0: the chi-bar-square",
                      "        p-value excludes the χ²(0) point mass at 0" * atom_note * ",",
                      "        and the standard χ²($(f.df_diff)) p-value evaluates at 0 (giving 1).")
            else
                push!(lines,
                      "        The chi-bar-square p-value clamps the statistic to 0 and",
                      "        excludes the χ²(0) point mass at 0" * atom_note * ".")
            end
        else
            reg = r == 1 ? "1 regular parameter" : "$r regular parameters"
            if f.pvalue_naive !== nothing
                push!(lines,
                      "        Both p-values clamp the statistic to 0: because df_diff > q",
                      "        ($reg), the shifted chi-bar-square mixture has no",
                      "        χ²(0) point mass at 0, so both p-values evaluate to 1.")
            else
                push!(lines,
                      "        The chi-bar-square p-value clamps the statistic to 0: because",
                      "        df_diff > q ($reg), the shifted mixture has no",
                      "        χ²(0) point mass at 0, so it evaluates to 1.")
            end
        end
    end

    print(io, join(lines, '\n'))
    return nothing
end

format_lrt_boundary(res; df_diff::Union{Nothing,Integer} = nothing) =
    sprint(io -> format_lrt_boundary(io, res; df_diff = df_diff))

function Base.show(io::IO, r::LrtBoundaryResult)
    print(io, "LrtBoundaryResult(statistic = ", _format_lrt_stat(r.statistic),
          ", q = ", r.q, ", df_diff = ", r.df_diff,
          ", pvalue = ", _format_lrt_pvalue(r.pvalue),
          ", pvalue_naive = ", _format_lrt_pvalue(r.pvalue_naive), ")")
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", r::LrtBoundaryResult) =
    format_lrt_boundary(io, r)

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
`q = 2`); inspect `stat` directly in that case. Only `q ∈ (1, 2)` are supported;
other values throw an `ArgumentError`.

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
    s = max(float(stat), 0.0)               # boundary clamp (see docstring)
    if q == 1
        return 0.5 * ccdf(Chisq(1), s)
    elseif q == 2
        return 0.5 * ccdf(Chisq(1), s) + 0.25 * ccdf(Chisq(2), s)
    else
        throw(ArgumentError(
            "chibar_pvalue: only q = 1 or q = 2 boundary parameters are supported " *
            "(got q = $q). For q = 1 the mixture is 0.5·χ²(0)+0.5·χ²(1); for q = 2 " *
            "(independent components) it is 0.25·χ²(0)+0.5·χ²(1)+0.25·χ²(2)."))
    end
end

# Same binomial weights as `chibar_pvalue`, on χ²(r + k) for k = 0…q.
# `r = 0` stays in `chibar_pvalue` so the χ²(0) atom is not built as `Chisq(0)`.
function _chibar_shifted_pvalue(stat::Real, q::Integer, r::Integer)
    r > 0 || return chibar_pvalue(stat, q)
    q == 1 || q == 2 || return chibar_pvalue(stat, q)
    s = max(float(stat), 0.0)
    if q == 1
        return 0.5 * ccdf(Chisq(r), s) + 0.5 * ccdf(Chisq(r + 1), s)
    else
        return 0.25 * ccdf(Chisq(r), s) +
               0.5 * ccdf(Chisq(r + 1), s) +
               0.25 * ccdf(Chisq(r + 2), s)
    end
end

"""
    lrt_boundary(fit_full::DrmFit, fit_reduced::DrmFit; q::Integer = 1) -> LrtBoundaryResult

Boundary-corrected likelihood-ratio test for `q` **variance components = 0**,
comparing two **nested**, **ML**-fitted models. `fit_reduced` is `fit_full`
with those `q` variance components removed (e.g. dropping a random effect
`(1 | g)`), and may also drop further regular parameters. Unlike [`lrtest`](@ref)
— which uses the naive `χ²(Δdof)` reference and is **conservative** for
variance-component tests — this uses the chi-bar-square mixture appropriate to
a parameter on the boundary of its space.

Returns an [`LrtBoundaryResult`](@ref) with fields
`(statistic, q, pvalue, pvalue_naive, df_diff)` (which displays readably in the
REPL and via [`format_lrt_boundary`](@ref)):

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
- `df_diff = dof(fit_full) − dof(fit_reduced)` — the parameter-count difference
  (`r + q`).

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
t.pvalue_naive     # χ²(1): P(χ²₁ > stat)     — conservative (≈ 2× too large)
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
    statistic = 2 * (fit_full.loglik - fit_reduced.loglik)   # failed fits were refused above
    # r regular restrictions plus q boundary restrictions (Self & Liang).
    pvalue = _chibar_shifted_pvalue(statistic, q, Δdof - q)
    pvalue_naive = ccdf(Chisq(Δdof), max(statistic, 0.0))
    return LrtBoundaryResult(statistic, Int(q), pvalue, pvalue_naive, Int(Δdof))
end
