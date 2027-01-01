# visualization.jl — plotting *data* providers, mirroring drmTMB's visualization
# helpers (plot_parameter_surface, plot_corpairs). DRModels.jl keeps the base package
# plotting-dependency-free: these return the numbers a plot needs (grids, levels,
# correlations) so any backend (Makie/Plots/…) can render them with a few lines.
# The drmTMB-named plot_* wrappers are documented to call these.

function _profile_plot_objective(value, reference, caller::AbstractString, location)
    comparison = _profile_reference_difference(value, reference)
    comparison.status === :sentinel_objective && return NaN
    comparison.status === :accepted || throw(ArgumentError(
        "$caller: profiled objective at $location is $(comparison.status)",
    ))
    return Float64(value)
end

function _profile_plot_deviance(value, reference, caller::AbstractString, location)
    objective = _profile_plot_objective(value, reference, caller, location)
    return max(2 * (objective - Float64(reference)), 0.0)
end

"""
    profile_curve(fit, k; npoints = 41, span = 3.0, level = 0.95) -> NamedTuple

1-D profile-likelihood curve for coefficient index `k`, the data needed for a
profile diagnostic plot. At each grid value of `θ[k]`, all nuisance parameters
are re-optimised, so the returned curve is a likelihood-ratio profile rather
than a Wald/quadratic approximation.

Returns `(x, deviance, estimate, cutoff, k, param, coef, level)`:
- `x` — grid values for `θ[k]`, spanning `θ̂[k] ± span·se[k]` and including the
  MLE exactly;
- `deviance` — twice the increase in negative log likelihood above the lowest
  accepted value on the grid;
- `cutoff` — the `χ²₁(level)` reference line used by profile intervals.

Requires the fitted objective (`fit.nll`); the model must be fit through `drm`.
On a homogeneous Toeplitz `temporal()` fit, `k` must be a mean coefficient: the
`sigma` and partial-autocorrelation coordinates are refused, as in drmTMB's
`profile()`.
"""
function profile_curve(
    fit::DrmFit, k::Int; npoints::Int=41, span::Real=3.0, level::Real=0.95
)
    _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError("profile_curve: likelihood profiles are not qualified for $(_prior_kind_label(fit)) MAP fits"))
    level = _validate_ci_level(level; what="profile_curve")
    fit.nll === nothing && throw(
        ArgumentError(
            "profile_curve requires the fitted objective; this model was not built with one",
        ),
    )
    p = length(fit.theta)
    1 <= k <= p || throw(ArgumentError("k must be an index in 1:$p"))
    _homtoep_refuse_nonmean_index(fit, "profile_curve", k)
    npoints >= 3 || throw(ArgumentError("npoints must be at least 3"))
    _warn_ml_profile_of_reml(fit, "profile_curve")
    θ̂ = copy(fit.theta)
    nll = _public_order_objective(fit.nll)   # accepts `fit.theta` on every route (#1660)
    nllgrad = fit.nllgrad
    nllhat = nll(θ̂)
    isfinite(nllhat) || throw(ArgumentError("profile_curve: fitted objective is non-finite"))
    autodiff = _profile_autodiff_mode(nll, nllgrad, θ̂)
    se = _stderror(fit)
    s = (isfinite(se[k]) && se[k] > 0) ? se[k] : max(abs(θ̂[k]), 1.0)
    offsets = collect(range(-span, span; length=npoints))
    offsets[argmin(abs.(offsets))] = 0.0
    sort!(offsets)
    x = θ̂[k] .+ s .* offsets
    objectives = Vector{Float64}(undef, npoints)
    mid = findfirst(==(θ̂[k]), x)
    mid === nothing && (mid = argmin(abs.(x .- θ̂[k])))
    u0 = θ̂[[i for i in 1:p if i != k]]
    objectives[mid] = nllhat
    for idx in (mid + 1):npoints
        result = _profile_nuisance_result(nll, θ̂, k, x[idx], u0; autodiff, nllgrad)
        result.accepted || throw(ArgumentError(
            "profile_curve: nuisance solve failed at grid index $idx " *
            "($(result.method), $(result.reason))",
        ))
        u0 = result.minimizer
        objectives[idx] = _profile_plot_objective(result.value, nllhat, "profile_curve", "grid index $idx")
    end
    u0 = θ̂[[i for i in 1:p if i != k]]
    for idx in (mid - 1):-1:1
        result = _profile_nuisance_result(nll, θ̂, k, x[idx], u0; autodiff, nllgrad)
        result.accepted || throw(ArgumentError(
            "profile_curve: nuisance solve failed at grid index $idx " *
            "($(result.method), $(result.reason))",
        ))
        u0 = result.minimizer
        objectives[idx] = _profile_plot_objective(result.value, nllhat, "profile_curve", "grid index $idx")
    end
    # Keep small accepted improvements until both arms are complete. The fitted
    # point is finite, so there is a minimum even if all other points failed.
    best = minimum(Iterators.filter(isfinite, objectives))
    dev = 2 .* (objectives .- best)
    any(isinf, dev) && throw(ArgumentError("profile_curve: grid deviance overflow"))
    param, cname = _coef_metadata(fit, k)
    return (
        x=x,
        deviance=dev,
        estimate=θ̂[k],
        cutoff=quantile(Chisq(1), level),
        k=k,
        param=param,
        coef=cname,
        level=float(level),
    )
end

"""
    parameter_surface(fit, k1, k2; npoints = 25, span = 3.0) -> NamedTuple

2-D profile-likelihood surface over two coefficients (global indices `k1`, `k2`
into `coef(fit)`), drawn by [`plot_parameter_surface`](@ref). drmTMB has no
2-D likelihood surface (its `plot_parameter_surface` plots predicted
distributional parameters). At each grid node the remaining parameters are
profiled out (re-optimised), so the surface is the genuine profile deviance
`2(ℓ̂ − ℓ_profile(θ_{k1}, θ_{k2}))`, not a quadratic approximation.

Returns `(x, y, z, k1, k2)`:
- `x`, `y` — the grid coordinate vectors for `θ[k1]`, `θ[k2]` (length `npoints`),
  spanning `θ̂[k] ± span·se[k]`.
- `z` — `npoints × npoints` matrix of profile deviance (`z[i,j]` at `x[i], y[j]`);
  `0` at the MLE, rising away from it. `χ²₂` contours give joint confidence regions.

Requires the fitted objective (`fit.nll`); the model must be fit through `drm`.
On a homogeneous Toeplitz `temporal()` fit, both indices must be mean
coefficients, the scope of its profile intervals.
"""
function parameter_surface(fit::DrmFit, k1::Int, k2::Int; npoints::Int=25, span::Real=3.0)
    _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError("parameter_surface: likelihood profiles are not qualified for $(_prior_kind_label(fit)) MAP fits"))
    fit.nll === nothing && throw(
        ArgumentError(
            "parameter_surface requires the fitted objective; this model was not built with one",
        ),
    )
    p = length(fit.theta)
    (1 <= k1 <= p && 1 <= k2 <= p && k1 != k2) ||
        throw(ArgumentError("k1, k2 must be distinct indices in 1:$p"))
    _homtoep_refuse_nonmean_index(fit, "parameter_surface", k1, k2)
    _warn_ml_profile_of_reml(fit, "parameter_surface")
    npoints >= 2 || throw(ArgumentError("npoints must be at least 2"))
    nll = _public_order_objective(fit.nll)
    nllgrad = fit.nllgrad
    θ̂ = copy(fit.theta)
    nllhat = nll(θ̂)
    isfinite(nllhat) || throw(ArgumentError("parameter_surface: fitted objective is non-finite"))
    autodiff = _profile_autodiff_mode(nll, nllgrad, θ̂)
    se = _stderror(fit)
    s1 = (isfinite(se[k1]) && se[k1] > 0) ? se[k1] : max(abs(θ̂[k1]), 1.0)
    s2 = (isfinite(se[k2]) && se[k2] > 0) ? se[k2] : max(abs(θ̂[k2]), 1.0)
    x = range(θ̂[k1] - span * s1, θ̂[k1] + span * s1; length=npoints)
    y = range(θ̂[k2] - span * s2, θ̂[k2] + span * s2; length=npoints)
    rest = [i for i in 1:p if i != k1 && i != k2]
    z = Matrix{Float64}(undef, npoints, npoints)
    ustart = θ̂[rest]
    for i in 1:npoints
        js = isodd(i) ? (1:npoints) : (npoints:-1:1)
        for j in js
            if isempty(rest)
                θ = copy(θ̂)
                θ[k1] = x[i]
                θ[k2] = y[j]
                value = try
                    nll(θ)
                catch err
                    err isa InterruptException && rethrow()
                    throw(ArgumentError("parameter_surface: objective failed at grid ($i, $j): $(typeof(err))"))
                end
                z[i, j] = _profile_plot_deviance(value, nllhat, "parameter_surface", "grid ($i, $j)")
            else
                function obj(u)
                    θ = Vector{eltype(u)}(undef, p)
                    θ[k1] = convert(eltype(u), x[i])
                    θ[k2] = convert(eltype(u), y[j])
                    @inbounds for (t, r) in enumerate(rest)
                        θ[r] = u[t]
                    end
                    return nll(θ)
                end
                grad_u! = if autodiff === :stored && nllgrad !== nothing
                    gfull = zeros(p)
                    function (Gout, u)
                        θ = Vector{Float64}(undef, p)
                        θ[k1] = x[i]
                        θ[k2] = y[j]
                        @inbounds for (t, r) in enumerate(rest)
                            θ[r] = u[t]
                        end
                        nllgrad(gfull, θ)
                        @inbounds for (t, r) in enumerate(rest)
                            Gout[t] = gfull[r]
                        end
                        return Gout
                    end
                else
                    nothing
                end
                result = _profile_optimize_result(obj, ustart, autodiff; (grad!)=grad_u!)
                result.accepted || throw(ArgumentError(
                    "parameter_surface: nuisance solve failed at grid ($i, $j) " *
                    "($(result.method), $(result.reason))",
                ))
                ustart = result.minimizer
                z[i, j] = _profile_plot_deviance(
                    result.value, nllhat, "parameter_surface", "grid ($i, $j)",
                )
            end
        end
    end
    return (x=collect(x), y=collect(y), z=z, k1=k1, k2=k2)
end

function _coef_metadata(fit::DrmFit, k::Int)
    for ((pp, r), (_, nms)) in zip(fit.blocks, fit.coefnames)
        if k in r
            return pp, nms[k - first(r) + 1]
        end
    end
    return error("coefficient index $k is not present in fit metadata")
end

"""
Shared absolute tolerance on the spread `max(ρ12) - min(ρ12)` below which a
residual-correlation vector counts as constant (decision D5, W16D-06-F1). drmTMB's
`corpairs()` uses the same value (`1e-8`) for its `constant` column.
"""
const CORPAIRS_CONSTANT_TOL = 1e-8

"""
    corpairs_data(fit; tol = DRModels.CORPAIRS_CONSTANT_TOL) -> NamedTuple

Summary of the fitted between-response residual correlation for plotting — the
data behind drmTMB's `plot_corpairs`. Returns `(rho = …, constant = …, modelled = …)`:
- `rho` — the per-observation `ρ12 = tanh(Xρ·β̂_ρ)` vector for bivariate models;
  empty for univariate models (no between-response correlation).
- `modelled` — model structure: `true` when the `rho12` formula has more than one
  coefficient (`rho12 ~ x`), whatever the fitted values are. Matches drmTMB's
  `modelled` column.
- `constant` — fitted values: `true` when `max(ρ12) - min(ρ12) <= tol`, so a single
  number `rho[1]` summarises the vector. A `modelled` fit whose fitted values are
  (almost) equal is `modelled = true` and `constant = true`; the estimates are
  unaffected. Matches drmTMB's `constant` column (same default tolerance, `1e-8`).
"""
function corpairs_data(fit::DrmFit; tol::Real = CORPAIRS_CONSTANT_TOL)
    tol >= 0 || throw(ArgumentError("corpairs_data: `tol` must be non-negative; got $tol"))
    haskey(fit.scales, :rho12) || return (rho=Float64[], constant=true, modelled=false)
    ρ = fit.scales[:rho12]
    isempty(ρ) && return (rho=Float64[], constant=true, modelled=false)
    ncoef = 0
    for (pp, r) in fit.blocks
        pp === :rho12 && (ncoef = length(r))
    end
    modelled = ncoef > 1
    constant = (maximum(ρ) - minimum(ρ)) <= tol
    return (rho=ρ, constant=constant, modelled=modelled)
end
