# optim_minimum_guard.jl — evaluate the objective AT THE MINIMIZER, never trust
# a bare `Optim.minimum(res)` for a REPORTED value or a cross-candidate COMPARISON.
#
# Root cause (Optim.jl v1.13.3, this repo's Manifest; confirmed by a minimal
# reproduction, not inferred): when a line search fails, `perform_linesearch!`
# (src/utilities/perform_linesearch.jl) catches the `LineSearchException`, sets
# `state.alpha = ex.alpha` and returns `false`. `update_state!`
# (src/multivariate/solvers/first_order/l_bfgs.jl) STILL applies that alpha —
# `state.x .= state.x .+ state.alpha .* state.s` — moving the minimizer, but
# then returns `true` to signal failure. The outer loop
# (src/multivariate/optimize/optimize.jl) breaks on that signal BEFORE calling
# `update_g!`, which is what would otherwise refresh the objective/gradient
# cache at the new `state.x`. So `Optim.minimum(res)` can be the value from an
# earlier, REJECTED line-search trial, while `Optim.minimizer(res)` has already
# moved past it. Reproduced directly: an LBFGS fit with a flat (zero-gradient)
# barrier region and an oversized initial step forces "Status: failure (line
# search failed)" with `Optim.minimum(res) == 1e18` (the barrier sentinel)
# while `f(Optim.minimizer(res)) == 9.0` (the true value at the point actually
# returned) — the same pattern found in draft PR #827 (minimizer's loglik
# -296.2228 vs. `Optim.minimum` reading 1e18).
#
# This can ONLY happen when `Optim.converged(res) == false` (a line-search
# failure ends the `optimize` call immediately, so the run cannot also report
# converged), so a value already guarded behind `Optim.converged(res)` does not
# need this helper. Everywhere else that reports or compares the objective must
# re-evaluate it at the minimizer instead.

# Optim owns the minimizer. A callback may use its argument as scratch, or
# retain it between evaluations. In particular, do not hand it a mutable view
# into a result's backing buffer. Preserve scalar minimizers and array axes.
_optim_eval_point(x) = x
_optim_eval_point(x::AbstractArray) = copy(x)
_optim_eval_point(x::SubArray) = deepcopy(x)

# Branch on primal values. ForwardDiff's tie-breaking comparisons must not
# turn equal objective values into a preference for one restart's tangent.
_optim_primal(x) = x
_optim_primal(x::ForwardDiff.Dual) = _optim_primal(ForwardDiff.value(x))

_optim_finite_coordinate(x) = isfinite(_optim_primal(x)) === true
_optim_finite_coordinate(::Nothing) = false
_optim_finite_coordinate(::Missing) = false
_optim_finite_point(x::Number) = _optim_finite_coordinate(x)
_optim_finite_point(x) = all(_optim_finite_coordinate, x)

# A non-finite point is not a candidate, even for an objective that ignores
# the bad coordinate or returns an attractive constant outside its domain.
# Preserve the floating-point working type where it can represent infinity.
_optim_invalid_value(::Type{T}) where {T<:AbstractFloat} = convert(T, Inf)
_optim_invalid_value(::Type{T}) where {T<:ForwardDiff.Dual} = convert(T, Inf)
_optim_invalid_value(::Type) = Inf
_optim_invalid_point(x::Number) = _optim_invalid_value(typeof(x))
_optim_invalid_point(x) = _optim_invalid_value(eltype(x))

"""
    _objective_at_minimizer(f, res)

Evaluate `f` fresh at `Optim.minimizer(res)` instead of trusting
`Optim.minimum(res)`, which can hold the value of an earlier, rejected
line-search trial after a failed line search (see this file's header). Use
this wherever the objective is REPORTED (e.g. as a logLik) or COMPARED across
candidates/restarts. In the converged case the two are identical, so this
changes nothing there.

The callback receives a private copy of an array minimizer. Non-finite
coordinates return positive infinity without calling the objective. Otherwise
return the fresh value unchanged, including its type and any non-finite
failure indication; restart ranking handles those indications explicitly.
"""
function _objective_at_minimizer(f, res)
    x = Optim.minimizer(res)
    _optim_finite_point(x) || return _optim_invalid_point(x)
    return f(_optim_eval_point(x))
end

"""
    _objective_at_minimizer_fg(fg!, res)

As [`_objective_at_minimizer`](@ref), for objectives built with
`Optim.only_fg!(fg!)` / `Optim.NLSolversBase.only_fg!(fg!)`, whose closure has
signature `fg!(F, G, x)`. Calls `fg!(true, nothing, x̂)` at a private copy of
`x̂ = Optim.minimizer(res)` to get the objective value without touching `G`.
"""
function _objective_at_minimizer_fg(fg!, res)
    x = Optim.minimizer(res)
    _optim_finite_point(x) || return _optim_invalid_point(x)
    return fg!(true, nothing, _optim_eval_point(x))
end

"""
    _better_restart(f, res, res2)

Return whichever of the incumbent `res` and the restart `res2` has the lower
finite objective, comparing `f` evaluated FRESH at each `Optim.minimizer`
(never the possibly-stale `Optim.minimum`). A tie or two non-finite values
keep the incumbent `res`. A finite candidate beats any non-finite value.
"""
function _better_restart(f, res, res2)
    # Preserve evaluation order for stateful callbacks: incumbent last.
    candidate = _optim_primal(_objective_at_minimizer(f, res2))
    incumbent = _optim_primal(_objective_at_minimizer(f, res))
    return isfinite(candidate) && (!isfinite(incumbent) || candidate < incumbent) ? res2 : res
end

"""
    drm_optim_converged(res) -> Bool

True only when Optim reports convergence and the gradient criterion fired.

`Optim.converged` is the OR of the x, f, and g criteria. `Optim.Options(g_tol = g_tol)`
leaves the f and x tolerances at 0, so a numerical plateau (two identical successive
values) sets `f_converged` or `x_converged` while the gradient is still large.
That is the defect in DRModels.jl#944. Routes that deliberately stop on `f_reltol`
near a variance boundary are not switched to this predicate.
"""
drm_optim_converged(res) = Optim.converged(res) && Optim.g_converged(res)

"""
    _optim_capped(res) -> Bool

True when the optimizer was stopped by its iteration limit: the limit was reached
and none of Optim's own stopping rules fired on that last iteration. Optim sets
`iteration_limit_reached` whenever the iteration count equals the limit, so a fit
that converges on its last allowed iteration is not capped.
"""
_optim_capped(res) = Optim.iteration_limit_reached(res) && !Optim.converged(res)

# Reserved `schema_cache` key (#1977): the native Optim.jl stopping record from the
# primary fixed-effect optimiser call of a route that records it.
const _OPTIM_TERMINATION_KEY = :__optim_termination__

"""
    _drm_optim_termination(res) -> NamedTuple

Native stopping snapshot from one `Optim.optimize` result: drmTMB-style `code`
(`0` when `drm_optim_converged`, `1` otherwise), Optim's `termination_code` and
`stopped_by`, and the iteration count.
"""
function _drm_optim_termination(res)
    return (code = drm_optim_converged(res) ? 0 : 1,
            termination_code = res.termination_code,
            stopped_by = res.stopped_by,
            iterations = Optim.iterations(res))
end

function _drm_store_optim_termination!(optimizer_cache, res)
    optimizer_cache === nothing && return nothing
    optimizer_cache[][_OPTIM_TERMINATION_KEY] = _drm_optim_termination(res)
    return nothing
end

"""
    _SCALE_RUNOFF_LOG_SPREAD

Unit-free bound on the spread of fitted `log σ_i` across observations used by
[`_scale_runoff`](@ref): `log(1e4)`, i.e. a 10⁴-fold range of fitted scales
(10⁸-fold in variance).

Why 10⁴: it is a judgement threshold, not a derived or calibrated one. It is the
`log(1e4)` spread that DRModels.jl#1059 proposes, taken from drmTMB's native
engine rule, so the two routes can agree. It is far larger than the scale range
of ordinary heteroscedastic data, yet far from floating-point limits, so a fit
beyond it is more often a collapsing scale than a real design. The cost is that a
genuinely well-identified fit with a wider range is also reported as not
converged. Change it here only.
"""
const _SCALE_RUNOFF_RATIO = 1e4
const _SCALE_RUNOFF_LOG_SPREAD = log(_SCALE_RUNOFF_RATIO)

"""
    _scale_runoff(scales) -> Bool

True when the fitted scale has run off toward zero (or infinity) for some
observations (DRModels.jl#1059). `scales` is the fit's `Dict(:sigma => σ_i)`.
The rule is the spread `maximum(log σ) - minimum(log σ)` across observations
exceeding `log(1e4)`; it is invariant to the units of the response (rescaling
`y` shifts every `log σ_i` by the same constant), unlike an absolute log-sigma
bound. A divergent `sigma ~ x` fit (a group whose response is constant, so its
log σ → -∞ while the gradient test still fires) is flagged; a non-finite or
non-positive scale counts as run-off. Callers AND the negation into
`converged`, as the Hessian-finite check already is.
"""
function _scale_runoff(scales)
    σ = get(scales, :sigma, nothing)
    σ === nothing && return false
    σ === missing && return true
    isempty(σ) && return false
    for s in σ
        s isa Real && !(s isa Bool) || return true
        p = _optim_primal(s)
        isfinite(p) && p > 0 || return true
    end
    # Compare the equivalent ratio directly. Subtracting two large logs can
    # misclassify even an exact 10⁴-fold spread after a change of units.
    # Promote before division to avoid narrow-float and integer arithmetic;
    # an overflowing ratio is necessarily beyond the finite cutoff.
    lo, hi = extrema(s -> promote(_optim_primal(s), 1.0)[1], σ)
    return hi / lo > _SCALE_RUNOFF_RATIO
end

import LinearAlgebra

# Unit-free stationarity, the drmTMB #1503 rule. An absolute gradient tolerance
# (Optim's `g_tol = 1e-8`) moves with the predictor units: the same model at
# `x` and at `x * 1000` can stall with `|g|∞` just above 1e-8 while the Newton
# step is a negligible fraction of a standard error. Converged means
#
#     max_i | (H⁻¹ g)_i | / SE_i  ≤  1e-3
#
# with `SE_i = sqrt((H⁻¹)_ii)`. A non-finite Hessian returns false. A Hessian
# that is singular or not positive definite is not usable for that ratio. A saddle (a negative
# eigenvalue) is not a minimum. A singular Hessian falls back to the absolute
# rule `max |g| ≤ 1e-3` on the diagonal-scaled gradient (#1049), which still rejects a runaway and accepts a stall
# that only missed the absolute 1e-8 bar.
const _UNITFREE_SE_TOL = 1e-3
const _UNITFREE_ABS_TOL = 1e-3

# The diagnostic deliberately uses Float64 LAPACK on primal values, not on
# derivative buffers. Copy by iteration rather than assuming one-based axes.
function _unitfree_converged(H::AbstractMatrix, g::AbstractVector)
    n = length(g)
    n > 0 && n == size(H, 1) == size(H, 2) || return false
    gs = Vector{Float64}(undef, n)
    for (i, a) in enumerate(g)
        a isa Real && !(a isa Bool) || return false
        gs[i] = Float64(_optim_primal(a))
        isfinite(gs[i]) || return false
    end
    # A non-finite Hessian is not converged for any caller (#1114, #983).
    # Check after conversion too: a finite BigFloat can overflow Float64.
    Hs = Matrix{Float64}(undef, n, n)
    for (i, a) in enumerate(H)
        a isa Real && !(a isa Bool) || return false
        Hs[i] = Float64(_optim_primal(a))
        isfinite(Hs[i]) || return false
    end
    Hs = _sym_mid.(Hs, Hs')
    # #983: judge singularity on the correlation form D H D, D = diag(H)^(-1/2).
    # The raw eigenvalue ratio moves with the units of each parameter (a mean
    # coefficient at residual SD 1e-4 has curvature 1e8 times that of log σ).
    # The Newton step in SE units is unchanged by this rescaling.
    dH = LinearAlgebra.diag(Hs)
    if all(>(0), dH)
        D = 1 ./ sqrt.(dH)
        Hs = Hs .* (D * D')
        gs = gs .* D
    end
    # #1049: the singular-Hessian fallback judges the gradient in the same
    # scaled units as the Newton test (`gs`, equal to `g` when the diagonal is
    # not positive), so the verdict does not move with parameter units.
    all(isfinite, gs) || return false
    abs_ok = maximum(abs, gs) <= _UNITFREE_ABS_TOL
    # A near-zero diagonal can overflow the scaling products. That is not a
    # usable minimum, so it is not converged.
    all(isfinite, Hs) || return false
    Hs = LinearAlgebra.Symmetric(Hs)
    ev = LinearAlgebra.eigvals(Hs)
    all(isfinite, ev) || return false
    scale = maximum(abs, ev)
    scale == 0 && return abs_ok
    # A negative eigenvalue is a saddle, not a minimum (same bar as the vcov guard).
    minimum(ev) < -_VCOV_RTOL * scale && return false
    minimum(abs, ev) <= _VCOV_RTOL * scale && return abs_ok
    C = LinearAlgebra.cholesky(Hs; check = false)
    LinearAlgebra.issuccess(C) || return abs_ok
    δ = C \ gs
    se2 = LinearAlgebra.diag(C \ Matrix{Float64}(LinearAlgebra.I, n, n))
    worst = 0.0
    for i in 1:n
        isfinite(δ[i]) && isfinite(se2[i]) || return false
        se = sqrt(max(se2[i], 0.0))
        se > 0 || return abs_ok
        worst = max(worst, abs(δ[i]) / se)
    end
    return worst <= _UNITFREE_SE_TOL
end

# MoreThuente throws a plain `ArgumentError("Minimizer not bracketed")` when rounding in the objective
# leaves it without a bracket. Optim handles only `LineSearchException`, so the fit would crash. Report it
# as a failed search with step 0: the fit then stops at its last accepted point, not converged.
struct _GuardedMoreThuente{L}
    search::L
end
_GuardedMoreThuente() = _GuardedMoreThuente(Optim.LineSearches.MoreThuente())
function (ls::_GuardedMoreThuente)(args...)
    try
        return ls.search(args...)
    catch e
        e isa ArgumentError && e.msg == "Minimizer not bracketed" || rethrow()
        throw(Optim.LineSearches.LineSearchException(e.msg, 0.0))
    end
end
