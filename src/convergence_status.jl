# Twin convergence contract with drmTMB (#1554): optimizer, relative-gradient,
# boundary, and Hessian checks apply to prior and ordinary fits. Prior fits use
# the penalized objective; ordinary fits use the data likelihood.
#
#   1  optimiser not finished or unusable objective                         :not_converged
#   2  relative gradient unavailable or above 1e-4                          :not_converged
#   3  likelihood geometry failure                                          :degenerate
#   4  random-effect or residual correlation at its boundary                :boundary
#      (also, Julia only, #969: a `Student()` fit at the Gaussian limit,
#      fitted 1/nu < 1e-3 in every row, when its geometry is ok)
#   5  covariance/Hessian non-positive-definite, invalid SE, inflated SE     :degenerate
#   6  otherwise                                                            :converged
# A skipped Hessian is not evidence of positive definiteness.
#
# The gradient of step 2 and the covariance of step 5 are read in the coordinates of the model
# with centred predictors when a standard error is above the inflated-SE floor or the covariance
# is not positive definite (`_note_status_centring`, #936), but not when a variance is withheld
# (NaN) or the covariance is not usable (`_centred_vcov_usable`). drmTMB does not do this yet.

const _TWIN_INFLATED_SE_FLOOR = 50.0
const _TWIN_INFLATED_SE_RATIO = 1000.0
const _TWIN_RE_SD_BOUNDARY = 1e-4
const _TWIN_LOG_RE_SD_BOUNDARY = log(_TWIN_RE_SD_BOUNDARY)
const _TWIN_RHO12_BOUNDARY = 0.98
const _TWIN_RELATIVE_GRADIENT_TOLERANCE = 1e-4

# One scale-relative stationarity rule, shared with drmTMB
# `drm_convergence_relative_gradient(gradient, par, objective) <= 1e-4`:
#
#     maximum(|g| .* max(1, |θ|)) / max(1, |objective|)
#
# The retired absolute rule `max |g| <= 1e-6` disagrees when `max |g| = 1e-5`,
# every `|θ_i| <= 1` and `|objective| = 100`: this ratio is `1e-7`.
function _scale_relative_gradient(g::AbstractVector, θ::AbstractVector, objective::Real)
    length(g) == length(θ) || return NaN
    all(isfinite, g) && all(isfinite, θ) && isfinite(objective) || return NaN
    return maximum(abs.(g) .* max.(1.0, abs.(θ))) / max(1.0, abs(Float64(objective)))
end

# The bivariate Gaussian ordinary `(1 | p | g)` route fits in internal units (each response centred
# on its seed regression and divided by its own unit, `theta = shift .+ scale .* z`). Its gradient is
# judged in those units: the rule above is not unit-free (`max(1, |θ|)` and `max(1, |objective|)`
# are absolute), and with y1 * 1e6 and y2 * 1e-6 the status of 22 of 120 ML fits changed while the
# estimates were the same. The gradient with respect to `z` is `scale .* g`, and the objective the
# optimiser minimised is the stored one minus a constant. Every other fit is judged as it is.
function _fit_relative_gradient(fit, g::AbstractVector, θ::AbstractVector, objective::Real)
    if _is_biv_ordinary_re_fit(fit) && haskey(fit.ranef, :internal)
        u = fit.ranef.internal
        length(g) == length(θ) == length(u.scale) || return NaN
        return _scale_relative_gradient(g .* u.scale, (θ .- u.shift) ./ u.scale, objective - u.constant)
    end
    # #936: in the coordinates of the model with centred predictors when the fit keeps the map.
    A = _status_centring(fit)
    if A !== nothing && length(g) == length(θ) == size(A, 1)
        return _scale_relative_gradient(A' * g, A \ θ, objective)
    end
    return _scale_relative_gradient(g, θ, objective)
end

function _scale_relative_stationary(g::AbstractVector, θ::AbstractVector, objective::Real)
    relative = _scale_relative_gradient(g, θ, objective)
    return isfinite(relative) && relative <= _TWIN_RELATIVE_GRADIENT_TOLERANCE
end

# drmTMB `drm_standard_errors_from_vcov`: sqrt of each finite, non-negative
# variance; NaN for any other diagonal entry.
function _twin_standard_errors(V::AbstractMatrix)
    size(V, 1) == 0 && return Float64[]
    return [isfinite(v) && v >= 0 ? sqrt(v) : NaN for v in diag(V)]
end

# drmTMB `drm_twin_vcov_positive_definite`: every entry finite and the smallest
# eigenvalue of the symmetric matrix strictly positive. R's
# `eigen(symmetric = TRUE)` reads the lower triangle, hence `:L`.
function _twin_vcov_positive_definite(V::AbstractMatrix)
    (size(V, 1) == 0 || size(V, 1) != size(V, 2)) && return false
    all(isfinite, V) || return false
    ev = eigvals(Symmetric(Matrix{Float64}(V), :L))
    return all(isfinite, ev) && minimum(ev) > 0
end

# #1453, drmTMB `drm_re_sd_reference_scale`: the random-effect SD and inflated-SE rules
# read identity-link location terms (mu, mu1, mu2 of Gaussian, Student, SkewNormal and
# their bivariate fits) as a ratio to sd(y), so the status does not change with the units
# of y. Every other term is already on a link scale and keeps scale 1.
function _twin_response_scale(fit, param::Symbol)
    fit.family isa Union{Gaussian,Student,SkewNormal} || return 1.0
    y = get(fit.obs, param, nothing)
    y === nothing && return 1.0
    observed = filter(isfinite, y)
    s = length(observed) > 1 ? std(observed) : NaN
    return isfinite(s) && s > 0 ? s : 1.0
end

# A `:recov` block is either a mean block `(1 + x | g)`, all on the response scale, or a
# labelled `(1 | p | g)` block shared with `sigma`, whose second axis is on the log scale.
function _twin_recov_spans_sigma(fit)
    any(p -> first(p) === :resd, fit.blocks) && return false
    fit.formula isa DrmFormula || return false
    rhs = get(Dict(fit.formula.forms), :sigma, nothing)
    return rhs !== nothing && occursin("|", string(rhs))
end

function _twin_re_sd_scale(fit, name::AbstractString)
    # Bivariate Gaussian ordinary `(1 | p | g)`: `re_sd` keys `<g>_mu1` and `<g>_mu2`, each in the units
    # of its own response.
    _is_biv_ordinary_re_fit(fit) &&
        return _twin_response_scale(fit, endswith(name, "_mu2") ? :mu2 : :mu1)
    endswith(name, "_logsigma") && return 1.0
    endswith(name, "_slope") && _twin_recov_spans_sigma(fit) && return 1.0
    return _twin_response_scale(fit, :mu)
end

# drmTMB `drm_se_reference_scales`, one scale per coordinate of θ. The raw off-diagonal
# Cholesky coordinates of a location covariance carry the units of their row's response
# too (drmTMB holds correlations there).
function _twin_se_scales(fit)
    scales = ones(length(fit.theta))
    for (p, r) in fit.blocks
        if p in (:mu, :mu1, :mu2)
            scales[r] .= _twin_response_scale(fit, p)
        elseif p === _BIV_RE_GROUP_BLOCK
            # Bivariate ordinary `(1 | p | g)`: [log L11, L21, log L22]; L21 is in the units of mu2.
            scales[r[2]] = _twin_response_scale(fit, :mu2)
        elseif p in (:recov, :phylocov)
            i = findfirst(cn -> first(cn) === p, fit.coefnames)
            i === nothing && continue
            for (k, name) in zip(r, last(fit.coefnames[i]))
                if p === :recov
                    endswith(name, ":L21") && !_twin_recov_spans_sigma(fit) &&
                        (scales[k] = _twin_response_scale(fit, :mu))
                elseif name in ("Sigma_a:L21", "Sigma_a:L31", "Sigma_a:L41")
                    # Row 2 is the mu2 axis; rows 3 and 4 are log-sigma axes.
                    name == "Sigma_a:L21" && (scales[k] = _twin_response_scale(fit, :mu2))
                end
            end
        end
    end
    return scales
end

# Positive definiteness does not change when each coordinate is divided by a positive scale, but the
# eigenvalue test loses it to rounding when the coordinates differ by many orders of magnitude (two
# responses in units 1e9 apart gave variances from 1e-10 to 1e10, and 27 of 60 good fits read
# `:degenerate`). The bivariate ordinary `(1 | p | g)` route is tested on the covariance in the
# units of `_twin_se_scales`; every other fit is tested on its covariance as it is.
function _twin_vcov_for_pd_test(fit, V::AbstractMatrix)
    (_is_biv_ordinary_re_fit(fit) && size(V, 1) == size(V, 2) == length(fit.theta)) || return V
    sc = _twin_se_scales(fit)
    return V ./ (sc * sc')
end

# drmTMB `drm_twin_inflated_se_is_true`. The reference is the median of the
# finite SEs below the floor; when every finite SE is at or above the floor it
# is the smallest finite SE.
function _twin_inflated_se(se::AbstractVector)
    finite_se = filter(isfinite, se)
    isempty(finite_se) && return false
    reference = filter(s -> s < _TWIN_INFLATED_SE_FLOOR, finite_se)
    median_se = isempty(reference) ? minimum(finite_se) : median(reference)
    return any(s -> isfinite(s) && s >= _TWIN_INFLATED_SE_FLOOR &&
                    s >= _TWIN_INFLATED_SE_RATIO * median_se, se)
end

# #1190: the sparse-Laplace routes clamp every random-effect log SD to [-8, 3] and, at the
# floor, report that coordinate with NaN variance and covariances (the Hessian of the other
# parameters is inverted, `_vcov_with_clamped_logsd_fixed`). drmTMB has no floor: the same
# collapsed SD runs on to ~1e-28 and is `:boundary` by rule 8. The Julia floor e^-8 = 3.4e-4
# can never fall under the 1e-4 cut, so a log SD within 1e-3 of the floor counts as at the
# boundary instead, and rules 3 to 5 read the covariance of the remaining coordinates.
# Returns the coordinates in a `:resd` block that sit at the floor with an all-NaN
# covariance row and column.
function _twin_floor_fixed_coords(fit::DrmFit)
    V = fit.vcov
    V isa AbstractMatrix || return Int[]
    (size(V, 1) == size(V, 2) == length(fit.theta)) || return Int[]
    any(p -> first(p) === :resd, fit.blocks) || return Int[]
    return [k for k in _block_range(fit, :resd)
            if fit.theta[k] <= -8.0 + _CLAMP_ACTIVE_TOL &&
               all(isnan, @view(V[k, :])) && all(isnan, @view(V[:, k]))]
end

# Decision D3 (W16D-05-F2): the [-8, 3] log-SD wall is a property of the ROUTE, not of
# every :resd coordinate. The sparse-Laplace routes record the wall values they end on in
# `scales[:optimizer_logsd_bound]` (`_warn_laplace_clamp`); a route that does not bound
# its log SD (the ordinary Gaussian `(1 | g)` route, say) records nothing, so a fitted
# log SD of 4 there is an ordinary interior value, as in drmTMB (which checks only the
# clamp fields it configured). The small-SD test (`_twin_re_sd_below_boundary`, SD below
# 1e-4) is separate and unchanged.
# The marker is written only when a sparse-Laplace route ends on a log-SD wall,
# and the stored numbers are the wall values, not coordinate indices. Presence of
# the key therefore means this route imposed the [-8, 3] bounds. Matching a
# stored value to theta would miss the opposite wall (a recorded -8 with theta
# later at 3).
# The gate is per fit, which matches the coordinates: every sparse-Laplace route that
# records the marker clamps its whole `:resd` block to [-8, 3], and the writer and the
# classifier use the same `_CLAMP_ACTIVE_TOL`, so a wall the old rule counted is recorded.
function _route_records_logsd_bound(fit::DrmFit)
    return haskey(fit.scales, :optimizer_logsd_bound)
end

function _twin_active_logsd_bounds(fit::DrmFit)
    lower = _twin_floor_fixed_coords(fit)
    upper = Int[]
    if any(p -> first(p) === :resd, fit.blocks)
        for i in _block_range(fit, :resd)
            _route_records_logsd_bound(fit) || continue
            if fit.theta[i] <= -8.0 + _CLAMP_ACTIVE_TOL
                push!(lower, i)
            elseif fit.theta[i] >= 3.0 - _CLAMP_ACTIVE_TOL
                push!(upper, i)
            end
        end
    end
    return (lower=unique(lower), upper=unique(upper))
end

# The values drmTMB reads for a Julia-engine fit: `sdpars` is the exponentiated
# `resd_*` block (plus the decoded `recov` pair), which is `re_sd(fit)`, and the
# residual rho12 is `corpairs`. A fit `re_sd` refuses (an `sd(g) ~ x` model)
# contributes no SD, as it contributes no `resd_*` block to drmTMB.
function _twin_re_sd_below_boundary(fit::DrmFit)
    d = try
        re_sd(fit)
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
    direct_keys = Set{Symbol}()
    for (p, r) in fit.blocks
        p === :resd || continue
        nms = first(cn[2] for cn in fit.coefnames if cn[1] === :resd)
        for (j, nm) in enumerate(nms)
            push!(direct_keys, Symbol(nm))
            # Compare the fitted log-SD coordinate directly. Reconstructing
            # `exp(log(boundary))` can round one ulp below the strict public cut.
            fit.theta[r[j]] < _TWIN_LOG_RE_SD_BOUNDARY + log(_twin_re_sd_scale(fit, nm)) &&
                return true
        end
    end
    return any(kv -> !(first(kv) in direct_keys) &&
                     isfinite(last(kv)) &&
                     last(kv) < _TWIN_RE_SD_BOUNDARY * _twin_re_sd_scale(fit, String(first(kv))),
               pairs(d))
end

function _twin_rho12_values(fit::DrmFit)
    r = corpairs(fit)
    return r isa AbstractVector ? collect(Float64, r) : Float64[]
end

# A `:recov` block that holds one `g:atanh_rho` coordinate (the Poisson / NegBinomial2 / Binomial
# q = 2 labelled routes, including SD-regression and spatial fits that `vc` refuses). The
# correlation the likelihood used is `_Q2_RHO_BOUND * tanh(theta)` (the Binomial SD route uses
# `tanh`, at most 1e-6 away). Returns `(name, rho)` pairs;
# the cut-off is the same 0.98 as every other correlation (drmTMB `rho_boundary`, R/check.R).
function _twin_recov_correlations(fit)
    out = Tuple{String,Float64}[]
    for (p, r) in fit.blocks
        p === :recov || continue
        i = findfirst(cn -> cn[1] === :recov, fit.coefnames)
        i === nothing && continue
        nms = fit.coefnames[i][2]
        (length(nms) == 1 && length(r) == 1 && endswith(nms[1], ":atanh_rho")) || continue
        push!(out, (nms[1], _Q2_RHO_BOUND * tanh(fit.theta[first(r)])))
    end
    return out
end

# `(name, kind)` for each coordinate the `:boundary` rule reads as sitting on its boundary.
# Only the `:recov` correlation coordinate is reported here (kind `:rho`, drmTMB's term).
function _twin_boundary_params(fit::DrmFit)
    return [(string("recov:", nm), :rho) for (nm, r) in _twin_recov_correlations(fit)
            if isfinite(r) && abs(r) > _TWIN_RHO12_BOUNDARY]
end

# drmTMB `temporal_boundary`: OU decay, AR1 phi, residual SD ratio or temporal SD at an
# interpretability limit (`_temporal_boundary`, the rules `check_drm` reports).
function _twin_temporal_boundary(fit::DrmFit)
    found = try
        _temporal_boundary(fit)
    catch err
        err isa InterruptException && rethrow()
        return false
    end
    return found !== nothing && !isempty(found)
end

function _twin_re_correlation_values(fit::DrmFit)
    covariances = try
        vc(fit)
    catch err
        err isa InterruptException && rethrow()
        return Float64[]
    end
    correlations = Float64[]
    for Σ in values(covariances)
        Σ isa AbstractMatrix && size(Σ, 1) == size(Σ, 2) && size(Σ, 1) > 1 || continue
        append!(correlations, _covariance_correlations(Σ))
    end
    return correlations
end

function _covariance_correlations(Σ::AbstractMatrix)
    sd = sqrt.(max.(diag(Σ), 0.0))
    return Float64[(den = sd[i] * sd[j]; den > 0 ? Σ[i, j] / den : NaN)
                   for i in 1:(length(sd) - 1) for j in (i + 1):length(sd)]
end

"""
    convergence_status(fit) -> Symbol

Classify a fit as `:converged`, `:not_converged`, `:boundary`, or `:degenerate`.
The optimizer and relative-gradient checks use the objective actually fitted:
the penalized objective for MAP fits and the data objective otherwise.

1. `:not_converged` unless the optimizer finished and the objective is finite.
2. `:not_converged` when the (projected, at an identified active bound)
   relative gradient is unavailable or exceeds `1e-4`.
3. `:degenerate` when a geometry screen fires: a Poisson or NegBinomial2
   fixed-effect MLE that does not exist (#1109), a fixed-effect-only Binomial
   fit with (quasi-)complete separation (#1186; drmTMB `binomial_separation`),
   a fixed-effect-only CumulativeLogit fit with (quasi-)complete separation (#1221),
   a fixed-effect-only BetaBinomial fit with (quasi-)complete separation (#1220),
   a Gaussian residual-scale collapse, or an aliased fixed-effect column.
4. `:boundary` only when a random-effect SD is below `1e-4` (as a ratio to
   `sd(y)` for the location of `Gaussian`, `Student` and `SkewNormal` fits), a residual or
   random-effect correlation has absolute value above `0.98`, a `temporal()`
   parameter is at an interpretability limit (drmTMB `temporal_boundary`), a random-
   effect log SD reaches the sparse-Laplace floor near `-8`, or the zero-mass linear
   predictor of a zero-inflated or hurdle count fit with `(1 | g)` reaches 15 in absolute
   value in some row while the fit is otherwise valid (#1470; DRModels.jl only), and the
   fitted objective is stationary. At a true active optimizer bound, stationarity uses
   the projected score and lower/upper KKT sign condition. A wrong bound sign
   is `:not_converged`; an unresolvable active coordinate is `:degenerate`.
5. `:degenerate` unless the covariance/Hessian is positive definite, standard
   errors are finite, and no standard error exceeds 50 and 1000 times the
   median of standard errors below 50 (or the smallest standard error when
   none is below 50). Location standard errors of those three families are divided
   by `sd(y)` first. When a standard error exceeds 50, or the covariance is not
   positive definite, this step and the gradient of step 2 are read for the same
   model with every numeric predictor centred, so an uncentred `year + year^2` has the
   status of the centred fit at the same optimum (#936; DRModels.jl only, drmTMB reads them
   as they are). They are read as they are when a standard error is withheld (`NaN`) or
   rounding leaves no usable covariance (`year^2` over three years near 2000).
6. `:converged` otherwise.

A q=2 structured REML fit whose final finite-difference gradient replaced a
non-finite probe with 0 is `:boundary` before these rules run (refs #946).
That 0 is not a real score, so it is not treated as stationarity.

A skipped or unavailable Hessian is not evidence of positive definiteness.
For a prior fit the penalized Hessian determines convergence. The
unpenalized Hessian is reported separately by [`check_drm`](@ref) to identify
parameters held by prior curvature.

[`is_converged`](@ref) and [`converged`](@ref) are `true` only for
`:converged`. The raw optimiser flag is `fit.converged`.
"""
function _diagnostic_objective(nll::_AGHQDiagnosticObjective)
    snapshot = copy(nll.bcache)
    return θ -> nll.diagnostic(θ, copy(snapshot))
end
_diagnostic_objective(nll) = nll

function _fit_objective_gradient(fit::DrmFit)
    nll = fit.nll
    nll === nothing && return nothing
    θ = Vector{Float64}(fit.theta)

    if nll isa _FitObjectiveGradient
        g = zeros(length(θ))
        try
            nll.gradient!(g, θ)
            all(isfinite, g) && return g
        catch err
            err isa InterruptException && rethrow()
        end
        return nothing
    end

    if nll isa LocScaleObjective
        perm = _ls_recov_perm(nll)
        g = zeros(length(θ))
        g[perm] = _ls_objective_gradient(nll, θ[perm])
        return all(isfinite, g) ? g : nothing
    end

    objective = _diagnostic_objective(nll)
    if fit.nllgrad !== nothing
        g = zeros(length(θ))
        try
            fit.nllgrad(g, θ)
            all(isfinite, g) && return g
        catch err
            err isa InterruptException && rethrow()
        end
    end
    try
        g = ForwardDiff.gradient(objective, θ)
        all(isfinite, g) && return Vector{Float64}(g)
    catch err
        err isa InterruptException && rethrow()
    end

    # Some exact Float64 objectives are not dual-number safe. A central
    # difference of the same objective keeps stationarity as a live gate.
    return _central_difference_gradient(objective, θ)
end

# `nothing` when any probe is not finite: a failed probe is not a zero score.
function _central_difference_gradient(objective, θ::AbstractVector)
    g = zeros(length(θ))
    for i in eachindex(θ)
        step = 1e-5 * max(abs(θ[i]), 1.0)
        xp = copy(θ); xm = copy(θ)
        xp[i] += step; xm[i] -= step
        fp = try Float64(objective(xp)) catch err
            err isa InterruptException && rethrow(); NaN
        end
        fm = try Float64(objective(xm)) catch err
            err isa InterruptException && rethrow(); NaN
        end
        g[i] = (fp - fm) / (2step)
    end
    return all(isfinite, g) ? g : nothing
end

function _relative_objective_gradient(fit::DrmFit)
    nll = fit.nll
    nll === nothing && return NaN
    θ = Vector{Float64}(fit.theta)
    g = fit.estim_method === :MAP ? _map_objective_gradient(fit) : _fit_objective_gradient(fit)
    g === nothing && return NaN
    # Some REML fitters keep the full ML objective in `fit.nll` for profile
    # inference, while the optimizer targeted the profiled restricted objective.
    # Their callback carries the actual fitting objective as well as its score.
    objective_fn = nll isa _FitObjectiveGradient ? nll.objective : _public_order_objective(_diagnostic_objective(nll))
    objective = try
        fit.estim_method === :MAP ? _map_objective_nll(fit, θ) : Float64(objective_fn(θ))
    catch err
        err isa InterruptException && rethrow()
        return NaN
    end
    isfinite(objective) && all(isfinite, θ) || return NaN
    return _fit_relative_gradient(fit, g, θ, objective)
end

struct _FitObjectiveGradient{F,G,P}
    objective::F
    gradient!::G
    profile_objective::P
end

(fg::_FitObjectiveGradient)(θ) = fg.profile_objective(θ)

function _fit_convergence_status(;
    optimizer_ok::Bool,
    objective_ok::Bool,
    relative_gradient::Real,
    geometry_ok::Bool,
    at_boundary::Bool,
    boundary_kkt_valid::Union{Nothing,Bool}=nothing,
    hessian_pd::Bool,
    standard_errors_ok::Bool,
    inflated_se::Bool,
)
    (!optimizer_ok || !objective_ok) && return :not_converged
    if at_boundary
        boundary_kkt_valid === false && return :not_converged
        boundary_kkt_valid === nothing && return :degenerate
        (!isfinite(relative_gradient) ||
         relative_gradient > _TWIN_RELATIVE_GRADIENT_TOLERANCE) && return :not_converged
        return :boundary
    end
    (!isfinite(relative_gradient) ||
     relative_gradient > _TWIN_RELATIVE_GRADIENT_TOLERANCE) && return :not_converged
    !geometry_ok && return :degenerate
    (!hessian_pd || !standard_errors_ok || inflated_se) && return :degenerate
    return :converged
end

# KKT signs for a minimised objective: at a lower bound a valid score is
# non-negative; at an upper bound it is non-positive. Project valid active
# scores to zero so the remaining relative-gradient check applies to free
# coordinates only. `nothing` means the active constraint could not be mapped.
function _projected_kkt_gradient(g::AbstractVector, lower::AbstractVector{<:Integer},
                                 upper::AbstractVector{<:Integer}; tol::Real=1e-6)
    all(isfinite, g) || return nothing
    isempty(intersect(lower, upper)) || return nothing
    all(i -> 1 <= i <= length(g), lower) || return nothing
    all(i -> 1 <= i <= length(g), upper) || return nothing
    all(i -> g[i] >= -tol, lower) || return false
    all(i -> g[i] <= tol, upper) || return false
    pg = Float64.(g)
    for i in lower
        pg[i] = min(pg[i], 0.0)
    end
    for i in upper
        pg[i] = max(pg[i], 0.0)
    end
    return pg
end

function _boundary_constraint_indices(fit::DrmFit)
    bounds = _twin_active_logsd_bounds(fit)
    # `cond_logsd_wall` records an inner conditional-mode clamp. It is a true
    # active constraint, but it does not identify an outer theta coordinate;
    # do not mistake a separate :resd optimizer bound for a map of this wall.
    cond_wall_unmapped = haskey(fit.scales, :cond_logsd_wall)
    return (lower=bounds.lower, upper=bounds.upper,
            active=!isempty(bounds.lower) || !isempty(bounds.upper),
            known=!cond_wall_unmapped)
end

function _relative_projected_gradient(fit::DrmFit, g, constraints)
    constraints.known || return NaN
    pg = _projected_kkt_gradient(g, constraints.lower, constraints.upper)
    pg === nothing && return NaN
    pg === false && return Inf
    objective_fn = fit.nll isa _FitObjectiveGradient ? fit.nll.objective : _public_order_objective(_diagnostic_objective(fit.nll))
    objective = try
        fit.estim_method === :MAP ? _map_objective_nll(fit, fit.theta) : Float64(objective_fn(fit.theta))
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        NaN
    end
    isfinite(objective) || return NaN
    return _fit_relative_gradient(fit, pg, fit.theta, objective)
end

# Check curvature only when requested for a fit that deliberately skipped SEs.
# The covariance is temporary and is not attached to the returned fit.
function _twin_objective_curvature(fit::DrmFit)
    fit.nll === nothing && return nothing
    try
        objective = fit.estim_method === :MAP ? t -> _map_objective_nll(fit, t) :
            _public_order_objective(_diagnostic_objective(fit.nll))
        H = try
            ForwardDiff.hessian(objective, fit.theta)
        catch err
            err isa InterruptException && rethrow()
            # Nested Laplace objectives may not support dual numbers. In that
            # case, differentiate their analytic score numerically instead.
            score! = fit.nll isa LocScaleObjective ? _ls_public_score(fit.nll) : fit.nllgrad
            (fit.estim_method === :MAP || score! === nothing) && return nothing
            _finite_hessian_from_gradient(score!, fit.theta; require_pd=false)
        end
        all(isfinite, H) || return nothing
        F = cholesky(Symmetric(Matrix{Float64}(H)); check=false)
        isposdef(F) || return (positive_definite=false, finite_se=false, inflated_se=false)
        V = inv(F)
        se = _twin_standard_errors(V)
        return (positive_definite=true, finite_se=!isempty(se) && all(isfinite, se),
                inflated_se=_twin_inflated_se(se))
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
end

"""
    convergence_status(fit::DrmFit) -> Symbol

Classify a fitted model as `:converged`, `:not_converged`, `:boundary`, or
`:degenerate` using optimizer completion, objective gradient, parameter
boundaries, fit geometry, and Hessian-based uncertainty checks. When a prior is
active, the status checks the penalized fit objective. Use [`is_converged`](@ref)
for the corresponding Boolean predicate. The raw optimizer flag is available
as `fit.converged`. A [`Student`](@ref) fit (univariate or bivariate) whose fitted
degrees of freedom exceed `1000` in every row (`1/nu < 1e-3`, the Gaussian limit) is
`:boundary` instead of `:converged`; a fit already `:not_converged` or `:degenerate`
keeps that status. If standard errors were skipped, this check evaluates the
objective Hessian when available; it does not add standard errors to the fit.
This curvature check can be expensive for models with many parameters.

The low-level fitters `fit_coevolution`, `fit_coevolution_q2_residual`,
`fit_q4_sparse_tmb` and `fit_q4_sparse_fisherz` return a `NamedTuple`,
whose `status` field holds the result of the same rules.
"""
function convergence_status(fit::DrmFit)
    objective = NaN
    if fit.nll !== nothing
        objective = try
            fit.estim_method === :MAP ? _map_objective_nll(fit, fit.theta) : Float64(_public_order_objective(_diagnostic_objective(fit.nll))(fit.theta))
        catch err
            err isa InterruptException && rethrow()
            NaN
        end
    end
    objective_ok = isfinite(objective) && !fit.failed   # `failed` covers a non-finite loglik
    # q=2 structured REML: a non-finite finite-difference probe was filled with
    # 0, which is not a score. Report that fit as `:boundary` (refs #946).
    # The raw optimiser flag stays `fit.converged`.
    if objective_ok && haskey(fit.scales, :reml_fd_zero_fill)
        return :boundary
    end
    active_bounds = _twin_active_logsd_bounds(fit)
    penalized = fit.estim_method === :MAP
    geometry_ok = penalized || (fit.geometry === :ok && _nondegenerate_fit(fit))
    at_boundary = haskey(fit.scales, :cond_logsd_wall) ||
        haskey(fit.scales, :zi_eta_boundary) ||   # #1470, `_zi_re_restarts`
        !isempty(active_bounds.lower) || !isempty(active_bounds.upper) ||
        _twin_re_sd_below_boundary(fit) || _twin_temporal_boundary(fit) ||
        any(r -> isfinite(r) && abs(r) > _TWIN_RHO12_BOUNDARY,
            vcat(_twin_rho12_values(fit), _twin_re_correlation_values(fit),
                 last.(_twin_recov_correlations(fit)))) ||
        # #969: the likelihood is flat in the nu coefficients there, so there is no
        # interior optimum and no valid Wald SE. A failed geometry stays `:degenerate`.
        (geometry_ok && _student_all_gaussian_limit(fit))
    constraints = at_boundary ? _boundary_constraint_indices(fit) : nothing
    gradient = at_boundary ? _map_objective_gradient(fit) : nothing
    relative_gradient = at_boundary ?
        (gradient === nothing ? NaN : _relative_projected_gradient(fit, gradient, constraints)) :
        _relative_objective_gradient(fit)

    V = fit.vcov
    # #936: read as the covariance of the model with centred predictors when the fit keeps the map.
    A = _status_centring(fit)
    A === nothing || (V = _centred_vcov(V, A))
    se = V isa AbstractMatrix ? _twin_standard_errors(V) : Float64[]
    hessian_pd = V isa AbstractMatrix && _twin_vcov_positive_definite(_twin_vcov_for_pd_test(fit, V))
    standard_errors_ok = !isempty(se) && all(isfinite, se)
    inflated_se = length(se) == length(fit.theta) ?
        _twin_inflated_se(se ./ _twin_se_scales(fit)) : _twin_inflated_se(se)
    report = fit.control_info
    if report isa DRMControlReport && report.se in (:discarded, :skipped)
        curvature = report.se === :discarded ? report.discarded_curvature : _twin_objective_curvature(fit)
        if curvature !== nothing
            hessian_pd = curvature.positive_definite
            # No standard errors are reported for this fit, so the inflated-SE
            # diagnostic does not apply. Curvature itself must still be valid.
            standard_errors_ok = curvature.finite_se
            inflated_se = false
        end
    end
    status = _fit_convergence_status(
        optimizer_ok=fit.converged,
        objective_ok=objective_ok,
        relative_gradient=relative_gradient,
        geometry_ok=geometry_ok,
        at_boundary=at_boundary,
        boundary_kkt_valid=at_boundary ? (gradient === nothing || constraints === nothing || !constraints.known ? nothing :
            (!constraints.active ? true :
             (_projected_kkt_gradient(gradient, constraints.lower, constraints.upper) === false ? false : true))) : nothing,
        hessian_pd=hessian_pd,
        standard_errors_ok=standard_errors_ok,
        inflated_se=inflated_se,
    )
    # DRModels-only (#969, #937; drmTMB has no counterpart): a `Student` fit whose fitted
    # degrees of freedom are at the Gaussian limit (1/nu < 1e-3 in every row) is
    # not an interior optimum. The likelihood is flat in the nu coordinate, the Hessian is
    # singular there, and the pseudo-inverse can report a variance of ~0, which passes every
    # Wald check above. This rule only ever turns `:converged` into `:boundary`.
    return (status === :converged && _student_all_gaussian_limit(fit)) ? :boundary : status
end

# The status of a fit returned as a `NamedTuple` by an engine called directly
# (`fit_coevolution`, `fit_coevolution_q2_residual`, `fit_q4_sparse_tmb`,
# `fit_q4_sparse_fisherz`), under the rule `convergence_status` applies to a `drm` fit
# (#946). The engine's own `converged` flag and stopping rules are not changed.
#
# `gradient` and `hessian` belong to the summed negative log-likelihood at `θ` and return
# `nothing` when they cannot be computed. The Hessian is the expensive part, so it is asked
# for only when the earlier checks pass. `Λ` is the random-effect covariance; one too close
# to singular (`_q2_lambda_admissible`) counts as an optimiser failure, as on the `drm`
# routes (#509).
function _engine_fit_status(gradient, hessian, θ::AbstractVector; optimizer_ok::Bool,
                            loglik::Real, Λ::AbstractMatrix, rho12 = Float64[])
    finished = optimizer_ok && isfinite(loglik) && all(isfinite, θ) &&
        _q2_lambda_admissible(Λ)
    finished || return :not_converged
    g = gradient(θ)
    relative_gradient = g === nothing ? NaN : _scale_relative_gradient(g, θ, loglik)
    at_boundary = any(<(_TWIN_RE_SD_BOUNDARY), sqrt.(max.(diag(Λ), 0.0))) ||
        any(r -> isfinite(r) && abs(r) > _TWIN_RHO12_BOUNDARY,
            vcat(_covariance_correlations(Λ), collect(Float64, rho12)))
    needs_hessian = !at_boundary && isfinite(relative_gradient) &&
        relative_gradient <= _TWIN_RELATIVE_GRADIENT_TOLERANCE
    H = needs_hessian ? hessian(θ) : nothing
    V = H === nothing || !all(isfinite, H) ? fill(NaN, length(θ), length(θ)) :
        _inverse_units_free(H)
    se = _twin_standard_errors(V)
    return _fit_convergence_status(; optimizer_ok = true, objective_ok = true,
        relative_gradient, geometry_ok = true, at_boundary,
        boundary_kkt_valid = true,      # no coordinate of `θ` has an optimizer bound
        hessian_pd = _twin_vcov_positive_definite(V),
        standard_errors_ok = all(isfinite, se), inflated_se = _twin_inflated_se(se))
end

"""
    is_converged(fit) -> Bool

`true` exactly when [`convergence_status`](@ref)`(fit) === :converged`, as in
drmTMB. A `false` here means the reported estimates or standard errors should
not be taken as an interior, identified optimum.

This is stricter than the raw `fit.converged` flag, which only says that the
optimiser's own test was met. The Gaussian log-likelihood is unbounded as the
residual scale goes to zero: with one row per group a structured random effect
can interpolate the data, so `sigma` collapses and the objective runs away.
A one-row-per-species phylogenetic fit produced `sd_phylo = 22980`,
`sigma = 7.5e-15`, `loglik = 6.8e13` with `fit.converged = true`, and 25% of
parametric-bootstrap replicates in that example reached such a point. Since
FX3b, a fit with a variance component or residual correlation at its boundary
(`:boundary`) is also `false` here.
"""
is_converged(fit::DrmFit) = convergence_status(fit) === :converged

"""
    converged(fit) -> Bool

The same predicate as [`is_converged`](@ref), under the name drmTMB also
exports. The raw optimiser flag is `fit.converged`.
"""
converged(fit) = is_converged(fit)   # untyped: the joint missing-data wrappers forward `is_converged`

# The optimiser flag AND the degeneracy bar: `is_converged` before FX3b. Kept for
# the callers where a `:boundary` optimum is still a usable fit (bootstrap and
# profile refits, frozen margins, heritability, the bridge's `converged` key).
_converged_nondegenerate(fit::DrmFit) = fit.converged && _nondegenerate_fit(fit)

# The bootstrap's refit gate (#1570): also drops a separated binomial refit, whose
# estimates ran off to infinity while the optimiser reported success. The same holds
# for a separated Beta-binomial or cumulative-logit refit (#1220, #1221), which is
# returned as a fit since the non-finite Hessian stopped being an error. Boundary
# refits are kept (FX3b). The untyped methods serve the joint missing-data fits.
_bootstrap_refit_ok(fit) = _converged_nondegenerate(fit)
_bootstrap_refit_ok(fit::DrmFit) =
    !_bootstrap_separation_fit(fit) && _converged_nondegenerate(fit)

# Also decides the seed-fit warning of the bootstrap.
_bootstrap_separation_fit(fit) = false
_bootstrap_separation_fit(fit::DrmFit) =
    fit.geometry in (:binomial_separation, :betabinomial_separation, :ordinal_separation)
