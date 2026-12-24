# Shared checks for confidence levels and bootstrap replicate counts, plus the
# completion / boundary status the percentile routines report. One helper so
# `confint`, `coeftable`, `bootstrap_*`, profile intervals, and the derived
# ratio accessors reject the same bad `level` / `B` with the same message.

"""
    _validate_ci_level(level; what = "") -> Float64

Require `level` to be one finite number in `(0, 1)`. `what` prefixes the error
when a caller wants its own name in the message (`"confint: level must ..."`).
"""
function _validate_ci_level(level; what::AbstractString="")
    prefix = isempty(what) ? "level" : "$(what): level"
    invalid() = ArgumentError(
        "$prefix must be one finite number in (0, 1), got $(repr(level))")
    level isa Real && !(level isa Bool) || throw(invalid())
    value = try
        Float64(level)
    catch err
        err isa InterruptException && rethrow()
        throw(invalid())
    end
    # A valid high-precision level can round to an unusable Float64 endpoint.
    isfinite(value) && 0 < value < 1 || throw(invalid())
    return value
end

"""
    _validate_bootstrap_B(B) -> Int

Require `B` to be an integer ≥ 1 (a whole-valued real such as `1.0` counts).
`Bool` is rejected: `true` would otherwise become `B = 1`.
"""
function _validate_bootstrap_B(B)
    invalid() = ArgumentError("B must be an integer ≥ 1, got $(repr(B))")
    B isa Real && !(B isa Bool) || throw(invalid())
    # Do not round a wide integer through Float64 to check the Int limit.
    # In particular, Float64(typemax(Int)) can itself be out of range.
    count = _exact_bootstrap_count(B)
    count !== nothing && count >= 1 || throw(invalid())
    return count
end

# Conversion and equality can both fail for user-defined Real types.
function _exact_bootstrap_count(value)
    value isa Real && !(value isa Bool) || return nothing
    try
        count = Int(value)
        return (value == count) === true ? count : nothing
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
end

# A percentile interval whose retained draws pile up on a bound is reporting
# the constraint, not the sampling distribution. The cutoffs match the
# calibration used for random-effect SDs (natural scale < 1e-4) and
# correlations (|ρ| > 0.98): at a 5% share the lower endpoint has already
# collapsed onto the bound. Fewer than 20 retained draws is too small for a
# share (one draw of two would read as 50%), so the flag stays silent there.
# Message recorded when a replicate is dropped for non-convergence rather than
# because the refit threw. `failures = :error` aborts only on thrown refits.
const _BOOTSTRAP_UNCONVERGED = "refit did not converge or landed on a degenerate optimum"

const _BOOTSTRAP_SD_BOUNDARY = 1e-4
const _BOOTSTRAP_RHO_BOUNDARY = 0.98
const _BOOTSTRAP_BOUNDARY_SHARE = 0.05
const _BOOTSTRAP_BOUNDARY_MIN_DRAWS = 20

# Log-scale random-effect / structured SDs. Residual and distributional scales
# (`:sigma`, `:sigma1`, `:sigma2`, `:resid`) are regular parameters and are not
# flagged. Cholesky blocks (`:recov`, `:phylocov`) are not one SD or one
# correlation; `_bootstrap_cholesky_boundary_names` unpacks them first.
const _BOOTSTRAP_LOG_SD_PARAMS = (:resd, :sd, :sd_phylo, :resd_mu, :resd_sigma)
const _BOOTSTRAP_ATANH_COR_PARAMS = (:rho12,)

function _bootstrap_share_at_bound(values, pred)
    n = 0
    hits = 0
    for v in values
        v isa Real && !(v isa Bool) && isfinite(v) || continue
        n += 1
        pred(v) && (hits += 1)
    end
    n < _BOOTSTRAP_BOUNDARY_MIN_DRAWS && return false
    return hits / n >= _BOOTSTRAP_BOUNDARY_SHARE
end

function _bootstrap_param_at_boundary(param::Symbol, values)
    if param in _BOOTSTRAP_LOG_SD_PARAMS
        return _bootstrap_share_at_bound(values, v -> exp(v) < _BOOTSTRAP_SD_BOUNDARY)
    end
    if param in _BOOTSTRAP_ATANH_COR_PARAMS
        return _bootstrap_share_at_bound(values, v -> abs(tanh(v)) > _BOOTSTRAP_RHO_BOUNDARY)
    end
    # Natural-scale q=4 among-axis SDs (`sd_*`) and correlations (`cor_*`).
    name = String(param)
    if startswith(name, "sd_")
        return _bootstrap_share_at_bound(values, v -> v < _BOOTSTRAP_SD_BOUNDARY)
    end
    if startswith(name, "cor_")
        # abs(typemin(Int)) overflows; compare the two tails directly.
        return _bootstrap_share_at_bound(values,
            v -> v < -_BOOTSTRAP_RHO_BOUNDARY || v > _BOOTSTRAP_RHO_BOUNDARY)
    end
    return false
end

# Retained-refit floor below which a bootstrap interval is not given (#1650, #1011,
# #1051): the limits are `NaN` and the status is `bootstrap_unavailable`. The rule of
# drmTMB `bootstrap_retained_refit_floor` (drmTMB #2015). Every percentile route
# reads it from here.
function _bootstrap_count(value, name)
    count = _exact_bootstrap_count(value)
    count !== nothing && count >= 0 || throw(ArgumentError(
        "$name must be a nonnegative integer representable as Int, got $(repr(value))"))
    return count
end

function _bootstrap_attempted(used, failed)
    kept = _bootstrap_count(used, "used")
    dropped = _bootstrap_count(failed, "failed")
    dropped <= typemax(Int) - kept || throw(ArgumentError(
        "bootstrap refit counts exceed typemax(Int)"))
    return kept + dropped
end

function _bootstrap_check_used(used, attempted)
    kept = _bootstrap_count(used, "used")
    total = _bootstrap_count(attempted, "attempted")
    kept <= total || throw(ArgumentError("used cannot exceed attempted bootstrap refits"))
    return total
end

_bootstrap_floor(attempted::Integer) = max(10, _bootstrap_count(attempted, "attempted") ÷ 2)

# `B` below the floor can never give an interval, so say it before the refits start.
function _inform_small_bootstrap(B::Integer)
    B = _validate_bootstrap_B(B)
    B < _bootstrap_floor(B) && @info "bootstrap: B = $B cannot give a bootstrap interval: at " *
        "least $(_bootstrap_floor(B)) successful refits are needed, so the limits will be NaN. " *
        "Increase `B`; the default of the `bootstrap_*` functions is 300."
    return nothing
end

function _bootstrap_status(used::Integer, failed::Integer, at_boundary::Bool)
    attempted = _bootstrap_attempted(used, failed)
    used >= _bootstrap_floor(attempted) || return "bootstrap_unavailable"
    at_boundary && return "bootstrap_at_boundary"
    failed > 0 && return "bootstrap_incomplete"
    return "bootstrap"
end

function _warn_bootstrap_boundary(names)
    isempty(names) && return nothing
    @warn "Bootstrap intervals for $(join(names, ", ")) are at a variance-component or correlation boundary. Coverage is unreliable there; resampling does not repair a boundary. The status is `bootstrap_at_boundary`."
    return nothing
end

# A row whose estimate is outside its own percentile interval, or whose SD is itself below the
# boundary cutoff. `sd` maps the row's scale to an SD (`exp` for a log SD). A NaN limit never flags.
function _bootstrap_estimate_outside(row, sd)
    estimate, lower, upper = row.estimate, row.lower, row.upper
    for value in (estimate, lower, upper)
        value isa Real && !(value isa Bool) && isfinite(value) || return false
    end
    lower <= upper || return false
    (estimate < lower || estimate > upper) && return true
    scale = sd(estimate)
    return scale isa Real && !(scale isa Bool) && isfinite(scale) &&
        scale < _BOOTSTRAP_SD_BOUNDARY
end

function _warn_bootstrap_estimate_outside(names)
    isempty(names) && return nothing
    @warn "The estimate of $(join(names, ", ")) lies outside its own bootstrap percentile interval, or its SD is below $(_BOOTSTRAP_SD_BOUNDARY). This happens when a random-effect SD is near its lower limit or when there are few replicates. Do not read the interval as a confidence interval around that estimate."
    return nothing
end

function _warn_bootstrap_incomplete(; status::AbstractString, failed::Integer,
                                    used::Integer, attempted::Integer)
    total = _bootstrap_check_used(used, attempted)
    _bootstrap_attempted(used, failed) == total || throw(ArgumentError(
        "used and failed must sum to attempted bootstrap refits"))
    report = failed > 0 &&
        (status == "bootstrap_incomplete" || status == "bootstrap_at_boundary")
    report || return nothing
    @warn "Bootstrap intervals were computed after dropping $failed of $attempted refits ($used retained). Failed refits are often the hard draws, so the percentile interval can be too narrow or shifted. The status is `$status`, not a clean `bootstrap` interval."
    return nothing
end

# Silent when `B` itself was below the floor: `_inform_small_bootstrap` has said so.
function _warn_bootstrap_unavailable(used::Integer, attempted::Integer)
    _bootstrap_check_used(used, attempted)
    attempted < _bootstrap_floor(attempted) && return nothing
    @warn "No bootstrap interval: only $used of $attempted refits succeeded and at least " *
        "$(_bootstrap_floor(attempted)) are needed (the larger of 10 and half of the refits). " *
        "The limits are NaN and the status is `bootstrap_unavailable`."
    return nothing
end

# The one-line count the R bridge ships with a bootstrap row.
function _bootstrap_refit_message(used::Integer, attempted::Integer)
    _bootstrap_check_used(used, attempted)
    counts = "$used/$attempted successful refits"
    used >= _bootstrap_floor(attempted) && return counts
    return "$counts; need at least $(_bootstrap_floor(attempted)) for an interval"
end

function _finish_bootstrap_status(used::Integer, failed::Integer, boundary_params)
    attempted = _bootstrap_attempted(used, failed)
    status = _bootstrap_status(used, failed, !isempty(boundary_params))
    if status == "bootstrap_unavailable"
        _warn_bootstrap_unavailable(used, attempted)
        return status
    end
    _warn_bootstrap_boundary(boundary_params)
    _warn_bootstrap_incomplete(; status, failed, used, attempted)
    return status
end

# Status for one bridge row. `param === nothing` reports the whole replicate
# set (any boundary parameter in the run). A clean coefficient is not labelled
# `bootstrap_at_boundary` just because a different coefficient pinned.
function _bridge_bootstrap_status(result, param=nothing, coef=nothing)
    bounds = hasproperty(result, :boundary_params) ? result.boundary_params : String[]
    at_boundary = if param === nothing
        !isempty(bounds)
    else
        key = string(param, ":", coef)
        bare = string(param)
        any(n -> n == key || n == bare, bounds)
    end
    failed = hasproperty(result, :failed) ? _bootstrap_count(result.failed, "failed") : 0
    return _bootstrap_status(_bootstrap_count(result.used, "used"), failed, at_boundary)
end
