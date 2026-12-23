import Tables

# finite_inputs.jl — one front-door check for non-finite model inputs, and the
# converged-flag backstop that every DrmFit constructor applies.
#
# Responses, predictors, weights, offsets and coordinates used to reach a
# fitter and come back as a DrmFit with a non-finite log-likelihood or
# coefficient and `converged = true` (#1009 temporal, #1012 spatial coords,
# #1019 Student random intercept, #1021 associate_pairs). Every formula route
# builds its response and design through `_coerce_response_column` / `_design`,
# which call `_require_finite_inputs`. Routes that never build a design
# (raw-array mixed fits, the q2 bridge, `associate_pairs`, and every spatial
# distance builder) call the same function themselves.

"""
    _require_finite_inputs(; response=nothing, predictors=nothing,
                           weights=nothing, offset=nothing, coords=nothing,
                           response_allow_missing=true, context="drm")

Reject non-finite inputs before a fit or a staged association.

`response` is `(values, name)`. `missing` and `NaN` are the observed-rows
pattern and are allowed when `response_allow_missing` is true; `Inf` and
`-Inf` are never a missing value. `predictors` is `(matrix_or_column, names)`
and rejects every non-finite entry, naming the column. `weights`, `offset`
and `coords` are arrays; a non-finite entry names that argument and the first
offending index.

`context` is the leading word of the `ArgumentError` (`"drm"`,
`"associate_pairs"`, …).
"""
function _require_finite_inputs(; response=nothing, predictors=nothing,
                                weights=nothing, offset=nothing, coords=nothing,
                                response_allow_missing::Bool=true,
                                observed=nothing,
                                context::AbstractString="drm")
    response === nothing || _require_finite_response(response[1], response[2];
        allow_missing=response_allow_missing, context=context)
    predictors === nothing || _require_finite_predictors(predictors[1], predictors[2];
        context=context, observed=observed)
    weights === nothing || _require_finite_array(weights, "weights"; context=context)
    offset === nothing || _require_finite_array(offset, "offset"; context=context)
    coords === nothing || _require_finite_array(coords, "coords"; context=context)
    return nothing
end

# A row whose response is missing or NaN is dropped before the fit. A non-finite
# predictor on that row must not be an error (#1045 review, case F). `observed`
# is the response mask; `nothing` checks every row (weights, offsets, coords,
# and a prediction table that has no response).
function _skip_unobserved_row(observed, i)::Bool
    observed === nothing && return false
    i isa Integer || return false
    1 <= i <= length(observed) || return false
    return !observed[i]
end

# `missing` / `NaN` may mark an unobserved response. `Inf` may not.
function _input_offender(x; allow_missing::Bool)
    if x === missing
        return allow_missing ? nothing : "missing"
    end
    x isa AbstractFloat && isnan(x) && return allow_missing ? nothing : "NaN"
    x isa Real || return nothing
    xf = Float64(x)
    return isfinite(xf) ? nothing : string(xf)
end

function _require_finite_response(values, name; allow_missing::Bool, context::AbstractString)
    for (i, x) in pairs(values)
        bad = _input_offender(x; allow_missing=allow_missing)
        bad === nothing && continue
        hint = allow_missing ?
            " missing and NaN mark an unobserved response and are omitted; Inf is not a missing value." :
            ""
        throw(ArgumentError(
            "$context: response `$name` contains a non-finite value ($bad) at row $i.$hint"))
    end
    return nothing
end

# drmTMB 0.8.1 wording for a missing mean-formula predictor in `newdata`, minus
# the R-only `{.pkg emmeans}` hint (Shinichi, 1 Dec 2026).
_predict_missing_required_predictor_msg(col) =
    "New prediction data contains missing value for required predictor `$col`. " *
    "ℹ Supply complete prediction rows before calling `predict()`."

function _require_finite_predictors(values, names; context::AbstractString, observed=nothing)
    if values isa AbstractVector
        label = names isa AbstractString ? names : (isempty(names) ? "predictor" : string(first(names)))
        _require_finite_array(values, label; context=context, kind="predictor", observed=observed)
        return nothing
    end
    values isa AbstractMatrix || return nothing
    ncol = size(values, 2)
    for j in 1:ncol
        label = if names isa AbstractString
            ncol == 1 ? names : "$names column $j"
        elseif names isa AbstractVector && j <= length(names)
            string(names[j])
        else
            "column $j"
        end
        for i in 1:size(values, 1)
            _skip_unobserved_row(observed, i) && continue
            bad = _input_offender(values[i, j]; allow_missing=false)
            bad === nothing && continue
            context == "predict" && bad == "missing" &&
                throw(ArgumentError(_predict_missing_required_predictor_msg(label)))
            throw(ArgumentError(
                "$context: predictor `$label` contains a non-finite value ($bad) at row $i."))
        end
    end
    return nothing
end

# A coordinate table (a column table, a DataFrame, a vector of rows) is not an
# AbstractArray, so the old early return skipped it and `Matrix{Float64}` later
# kept the NaN. Materialise a table and check that. Anything else that is not
# an array is left to the caller (a scalar offset is not a coordinate table).
function _finite_check_values(values)
    values isa AbstractArray && return values
    Tables.istable(values) || return nothing
    return Tables.matrix(values)
end

function _require_finite_array(values, argument; context::AbstractString="drm",
                               kind::AbstractString="", observed=nothing)
    values = _finite_check_values(values)
    values === nothing && return nothing
    prefix = kind == "" ? "`$argument`" : "$kind `$argument`"
    if ndims(values) == 1
        for (i, x) in pairs(values)
            _skip_unobserved_row(observed, i) && continue
            bad = _input_offender(x; allow_missing=false)
            bad === nothing && continue
            if context == "predict" && bad == "missing" && kind == "predictor"
                throw(ArgumentError(_predict_missing_required_predictor_msg(argument)))
            end
            throw(ArgumentError(
                "$context: $prefix contains a non-finite value ($bad) at row $i."))
        end
        return nothing
    end
    for I in CartesianIndices(values)
        _skip_unobserved_row(observed, I[1]) && continue
        bad = _input_offender(values[I]; allow_missing=false)
        bad === nothing && continue
        loc = ndims(values) == 2 ? "row $(I[1]), column $(I[2])" : "index $I"
        throw(ArgumentError(
            "$context: $prefix contains a non-finite value ($bad) at $loc."))
    end
    return nothing
end

"""
    _require_finite_data_column(data, name; label = string(name))

Named check for a covariate read straight from `data` (a random-slope column,
a `meta_V` variance, a failures column) rather than through the fixed-effect
design. The `ArgumentError` names `label` and the first offending row.
"""
function _require_finite_data_column(data, name::Symbol; label::AbstractString=string(name),
                                     context::AbstractString="drm")
    _require_finite_inputs(; predictors=(_table_column(data, name), label), context=context)
    return nothing
end

# User-supplied relatedness / phylogenetic covariance. Checked before
# `Matrix{Float64}` so a table-shaped `K` or `A` cannot skip the finite test.
function _finite_user_matrix(M, name::AbstractString)
    _require_finite_array(M, name)
    return Matrix{Float64}(M)
end

# Failed-fit markers. A failed objective evaluation returns nll = 1e18 exactly, so a
# fit that ends there stores a log-likelihood of -1e18 (a penalty or a constant term
# may be added to it, hence the 1e9 band); `associate_pairs` used to store
# `-prevfloat(Inf)` (`-floatmax`). Only these values and a non-finite log-likelihood
# mean failure. A log-likelihood is not failed for being large: prior weights near
# 1e15 give a valid one below -1e15 (#1769). `DrmFit` records the verdict in `failed`.
const _FAILED_OBJECTIVE = 1e18
function _loglik_is_sentinel(loglik)::Bool
    ll = try
        Float64(loglik)
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return true
    end
    return !isfinite(ll) || abs(ll + _FAILED_OBJECTIVE) <= 1e-9 * _FAILED_OBJECTIVE ||
        ll <= -floatmax(Float64) / 2
end

# A log-likelihood that must not reach the user: a sentinel or non-finite value, or a
# runaway magnitude (>= 1e15 in either sign) on a fit that did not converge (a Gaussian
# q2 fit with a covariate scaled by 1e6 stored +3.6e76). A converged fit with a large
# positive log-likelihood is left alone.
function _loglik_is_failed(loglik, converged)::Bool
    _loglik_is_sentinel(loglik) && return true
    return converged === false && abs(Float64(loglik)) >= 1e15
end

# The value `show` and `summary` print: NaN, not the sentinel, for a failed fit (no warning:
# printing a fit must not spam).
_display_loglik(fit) = fit.failed ? NaN : fit.loglik

function _coefficients_finite(theta)::Bool
    for x in theta
        isfinite(x) || return false
    end
    return true
end

"""
    _report_converged(converged, loglik, theta) -> Bool

Optimiser flag cleared when the stored log-likelihood is non-finite or a
failed-fit sentinel (`-1e18` or `-floatmax`), or when any coefficient is non-finite. Every `DrmFit` constructor uses this, and
[`is_converged`](@ref) agrees on the same two conditions.
"""
function _report_converged(converged, loglik, theta)::Bool
    converged || return false
    _loglik_is_sentinel(loglik) && return false
    _coefficients_finite(theta) || return false
    return true
end
