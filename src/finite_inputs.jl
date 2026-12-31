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
    i isa Integer && !(i isa Bool) || return false
    firstindex(observed) <= i <= lastindex(observed) || return false
    flag = observed[i]
    flag isa Bool || throw(ArgumentError("observed must contain only Bool values"))
    return !flag
end

# Masks correspond to row positions, even when the data and mask have
# different index origins. Validate the whole mask before skipping any rows.
function _finite_observed_mask(observed, nrows, context)
    observed === nothing && return nothing
    (observed isa AbstractVector || observed isa Tuple) || throw(ArgumentError(
        "$context: observed must be a vector of Bool values"))
    length(observed) == nrows || throw(ArgumentError(
        "$context: observed has length $(length(observed)); expected $nrows rows"))
    if !(eltype(observed) <: Bool)
        all(x -> x isa Bool, observed) || throw(ArgumentError(
            "$context: observed must contain only Bool values"))
    end
    return observed
end

function _finite_skip_position(observed, position)
    observed === nothing && return false
    return _skip_unobserved_row(observed, firstindex(observed) + (position - 1))
end

# Numeric inputs and stored fit values must survive conversion to Float64.
# A failed conversion is an invalid value, not a reason to swallow Ctrl-C.
function _finite_float64(x)
    try
        return Float64(x)
    catch err
        err isa InterruptException && rethrow()
        return NaN
    end
end

# `missing` / `NaN` may mark an unobserved response. `Inf` may not.
function _input_offender(x; allow_missing::Bool)
    if x === missing
        return allow_missing ? nothing : "missing"
    end
    x === nothing && return "nothing"
    x isa AbstractFloat && isnan(x) && return allow_missing ? nothing : "NaN"
    # Keep nonnumeric categories (including strings) available to formula
    # processing, but never silently accept a non-real numeric value.
    x isa Real || return x isa Number ? repr(x) : nothing
    xf = _finite_float64(x)
    return isfinite(xf) ? nothing : string(xf)
end

function _require_finite_response(values, name; allow_missing::Bool, context::AbstractString)
    (values === nothing || values === missing || values isa Number ||
        values isa AbstractString || values isa Symbol) &&
        throw(ArgumentError("$context: response `$name` must be a collection of values"))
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
        label = if names isa AbstractString || names isa Symbol
            string(names)
        elseif names === nothing || isempty(names)
            "predictor"
        else
            string(first(names))
        end
        _require_finite_array(values, label; context=context, kind="predictor", observed=observed)
        return nothing
    end
    values === nothing && return nothing
    # A table of predictor columns is checked cell by cell (it was accepted before #1902).
    values isa AbstractMatrix || Tables.istable(values) || throw(ArgumentError(
        "$context: predictors must be a vector, a matrix or a table"))
    values isa AbstractMatrix || (values = _finite_table_values(values))
    observed = _finite_observed_mask(observed, size(values, 1), context)
    ncol = size(values, 2)
    for (column, j) in enumerate(axes(values, 2))
        label = if names isa AbstractString || names isa Symbol
            ncol == 1 ? string(names) : "$names column $column"
        elseif (names isa AbstractVector || names isa Tuple) && column <= length(names)
            string(names[firstindex(names) + (column - 1)])
        else
            "column $column"
        end
        for (position, i) in enumerate(axes(values, 1))
            _finite_skip_position(observed, position) && continue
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
    # A Tables.jl row table can itself be an AbstractVector. Checking its
    # NamedTuples as individual scalar values would miss every numeric field.
    if values isa AbstractVector{<:NamedTuple} && Tables.istable(values)
        return _finite_table_values(values)
    end
    values isa AbstractArray && return values
    values isa NamedTuple && isempty(values) && return Matrix{Any}(undef, 0, 0)
    Tables.istable(values) || return nothing
    return _finite_table_values(values)
end

# Preserve each cell's original numeric type until it is checked and converted
# to Float64. Tables.matrix may promote Int and Float32 columns to Float32,
# losing integer precision before the finite-input guard sees the values.
function _finite_table_values(table)
    columns = Tables.columns(table)
    names = Tables.columnnames(columns)
    if isempty(names)
        nrows = table isa AbstractVector ? length(table) : 0
        return Matrix{Any}(undef, nrows, 0)
    end
    nrows = length(Tables.getcolumn(columns, first(names)))
    result = Matrix{Any}(undef, nrows, length(names))
    for (j, name) in enumerate(names)
        column = Tables.getcolumn(columns, name)
        length(column) == nrows || throw(ArgumentError(
            "table column `$name` has length $(length(column)); expected $nrows rows"))
        for (i, value) in enumerate(column)
            result[i, j] = value
        end
    end
    return result
end

function _require_finite_array(values, argument; context::AbstractString="drm",
                               kind::AbstractString="", observed=nothing)
    prefix = kind == "" ? "`$argument`" : "$kind `$argument`"
    raw = values
    values = _finite_check_values(raw)
    if values === nothing
        # Scalar offsets are left to the caller, but cannot hide NaN or Inf.
        if raw isa Number || raw === missing
            bad = _input_offender(raw; allow_missing=false)
            bad === nothing || throw(ArgumentError(
                "$context: $prefix contains a non-finite value ($bad)."))
        end
        return nothing
    end
    nrows = ndims(values) == 0 ? 1 : size(values, 1)
    observed = _finite_observed_mask(observed, nrows, context)
    if ndims(values) == 1
        for (position, i) in enumerate(axes(values, 1))
            _finite_skip_position(observed, position) && continue
            x = values[i]
            bad = _input_offender(x; allow_missing=false)
            if bad === nothing && kind != "predictor" && !(x isa Union{Real,AbstractArray})
                bad = repr(x)
            end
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
        position = ndims(values) == 0 ? 1 : I[1] - first(axes(values, 1)) + 1
        _finite_skip_position(observed, position) && continue
        x = values[I]
        bad = _input_offender(x; allow_missing=false)
        # A nested element (coords given as a vector of vectors) is left to the caller,
        # whose message names the shape it expects.
        if bad === nothing && kind != "predictor" && !(x isa Union{Real,AbstractArray})
            bad = repr(x)
        end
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
    values = _finite_check_values(M)
    values isa AbstractMatrix || throw(ArgumentError(
        "drm: `$name` must be a matrix or a table"))
    _require_finite_array(values, name)
    if axes(values, 1) == Base.OneTo(size(values, 1)) &&
       axes(values, 2) == Base.OneTo(size(values, 2))
        return Matrix{Float64}(values)
    end
    # Matrix conversion normally requires one-based source axes.
    result = Matrix{Float64}(undef, size(values))
    for (j, source_j) in enumerate(axes(values, 2))
        for (i, source_i) in enumerate(axes(values, 1))
            result[i, j] = Float64(values[source_i, source_j])
        end
    end
    return result
end

# Failed-fit markers. A failed objective evaluation returns nll = 1e18 exactly, so a
# fit that ends there stores a log-likelihood of -1e18 (a penalty or a constant term
# may be added to it, hence the 1e9 band); `associate_pairs` used to store
# `-prevfloat(Inf)` (`-floatmax`). Only these values and a non-finite log-likelihood
# mean failure. A log-likelihood is not failed for being large: prior weights near
# 1e15 give a valid one below -1e15 (#1769). `DrmFit` records the verdict in `failed`.
const _FAILED_OBJECTIVE = 1e18
function _loglik_is_sentinel(loglik)::Bool
    loglik isa Real && !(loglik isa Bool) || return true
    ll = _finite_float64(loglik)
    return !isfinite(ll) || abs(ll + _FAILED_OBJECTIVE) <= 1e-9 * _FAILED_OBJECTIVE ||
        ll <= -floatmax(Float64) / 2
end

# A log-likelihood that must not reach the user: a sentinel or non-finite value, or a
# runaway magnitude (>= 1e15 in either sign) on a fit that did not converge (a Gaussian
# q2 fit with a covariate scaled by 1e6 stored +3.6e76). A converged fit with a large
# positive log-likelihood is left alone.
function _loglik_is_failed(loglik, converged)::Bool
    _loglik_is_sentinel(loglik) && return true
    return converged !== true && abs(_finite_float64(loglik)) >= 1e15
end

# The value `show` and `summary` print: NaN, not the sentinel, for a failed fit (no warning:
# printing a fit must not spam).
_display_loglik(fit) = fit.failed ? NaN : fit.loglik

function _coefficients_finite(theta)::Bool
    (theta === nothing || theta === missing || theta isa Number ||
        theta isa AbstractString || !applicable(iterate, theta)) && return false
    # Empty coefficient collections are valid for parameter-free models.
    for x in theta
        x isa Real && !(x isa Bool) || return false
        isfinite(_finite_float64(x)) || return false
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
    converged === true || return false
    _loglik_is_sentinel(loglik) && return false
    _coefficients_finite(theta) || return false
    return true
end
