# missing_data.jl — listwise-deletion (complete-case) preprocessing for `drm`.
#
# Status (issues #49, #1089): `drm` drops the rows with a `missing` predictor,
# and a missing response on routes with no observed-rows path, with a warning
# that gives the count (R's `na.omit`; the helpers are at the end of this
# section). A `NaN` predictor still errors from the linear-algebra solve
# (#1113). (A `missing`/`NaN` in a random-effect GROUPING column is refused by
# `_group_index` with an ArgumentError naming the column, #1112, rather than
# pooled into an extra level.) `drm_listwise` below is the explicit
# complete-case route: it also drops `NaN`/`Inf` cells, and it is how to
# silence the warning. Neither
# touches engine code — both are pure data preprocessing.
#
# FIML for missing *responses* (the principled alternative that keeps partially
# observed rows — important for the bivariate / q=4 coevolution models) and
# multiple imputation for missing *predictors* are explicitly OUT OF SCOPE here
# and tracked as follow-up under issue #49 (see report/fiml-missing-data-design.md).

using Tables: Tables
using StatsModels: StatsModels

# True when a single cell should trigger dropping its row: `missing`, or a
# non-finite real (`NaN`/`±Inf`). Non-numeric, non-missing values never trigger.
_is_missing_cell(v) = ismissing(v) || (v isa Real && !isfinite(v))

# Response + predictor column symbols referenced by a (bivariate) formula bundle.
# `_formula_column_symbols` (input_validation.jl) walks each parameter's RHS and
# skips the structure keyword of `temporal(1 | id, time, ar1)`, which is not a
# data column (#1013); responses are the bundle's response column(s).
_model_columns(f::Union{DrmFormula,BivariateDrmFormula}) = _formula_column_symbols(f)

# ---------------------------------------------------------------------------
# Row dropping inside `drm` (#1089). drmTMB drops every row with an NA in a
# model variable (R's `na.omit`), so `drm` does the same for a `missing`
# predictor and, on the routes with no observed-rows path of their own, for a
# missing response, with a warning that gives the count. `NaN`/`Inf` predictors
# are not dropped here: they are a different input error (#1113).

_formula_responses(f::DrmFormula) = (f.response, f.response2)
_formula_responses(f::BivariateDrmFormula) = (f.response1, f.response2)

# Columns a formula reads as predictors: every fixed-effect term of every
# distributional parameter, plus the covariate of a random slope `(x | g)`.
# Grouping columns and structured markers are left out — their columns are
# matched to a tree, a matrix or a time index, not read as numbers.
function _predictor_columns(f::Union{DrmFormula,BivariateDrmFormula})
    cols = Symbol[]
    for (_, rhs) in f.forms
        for t in (rhs isa Tuple ? rhs : (rhs,))
            if t isa FunctionTerm && t.f === (|)
                lhs = t.args[1]     # `(1 | tag | g)`: the inner `|` names a tag, not a column
                while lhs isa FunctionTerm && lhs.f === (|)
                    lhs = lhs.args[1]
                end
                append!(cols, StatsModels.termvars(lhs))
            elseif !(t isa FunctionTerm && (t.f === meta_V || _is_structured_or_temporal_marker(t)))
                append!(cols, StatsModels.termvars(t))
            end
        end
    end
    return setdiff(unique(cols), _formula_responses(f))
end

# A `Union{Missing,T}` vector that holds no `missing` is narrowed to `T`, so a
# numeric predictor reaches the design as numbers; StatsModels would otherwise
# code it as a factor (#1111). Anything else (a `Vector{Any}` R factor from the
# bridge, a column that still holds a `missing`, a non-`Vector` array) is
# returned as it came.
function _narrow_nomissing(col)
    S = eltype(col)
    (col isa Vector && S isa Union && Missing <: S && !any(ismissing, col)) || return col
    return convert(Vector{nonmissingtype(S)}, col)
end

# Subset every column to `keep`, narrowing each as above.
_subset_kept_rows(col, keep) = _narrow_nomissing(col[keep])

_subset_rows_narrowed(cols::NamedTuple, keep) =
    NamedTuple{keys(cols)}(map(col -> _subset_kept_rows(col, keep), values(cols)))

# Reserved `schema_cache` key (#1562): a digest of each predictor column over the rows
# the fit uses, so `lrtest` / `anova` / `lrt_boundary` can refuse two fits to the same
# responses but different predictor values. Rows with a missing response or predictor are
# left out, whether or not the route drops them itself. A bivariate fit keeps two digests:
# `complete` (both responses observed) and `partial` (at least one, for
# `miss_control(response = "include")`).
const _PREDICTOR_DIGEST_KEY = :__predictor_digest__

_column_digest(col, rows) = foldl((h, i) -> hash(col[i], h), rows; init = UInt(0))

# The rows of `cols` a fit uses: no missing predictor, and every response (`complete`) or at least
# one (`partial`) observed.
function _used_row_masks(f, cols::NamedTuple)
    observed = [.!_is_response_missing.(_response_column(cols, r))
                for r in _formula_responses(f) if r !== nothing]
    preds = filter(c -> haskey(cols, c), _predictor_columns(f))
    present = reduce((k, c) -> k .& .!ismissing.(cols[c]), preds; init = trues(length(observed[1])))
    return (; complete = reduce(.&, observed) .& present, partial = reduce(.|, observed) .& present)
end

# Never throws, like `_record_factor_levels!`: a table the fit cannot read is refused by
# the fit itself, with its own message.
function _record_predictor_digest!(f, data)
    hasproperty(f, :schema_cache) && hasproperty(f, :forms) || return nothing
    try
        cols = Tables.columntable(data)
        preds = filter(c -> haskey(cols, c), _predictor_columns(f))
        isempty(preds) && return nothing
        digest(rows) = Dict{Symbol,UInt}(c => _column_digest(cols[c], findall(rows)) for c in preds)
        f.schema_cache[][_PREDICTOR_DIGEST_KEY] = map(digest, _used_row_masks(f, cols))
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
    end
    return nothing
end

# The digests of the rows `fit` used, or `nothing` when none were recorded.
function _predictor_digest(fit::DrmFit)
    f = fit.formula
    hasproperty(f, :schema_cache) || return nothing
    d = get(f.schema_cache[], _PREDICTOR_DIGEST_KEY, nothing)
    d === nothing && return nothing
    return _partly_observed_fit(fit) ? d.partial : d.complete
end

# A bivariate fit that kept rows with one of the two responses missing.
_partly_observed_fit(fit::DrmFit) =
    fit.formula isa BivariateDrmFormula && any(y -> any(isnan, y), values(fit.obs))

# `relmat`, `animal` and `spatial` line their matrix (or coordinates) up with
# the grouping levels in order of first appearance. Dropping rows is safe only
# when that level sequence survives; otherwise the matrix would silently pair
# with the wrong levels, so refuse by name. `phylo` matches by tip label.
function _check_drop_keeps_levels(f::Union{DrmFormula,BivariateDrmFormula}, cols::NamedTuple, keep)
    for (_, rhs) in f.forms, (kind, grp) in _collect_structured(rhs)
        kind === :phylo && continue
        haskey(cols, grp) || continue
        labels = cols[grp]
        isequal(unique(_group_key.(labels[keep])), unique(_group_key.(labels))) && continue
        throw(ArgumentError("drm: dropping the $(count(!, keep)) rows with a missing value " *
            "would change the levels of `$grp`, or their order of first appearance, and " *
            "`$kind(1 | $grp)` matches its matrix to those levels by position. Drop the rows " *
            "yourself (`drm_listwise`) and supply a matrix for the levels that remain."))
    end
    return nothing
end

# Prior `weights` (#931) give one value per row of `data`, so the rows dropped
# here take their weights with them (as in R, where `na.omit` subsets the
# model frame, weights included). A wrong-length vector is left for
# `_ctl_weights` or `_ctl_refuse_cut_weights` to refuse.
function _drop_scope_weight_rows!(keep)
    s = _active_control_scope()
    (s === nothing || s.weights === nothing) && return nothing
    if length(s.weights) != length(keep)
        # Remember the row count of `data` for `_ctl_refuse_cut_weights`. The first value is kept: a
        # later drop sees a table that is already shorter.
        s.weights_rows == 0 && (s.weights_rows = length(keep))
        return nothing
    end
    s.weights = s.weights[keep]
    return nothing
end

# Drop the rows with a `missing` predictor value (warning with the count) and
# return the narrowed column table; return `data` itself when nothing is
# dropped. An `mi(x)` joint formula models its missing predictors instead.
function _drop_missing_predictor_rows(f::Union{DrmFormula,BivariateDrmFormula}, data)
    any(p -> _joint_contains_mi(p.second), f.forms) && return data
    Tables.istable(data) || return data
    cols = Tables.columntable(data)
    pcols = filter(c -> haskey(cols, c) && Missing <: eltype(cols[c]), _predictor_columns(f))
    isempty(pcols) && return data
    n = length(cols[pcols[1]])
    keep = trues(n)
    offenders = Symbol[]
    for c in pcols
        hit = false
        for (i, v) in enumerate(cols[c])
            ismissing(v) && (keep[i] = false; hit = true)
        end
        hit && push!(offenders, c)
    end
    ndrop = count(!, keep)
    ndrop == 0 && return data
    ndrop < n || throw(ArgumentError("drm: every row has a missing value in a predictor " *
        "($(join(offenders, ", "))); there is nothing left to fit."))
    _check_drop_keeps_levels(f, cols, keep)
    @warn "drm: dropped $ndrop of $n rows with a missing predictor value " *
          "($(join(offenders, ", "))); the fit uses the complete cases, like R's `na.omit`. " *
          "Use `drm_listwise` to drop them explicitly and silence this."
    _drop_scope_weight_rows!(keep)
    return _subset_rows_narrowed(cols, keep)
end

# Univariate response-missingness policy, drmTMB's `miss_control(response = ...)` (P53c). The
# design is that of the bivariate `include` (train 4, #1409): no new marker and no new output
# shape. A row with a missing response contributes no likelihood term (a Gaussian response with
# conditionally independent rows integrates out), and the marker is `NaN` in `fit.obs[:mu]`, which
# `_used_row_mask` reads, so `fitted`, `residuals`, `sigma` and the quantile residuals return the
# rows used (`nobs(fit)`), as for the default. `"include"` differs from `"drop"` in being silent
# (nothing is dropped by accident), in keeping the marker on every route, and in refusing a missing
# predictor, as drmTMB does; the all-default control is refused. The estimates are those of the
# observed rows.
const _INCLUDE_RESPONSE_KEY = :DRModels_include_response

function _with_included_response(f, include::Bool)
    include || return f()
    return task_local_storage(f, _INCLUDE_RESPONSE_KEY, true)
end

# The "dropped ... rows" notice of every observed-rows route; silent under `response = "include"`.
function _warn_dropped_response(msg::AbstractString)
    get(task_local_storage(), _INCLUDE_RESPONSE_KEY, false) === true && return nothing
    @warn msg
    return nothing
end

# Returns `(kwargs_without_missing, include::Bool)`. A `miss_control` on a formula without `mi(x)`
# used to be refused outright; its response policy is now honoured and its predictor policy must
# stay "fail" (modelling a predictor needs an `mi(x)` formula).
function _univariate_response_policy(f::DrmFormula, kwargs)
    mc = get(kwargs, :missing, nothing)
    (mc isa JointMissingControl && !_has_joint_mi(f) && get(kwargs, :impute, nothing) === nothing) ||
        return kwargs, false
    _refuse_drmtmb_reml_missing(f, mc, kwargs)
    mc.predictor === :fail || throw(ArgumentError(
        "drm: `miss_control(predictor = \"model\")` needs an additive `mi(x)` joint-model formula."))
    # The all-default control (response and predictor both "fail") carries no policy for this
    # route and stays refused, as before; name `response = "include"` or `"drop"` to use it.
    mc.response === :fail && throw(ArgumentError(
        "drm: `miss_control(response = \"fail\")`, the default of `miss_control()`, applies only to " *
        "bivariate fits. A univariate Gaussian fit takes `miss_control(response = \"include\")` or " *
        "`miss_control(response = \"drop\")`; without `missing = ...` it drops rows with a missing response."))
    rest = (; (k => v for (k, v) in pairs(kwargs) if k !== :missing)...)
    include_response = mc.response === :include
    include_response && haskey(kwargs, :data) && _refuse_missing_predictor_rows(f, kwargs[:data])
    return rest, include_response
end

# `rule = :drmtmb` (#2069): drmTMB refuses REML with a non-default missing-data control when a
# column the model uses is incomplete. Unused columns do not count.
function _refuse_drmtmb_reml_missing(f::DrmFormula, mc, kwargs)
    mc.rule === :drmtmb && get(kwargs, :method, :ML) === :REML || return nothing
    (mc.response !== :drop || mc.predictor !== :fail) || return nothing
    data = get(kwargs, :data, nothing)
    Tables.istable(data) || return nothing
    cols = Tables.columntable(data)
    incomplete(v) = ismissing(v) || (v isa AbstractFloat && isnan(v))
    bad = filter(c -> haskey(cols, c) && any(incomplete, cols[c]), _formula_column_symbols(f))
    isempty(bad) && return nothing
    throw(ArgumentError("drm: with `rule = :drmtmb`, REML is not implemented with explicit " *
        "missing-data control when a model column has missing values ($(join(bad, ", "))). " *
        "Use `miss_control(response = \"drop\")`, supply complete model columns, or fit with " *
        "`method = :ML`."))
end

# drmTMB stops on a missing predictor under `miss_control(response = "include")`; the default and
# `"drop"` still drop those rows (`_drop_missing_predictor_rows`).
function _refuse_missing_predictor_rows(f::DrmFormula, data)
    Tables.istable(data) || return nothing
    cols = Tables.columntable(data)
    # R's complete.cases counts NA and NaN, including on unobserved response rows.
    incomplete(v) = ismissing(v) || (v isa AbstractFloat && isnan(v))
    bad = filter(c -> haskey(cols, c) && any(incomplete, cols[c]), _predictor_columns(f))
    isempty(bad) && return nothing
    nbad = count(i -> any(c -> incomplete(cols[c][i]), bad), eachindex(cols[bad[1]]))
    throw(ArgumentError("drm: $nbad rows have a missing predictor value ($(join(bad, ", "))), which " *
        "`miss_control(response = \"include\")` does not accept. Keep the predictors complete, use " *
        "`miss_control(response = \"drop\")` to drop those rows, or model one missing predictor with `mi(x)`."))
end

# A fit does not store its data or its `missing` control, and the row vectors look the same
# under "include" and "drop". `centile_data` needs to know which it was, so the fit records it
# as a bookkeeping entry of `fit.scales`, which every `_with*` rebuilder carries.
_record_included_response!(fit::DrmFit) = (fit.scales[:response_included] = [1.0]; fit)

# The routes that fit a table already cut to the observed rows return one value per USED row. Under
# `response = "include"` put them back on the input rows, with `NaN` at a missing response, so the
# marker is the same on every route. `include` refuses missing predictors, so the missing responses
# are the only rows cut. Temporal fits keep their own row record (`fit.ranef.temporal`).
function _mark_included_response_rows(fit::DrmFit, f::DrmFormula, data)
    _is_temporal_fit(fit) && return fit
    observed = _formula_response_observed_mask(f, data)
    (all(observed) || length(fit.obs[:mu]) != count(observed)) && return fit
    for (d, k) in ((fit.obs, :mu), (fit.means, :mu), (fit.scales, :sigma),
                   (fit.scales, :cond_fit_eta_re), (fit.scales, :cond_eta_re))
        (haskey(d, k) && length(d[k]) == count(observed)) || continue
        full = fill(NaN, length(observed))
        full[observed] = d[k]
        d[k] = full
    end
    return fit
end

# Drop the rows with a missing/NaN response (warning with the count), for the
# Gaussian routes that have no observed-rows path of their own.
function _drop_missing_response_rows(f::DrmFormula, data)
    observed = _formula_response_observed_mask(f, data)
    all(observed) && return data
    n = length(observed)
    ndrop = count(!, observed)
    ndrop < n || throw(ArgumentError("drm: at least one response row must be observed"))
    cols = Tables.columntable(data)
    _check_drop_keeps_levels(f, cols, observed)
    _warn_dropped_response("drm: $ndrop of $n rows have a missing/NaN response and were dropped (the fit " *
          "uses the complete cases, like R's `na.omit`). Use `drm_listwise` to drop them " *
          "explicitly and silence this.")
    _drop_scope_weight_rows!(observed)
    return _subset_rows_narrowed(cols, observed)
end

# Bivariate response-missingness policy, drmTMB's `miss_control(response = ...)`.
# drmTMB's default is `"drop"`: a row with either response missing is removed before
# fitting (complete cases). `"include"` keeps the row and lets a partly observed row
# contribute the marginal likelihood of its observed response. `nothing` (no `missing`
# keyword) is the default, so `drm(bf(...), Gaussian(); data)` matches
# `drmTMB(bf(...), family = biv_gaussian(), data = data)` on data with missing responses.
function _bivariate_response_policy(missing_control)
    missing_control === nothing && return :drop
    missing_control isa JointMissingControl || throw(ArgumentError(
        "drm: `missing` must be created with `miss_control(response = \"drop\" | \"include\")`"))
    missing_control.predictor === :fail || throw(ArgumentError(
        "drm: `miss_control(predictor = \"model\")` is not available for a bivariate response; " *
        "missing predictor values are dropped row-wise, as in R's `na.omit`."))
    return missing_control.response
end

# Apply the policy to `data`: return it unchanged for "include" (or when every response
# is observed), refuse for "fail", and drop incomplete rows with a counted warning for
# "drop". drmTMB's own default drop is silent; the warning here follows the other
# Julia drops (`_drop_missing_predictor_rows`) and changes no number.
function _apply_bivariate_response_policy(f::BivariateDrmFormula, data, missing_control)
    policy = _bivariate_response_policy(missing_control)
    policy === :include && return data
    Tables.istable(data) || return data
    _, obs1 = _coerce_response_column(_table_column(data, f.response1); name = String(f.response1))
    _, obs2 = _coerce_response_column(_table_column(data, f.response2); name = String(f.response2))
    length(obs1) == length(obs2) ||
        throw(ArgumentError("drm: the two response columns have different lengths"))
    observed = obs1 .& obs2
    all(observed) && return data
    n = length(observed)
    ndrop = count(!, observed)
    policy === :fail && throw(ArgumentError(
        "drm: $ndrop of $n rows have a missing response and `miss_control(response = \"fail\")` " *
        "was requested. Use `miss_control(response = \"drop\")` (the default, complete cases) or " *
        "`miss_control(response = \"include\")` (partly observed rows keep their observed response)."))
    ndrop < n || throw(ArgumentError("drm: every row has a missing response; there is nothing left to fit."))
    cols = Tables.columntable(data)
    _check_drop_keeps_levels(f, cols, observed)
    @warn "drm: dropped $ndrop of $n rows with a missing `$(f.response1)` or `$(f.response2)` " *
          "(complete cases, drmTMB's default `miss_control(response = \"drop\")`). Pass " *
          "`missing = miss_control(response = \"include\")` to keep partly observed rows."
    _drop_scope_weight_rows!(observed)
    return _subset_rows_narrowed(cols, observed)
end

_drm_listwise_looks_like_family(data) =
    any(_ -> true, methods(drm, (Union{DrmFormula, BivariateDrmFormula}, typeof(data))))

function _drm_listwise_refuse_bad_keywords(data, kwargs)
    isempty(kwargs) && return
    has_data_kw = :data in keys(kwargs)
    if has_data_kw && _drm_listwise_looks_like_family(data)
        throw(ArgumentError(
            "drm_listwise: pass the column table as the second positional argument, not as `data = …`. " *
            "This call gave $(_family_label(data)) in the second slot " *
            "(that belongs in `drm(formula, family(); data = …)`, not in `drm_listwise`). " *
            "Use `drm_listwise(formula, data; verbose = …)`."))
    end
    has_data_kw &&
        throw(ArgumentError(
            "drm_listwise does not accept a `data` keyword; pass the table positionally: " *
            "`drm_listwise(formula, data; verbose = …)`."))
    extra = [k for k in keys(kwargs) if k !== :verbose]
    isempty(extra) ||
        throw(ArgumentError(
            "drm_listwise does not accept the keyword" * (length(extra) > 1 ? "s " : " ") *
            join(("`$k`" for k in extra), ", ") * "; only `verbose` is allowed."))
end

"""
    drm_listwise(formula, data; verbose = true) -> NamedTuple

Drop every row of `data` that has a `missing` or non-finite (`NaN`/`Inf`) value in
any response or predictor column referenced by `formula` (a [`bf`](@ref) bundle or
the bivariate keyword form), returning a column `NamedTuple` ready to pass straight
to [`drm`](@ref). This is **listwise deletion** (a.k.a. complete-case analysis).

```julia
clean = drm_listwise(bf(@formula(y ~ x), @formula(sigma ~ x)), data)        # @warn names the dropped rows
fit   = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = clean)
```

Why this exists: `drm` itself drops rows with a `missing` predictor (and a missing
response where the route has no observed-rows path), with a warning that gives the
count. `drm_listwise` does the same drop explicitly, also drops `NaN`/`Inf` cells,
and emits one `@warn` reporting how many rows (and which columns) were removed, so
the data you pass to `drm` are exactly the rows it fits.

!!! warning "Listwise deletion discards information"
    For the **bivariate / q=4 coevolution** models a row is dropped if *either*
    trait is missing — exactly the information that full-information maximum
likelihood (FIML) is designed to keep. Listwise deletion is unbiased only
under missing-completely-at-random (MCAR) and is generally less efficient than
FIML under missing-at-random (MAR). Native FIML for missing responses and
multiple imputation for missing predictors are not currently available; this
helper is an interim complete-case path, not a substitute.

Only the columns the model uses are checked, so unrelated columns with missing
values do not cause rows to be dropped. Set `verbose = false` to suppress the
warning (the drop still happens). If no rows are dropped the columns are returned
as they came, except that a `Union{Missing,T}` column that holds no `missing` is
narrowed to `T` (as it is on the dropping branch), so it fits as numbers.
"""
function drm_listwise(formula::Union{DrmFormula,BivariateDrmFormula}, data; verbose::Bool = true, kwargs...)
    _drm_listwise_refuse_bad_keywords(data, kwargs)
    if !Tables.istable(data)
        _drm_listwise_looks_like_family(data) &&
            throw(ArgumentError(
                "drm_listwise: the second argument must be `data` (a column table), not a response " *
                "family ($(_family_label(data))). Use `drm_listwise(formula, data)`, then fit with " *
                "`drm(formula, family(); data = …)`."))
        throw(ArgumentError("drm_listwise: `data` must be a Tables.jl-compatible column table " *
                            "(e.g. a NamedTuple of vectors or a DataFrame)."))
    end
    cols = Tables.columntable(data)
    used = _model_columns(formula)
    for c in used
        haskey(cols, c) ||
            throw(ArgumentError("drm_listwise: column `$c` referenced by the formula is not in `data`."))
    end

    # Every model column must have one value per response row before the
    # `@inbounds` scan below (#1013: a short column was read past its end).
    _require_formula_column_lengths(formula, cols; context = "drm_listwise")
    n = length(cols[_formula_response_symbol(formula)])
    # A row is kept iff every model column is present + finite in that row.
    keep = trues(n)
    offenders = Symbol[]
    for c in used
        col = cols[c]
        bad = false
        @inbounds for i in 1:n
            if _is_missing_cell(col[i])
                keep[i] = false
                bad = true
            end
        end
        bad && push!(offenders, c)
    end

    ndropped = n - count(keep)
    if ndropped > 0 && verbose
        offenders_str = join(offenders, ", ")
        @warn "drm_listwise: dropped $ndropped of $n rows with missing/non-finite values " *
              "(listwise deletion); affected columns: $offenders_str. " *
              "This discards partial information — see issue #49 for the FIML alternative."
    end

    ndropped == 0 && return NamedTuple{keys(cols)}(map(_narrow_nomissing, values(cols)))   # #1111
    # Subset every column of the table (not just model columns) so downstream code
    # that reaches for extra columns still sees aligned, complete rows. `identity.`
    # re-narrows each kept column's eltype — dropping the now-impossible `Missing`
    # from a `Union{Missing,T}` response so the result is a plain `Vector{T}` that
    # `drm` accepts (an un-narrowed `Union{Missing,…}` column would still break the
    # fitter's numeric path).
    return NamedTuple{keys(cols)}(map(col -> identity.(col[keep]), values(cols)))
end
