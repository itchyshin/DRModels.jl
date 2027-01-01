# newdata_groups.jl — grouping columns in `newdata` (#1564).
#
# `predict(fit, newdata)` sets every random and structured effect to zero, so a grouping column
# does not change the prediction. A missing label, or a level the fit does not have, is still
# refused, as in drmTMB: otherwise a mistyped site gets the value of an average site without notice.
# Leaving the column out asks for that population-level value.

# Reserved `schema_cache` key: the levels of each grouping column on the rows the fit used.
const _GROUP_LEVELS_KEY = :__group_levels__

# Grouping columns of the random and structured terms of one right-hand side: `g` in `(1 | g)`,
# `(1 | p | g)`, `phylo(1 | g)` and `temporal(1 | g, time, ar1)`, and both partners of
# `phylo_interaction(1 | g & h)`. The time of a `temporal()` term is not a group.
function _group_columns(rhs)
    out = Symbol[]
    for t in _rhs_terms(rhs)
        t isa FunctionTerm || continue
        bar = t.f isa Function && nameof(t.f) in _RE_TERM_NAMES && !isempty(t.args) ? t.args[1] : t
        bar isa FunctionTerm && bar.f === (|) && length(bar.args) == 2 || continue
        append!(out, StatsModels.termvars(bar.args[2]))
    end
    return unique(out)
end

# The same for the formula stored under `key` in `f.forms`. An `sd(g, …) ~ …` formula also has the
# grouping column `g`, which need not be in a random term: `sd(pair, phylogenetic_interaction)`.
function _group_columns(f, key::Symbol, rhs)
    out = _group_columns(rhs)
    f isa DrmFormula || return out
    append!(out, (item.target.group for item in _sd_target_parts(f) if item.key === key))
    startswith(String(key), "sdphy_") && push!(out, Symbol(chopprefix(String(key), "sdphy_")))
    return unique(out)
end

# Columns the fixed-effect terms of one right-hand side read.
function _fixed_columns(rhs)
    fixed = filter(t -> !_rhs_has_random_term(t), _rhs_terms(rhs))
    return unique(_formula_data_symbols!(Symbol[], fixed; random = false))
end

# Called at the `drm` entry with the other training records (`_record_factor_levels!`). Only rows the
# fit uses count, so a group whose responses are all missing is not a fitted group. Never throws:
# a table the fit cannot read is refused by the fit itself.
function _record_group_levels!(f, data)
    hasproperty(f, :schema_cache) && hasproperty(f, :forms) || return nothing
    try
        cols = Tables.columntable(data)
        groups = unique(Symbol[g for (p, rhs) in f.forms for g in _group_columns(f, p, rhs) if haskey(cols, g)])
        isempty(groups) && return nothing
        levels(rows) = Dict{Symbol,Any}(g => unique(_group_key.(cols[g][rows])) for g in groups)
        f.schema_cache[][_GROUP_LEVELS_KEY] = map(levels, _used_row_masks(f, cols))
    catch err
        err isa InterruptException && rethrow()
    end
    return nothing
end

# Parameters that `predict(fit, newdata; type)` evaluates. `:mean` is E[Y], which some families
# build from more than the location.
function _predicted_dpars(fit::DrmFit, type::Symbol)
    fit.formula isa BivariateDrmFormula && return (:mu1, :mu2)
    type === :mean || return (:mu,)
    return _mean_depends_on_sigma(fit) ? (:mu, :sigma, :zi, :hu, :zoi, :coi) : (:mu, :zi, :hu, :zoi, :coi)
end

# Refuse a missing or unfitted level in the grouping columns of the parameters `dpars` (default: all).
function _check_newdata_groups(fit::DrmFit, newdata, dpars = nothing; context::AbstractString)
    f = fit.formula
    hasproperty(f, :schema_cache) || return nothing
    known = get(f.schema_cache[], _GROUP_LEVELS_KEY, nothing)
    known === nothing && return nothing
    _predict_prepare_newdata(f, newdata; context)        # its row-count refusals come first
    levels = _partly_observed_fit(fit) ? known.partial : known.complete
    for (p, rhs) in f.forms
        dpars === nothing || p in dpars || continue
        for g in _group_columns(f, p, rhs)
            haskey(levels, g) || continue
            col = _maybe_table_column(newdata, g)
            col === nothing && continue                  # left out: the population-level value
            labels = col isa AbstractVector ? col : [col]
            _newdata_column_is_predictor(f, p, g, labels) && continue
            label = f isa DrmFormula ? something(_sd_formula_label(f, p), p) : p
            _refuse_unfitted_groups(g, label, labels, levels[g], context)
        end
    end
    return nothing
end

# A column that is also a predictor holds covariate values: with `y ~ year + (1 | year)` a new year is
# a valid prediction, and the terms of that parameter check the column themselves. One `newdata`
# serves every parameter, so numbers are also left alone when another parameter reads the column as a
# number. A column another parameter reads as a factor is not: it has no value at a new level either.
function _newdata_column_is_predictor(f, p::Symbol, g::Symbol, labels)
    used_by = [q for (q, rhs) in f.forms if g in _fixed_columns(rhs)]
    p in used_by && return true
    factors = get(f.schema_cache[], _FACTOR_LEVELS_KEY, Dict{Symbol,Vector{Any}}())
    return !isempty(used_by) && !haskey(factors, g) &&
           all(v -> v isa Real && !_is_missing_cell(v), labels)
end

# The text of a label, as drmTMB compares labels (`drm_id_labels`): ids that `newdata` holds as text
# match integer ids. A whole number has one spelling, also when it was written as `1e+05`.
_newdata_group_label(v) = string(v)
_newdata_group_label(v::Bool) = string(v)
_newdata_group_label(v::Real) = isinteger(v) && abs(v) < 2.0^53 ? string(Int(v)) : string(v)
function _newdata_group_label(v::AbstractString)
    occursin(r"^[-+]?[0-9.]+[eE][-+]?[0-9]+$", v) || return String(v)
    x = tryparse(Float64, v)
    return x === nothing || !isfinite(x) ? String(v) : _newdata_group_label(x)
end

function _refuse_unfitted_groups(g::Symbol, p, labels, fitted, context::AbstractString)
    hint = "Use fitted levels, or leave `$g` out of `newdata` for the population-level prediction."
    any(_is_missing_cell, labels) && throw(ArgumentError(
        "$context: `newdata` column `$g`, a grouping column of `$p`, contains missing or non-finite values. $hint"))
    known = Set{Any}(fitted)
    texts = Set{String}(_newdata_group_label.(fitted))
    unseen = unique(filter(v -> !(v in known || _newdata_group_label(v) in texts), labels))
    isempty(unseen) && return nothing
    shown(v) = join(string.(first(v, 10)), ", ") * (length(v) > 10 ? ", … ($(length(v)) in all)" : "")
    throw(ArgumentError("$context: `newdata` column `$g`, a grouping column of `$p`, contains level(s) " *
        "$(shown(unseen)) not seen when the model was fitted (fitted levels: $(shown(fitted))). $hint"))
end

# Group index of the rows of `newdata` for an `sd(g) ~ …` prediction. Without the grouping column each
# row is its own group.
function _newdata_group_index(nd::NamedTuple, g::Symbol)
    haskey(nd, g) && return _group_index(getproperty(nd, g); col = g)
    n = _predict_table_nrows(nd)
    return collect(1:n), n
end
