# input_validation.jl — argument and data checks run at the `drm` entry points.
#
# Each check here refuses an input that a fitter used to accept and then drop or
# misread without a word:
#
# * a formula for a parameter the family does not have (`nu ~ z` on Poisson) —
#   fitted without it (#1027, #939);
# * `offset(x)` outside the Poisson mean — estimated as a free slope (#938);
# * a `tree`, `K`, `A` or `coords` keyword, or `profile_ci = true`, with no
#   matching marker in the formula (fitted as the plain model) (#1010);
# * a formula column shorter or longer than the response — read past its end
#   under `@inbounds` (segfault, or a silently wrong `meta_V` fit; #1022);
# * phylo group labels that are not tip names — mapped to tips by first-seen
#   order when the level count happened to equal the tip count (#1026);
# * an asymmetric or non-finite bivariate `K` / `A` — one triangle read (#1020);
# * a negative or non-finite `meta_V` sampling variance on the no-random-effect route (#1014).
#
# Every message names the offending argument.

using StatsModels: StatsModels, AbstractTerm, FormulaTerm, FunctionTerm,
    InteractionTerm, ConstantTerm

# ── #1027: secondary parameters each family models ──────────────────────────
#
# The secondary formulas a family's `drm` method consumes (besides the mean).
# `nothing` means the family method already refuses unknown parts itself
# (Binomial, the truncated families) and is left alone. `bf` always adds
# `sigma ~ 1`, so a CONSTANT sigma formula is accepted for a family without
# sigma; only a sigma formula with covariates is refused there.
_family_dpars(::Any) = nothing
_family_dpars(::Gaussian) = (:sigma,)
_family_dpars(::LogNormal) = (:sigma,)
_family_dpars(::Gamma) = (:sigma,)
_family_dpars(::Beta) = (:sigma,)
_family_dpars(::BetaBinomial) = (:sigma,)
_family_dpars(::Student) = (:sigma, :nu)
_family_dpars(::SkewNormal) = (:sigma, :nu)
_family_dpars(::Tweedie) = (:sigma, :nu)
_family_dpars(::NegBinomial2) = (:sigma, :zi, :hu)
_family_dpars(::Poisson) = (:zi,)
_family_dpars(::ZeroOneBeta) = (:sigma, :zoi, :coi)
_family_dpars(::CumulativeLogit) = ()

_family_label(fam) = string(nameof(typeof(fam)), "()")

function _require_family_dpars(f::DrmFormula, fam)
    allowed = _family_dpars(fam)
    allowed === nothing && return nothing
    for (p, rhs) in f.forms
        p === :mu && continue
        # `sd(g) ~ …` parts are stored as `sd_g` / `sdphy_g`; the #544 guard
        # (`_lss_only_gaussian_guard`) and the Gaussian LSS router own them.
        sp = String(p)
        (startswith(sp, "sd_") || startswith(sp, "sdphy_")) && continue
        haskey(f.sd_targets, p) && continue   # typed sd(g, ...) targets (`__sd_target_k`)
        p in allowed && continue
        p === :sigma && rhs isa ConstantTerm && continue
        has = isempty(allowed) ? "only the mean `mu`" :
            "`mu` and " * join(("`$a`" for a in allowed), ", ")
        what = p === :sigma ? "`sigma ~ …` formula with covariates" : "`$p ~ …` formula"
        throw(ArgumentError("drm: $(_family_label(fam)) has no `$p` parameter, so the " *
            "$what cannot be fitted and would be dropped. This family models $has. " *
            "Remove the `$p` formula or choose a family that has that parameter."))
    end
    return nothing
end

# ── #1626: a non-mean formula with no fixed effects (`sigma ~ 0`, `zi ~ 0`) ──
#
# The families below either indexed past the coefficient vector (`BoundsError`) or
# fitted with the parameter silently fixed at its link's zero (sigma = 1, zi = 0.5).
# drmTMB refuses `zi ~ 0` by name; Gaussian `sigma ~ 0` is refused here too.
_models_dpar(fam, p::Symbol) = (a = _family_dpars(fam); a !== nothing && p in a)
_models_dpar(::TruncatedNegBinomial2, p::Symbol) = p === :sigma || p === :hu
_models_dpar(::TruncatedPoisson, p::Symbol) = p === :hu

function _has_no_fixed_effects(rhs)
    terms = _rhs_terms(rhs)
    any(t -> t isa ConstantTerm && t.n <= 0, terms) || return false
    any(t -> t isa ConstantTerm && t.n > 0, terms) && return false   # `1 + 0` keeps its intercept
    return all(t -> t isa ConstantTerm ||
        (t isa FunctionTerm && (t.f === (|) || _is_structured_or_temporal_marker(t))), terms)
end

# `sd(g) ~ …` as the user wrote it, for a stored key of `f.forms`; `nothing` for any other.
function _sd_formula_label(f::DrmFormula, key::Symbol)
    startswith(String(key), "sdphy_") && return "sd($(chopprefix(String(key), "sdphy_")), phylogenetic)"
    haskey(f.sd_targets, key) || return nothing
    t = f.sd_targets[key]
    parts = [string(t.group)]
    t.level === :iid || push!(parts, string(t.level))
    t.member === nothing || push!(parts, "coef($(t.member))")
    t.dpar === :mu || push!(parts, string(t.dpar))
    return "sd($(join(parts, ", ")))"
end

function _require_dpar_fixed_effects(f::DrmFormula, fam)
    for (p, rhs) in f.forms
        # An `sd(g) ~ 0` formula leaves the random-effect SD with nothing to estimate; every
        # family's `sd()` route indexed its empty design (`BoundsError`), Gaussian included.
        label = _sd_formula_label(f, p)
        label !== nothing && _has_no_fixed_effects(rhs) && throw(ArgumentError(
            "drm: the `$label` formula has no fixed effects (`$label ~ 0`), which would fix the " *
            "random-effect SD at 1. Use `$label ~ 1` for a constant SD, or add predictors " *
            "(e.g. `$label ~ 0 + x`)."))
        (_models_dpar(fam, p) && _has_no_fixed_effects(rhs)) || continue
        value = p in (:sigma, :nu) ? "" : " (a probability of 0.5)"
        throw(ArgumentError("drm: the `$p` formula has no fixed effects (`$p ~ 0`), which would " *
            "fix `$p` at a value the data did not choose$value. Use `$p ~ 1` for a constant, " *
            "or add predictors (e.g. `$p ~ 0 + x`)."))
    end
    return nothing
end

# ── #938: `offset(...)` outside the mean formula ─────────────────────────────
#
# `offset(x)` is an identity marker. Every univariate family extracts it from the
# MEAN formula and adds it to the linear predictor with its coefficient fixed at
# 1 (Poisson since #727/#941, the other families since #938), on the routes that
# can hold it fixed; every other route refuses it by name (`_refuse_offset_route`,
# and the `_design` backstop for anything left over). In any other formula
# (`sigma`, `nu`, `zi`, `hu`, ...) it is refused here, as drmTMB refuses it.
_has_offset_term(t) =
    (t isa Tuple || t isa AbstractVector) ? any(_has_offset_term, t) :
    t isa StatsModels.InteractionTerm ? any(_has_offset_term, t.terms) :   # `x * offset(z)`
    t isa FunctionTerm ? (t.f === offset || any(_has_offset_term, t.args)) : false

function _require_offset_supported(f::DrmFormula, fam)
    for (p, rhs) in f.forms
        _has_offset_term(rhs) || continue
        # The mean: each family's routes apply it (coefficient 1) or refuse it by name.
        p === :mu && continue
        throw(ArgumentError("drm: `offset(...)` in the `$p` formula is not supported for " *
            "$(_family_label(fam)); an offset enters only the mean formula, with its " *
            "coefficient fixed at 1 (drmTMB refuses an offset in `$p` too). Add the term " *
            "as an ordinary covariate if a free slope is intended."))
    end
    return nothing
end

# ── #1022 / #1013: columns the formula reads from `data` ─────────────────────
#
# Variables named by the formula, walking marker calls such as `(1 | g)`,
# `phylo(1 | g)`, `meta_V(v)` and `offset(x)`. The third argument of
# `temporal(1 | id, time, ar1)` is a structure keyword (`ar1`, `ou`,
# `homtoep`), not a data column, so it is skipped. `random = false` leaves out the
# columns of random-effect terms and `meta_V(v)`, which population-level prediction ignores.
function _formula_data_symbols!(out::Vector{Symbol}, t; random::Bool = true)
    if t isa Tuple || t isa AbstractVector
        for s in t
            _formula_data_symbols!(out, s; random)
        end
    elseif t isa FunctionTerm
        random || !any(m -> t.f === m, (|, temporal, meta_V)) || return out
        args = t.args
        if t.f === temporal && length(args) == 3
            args = args[1:2]
        end
        for a in args
            _formula_data_symbols!(out, a; random)
        end
    elseif t isa StatsModels.AbstractTerm
        append!(out, StatsModels.termvars(t))
    end
    return out
end

function _formula_column_symbols(f::DrmFormula)
    cols = Symbol[f.response]
    append!(cols, _response_symbols(f.response2))
    for (_, rhs) in f.forms
        _formula_data_symbols!(cols, rhs)
    end
    return unique(cols)
end

function _formula_column_symbols(f::BivariateDrmFormula)
    cols = Symbol[f.response1, f.response2]
    for (_, rhs) in f.forms
        _formula_data_symbols!(cols, rhs)
    end
    return unique(cols)
end

# Columns of the fixed-effect predictors, over all parameter formulas.
function _formula_predictor_symbols(f::Union{DrmFormula,BivariateDrmFormula})
    cols = Symbol[]
    for (_, rhs) in f.forms
        _formula_data_symbols!(cols, rhs; random = false)
    end
    return unique(cols)
end

_formula_response_symbol(f::DrmFormula) = f.response
_formula_response_symbol(f::BivariateDrmFormula) = f.response1

# The column `name` of `data`, or `nothing` when `data` has no such column (a
# missing column is reported later by the design builder, with its own message).
function _maybe_table_column(data, name::Symbol)
    if data isa NamedTuple
        return haskey(data, name) ? getproperty(data, name) : nothing
    elseif data isa AbstractDict
        haskey(data, name) && return data[name]
        s = String(name)
        return haskey(data, s) ? data[s] : nothing
    end
    Tables.istable(data) || return nothing
    cols = Tables.columns(data)
    name in Tables.columnnames(cols) || return nothing
    return Tables.getcolumn(cols, name)
end

"""
    _require_formula_column_lengths(f, data; context = "drm")

Every column the formula reads from `data` (responses, predictors, grouping
factors, random-slope variables, `meta_V` variances, temporal time columns)
must have one value per row of the response. A hand-built `NamedTuple` can
hold vectors of different lengths, and several fitters index these columns
under `@inbounds` (#1022), so the mismatch is refused here, naming the column.
"""
function _require_formula_column_lengths(f::Union{DrmFormula,BivariateDrmFormula}, data;
                                         context::AbstractString = "drm")
    resp = _formula_response_symbol(f)
    ycol = _maybe_table_column(data, resp)
    ycol isa AbstractVector || return nothing
    n = length(ycol)
    for s in _formula_column_symbols(f)
        col = _maybe_table_column(data, s)
        col isa AbstractVector || continue
        length(col) == n ||
            throw(ArgumentError("$context: column `$s` has $(length(col)) value(s) but the " *
                "response `$resp` has $n; every column the formula uses must have one " *
                "value per row."))
    end
    return nothing
end

# ── #1010: structured-data keywords need a matching marker ───────────────────

function _structured_marker_kinds!(kinds::Set{Symbol}, t)
    if t isa Tuple || t isa AbstractVector
        for s in t
            _structured_marker_kinds!(kinds, s)
        end
    elseif t isa FunctionTerm
        sym = _structured_marker_kind_symbol(t)
        sym === nothing || push!(kinds, sym)
        for a in t.args
            _structured_marker_kinds!(kinds, a)
        end
    end
    return kinds
end

function _structured_marker_kinds(f::DrmFormula)
    kinds = Set{Symbol}()
    for (p, rhs) in f.forms
        startswith(String(p), "sdphy_") && push!(kinds, :phylo)   # sd(g, phylogenetic) ~ …
        _structured_marker_kinds!(kinds, rhs)
    end
    # sd(g, animal|relmat|spatial) ~ … reads A / K / coords without a marker term.
    for item in _sd_target_parts(f)
        lvl = item.target.level
        lvl in (:animal, :relmat, :spatial, :phylo) && push!(kinds, lvl)
    end
    return kinds
end

"""
    _refuse_spatial_k_and_coords(coords_only::Bool)

A `spatial(1 | g)` term takes its covariance from `K` or from `coords`, never
both: the fitters used one and dropped the other without a word. `coords_only`
is true for the routes that build `spatial()` from coordinates alone.
"""
function _refuse_spatial_k_and_coords(coords_only::Bool)
    which = coords_only ? "Give `coords = …` only (this route builds the spatial covariance from site coordinates)." :
                          "Give either `coords = …` (the covariance is built from site coordinates) or `K = …` (a precomputed covariance matrix), not both."
    throw(ArgumentError("drm: `spatial()` was given both `K = …` and `coords = …`, and only one of them " *
        "can define the spatial covariance. " * which))
end

"""
    _require_structured_keywords_used(f, fam; tree, K, A, coords)

A supplied `tree`, `K`, `A` or `coords` must have a formula marker that reads
it; otherwise the fitter drops it and returns the unstructured model (#1010).
`K` is read by `relmat(1 | g)` and, outside the Gaussian family, also by
`spatial(1 | g)` as a precomputed spatial covariance.
"""
function _require_structured_keywords_used(f::DrmFormula, fam; tree = nothing, K = nothing,
                                           A = nothing, Ainv = nothing, coords = nothing)
    (tree === nothing && K === nothing && A === nothing && Ainv === nothing &&
     coords === nothing) && return nothing
    kinds = _structured_marker_kinds(f)
    (K !== nothing && coords !== nothing && :spatial in kinds && !(:relmat in kinds)) &&
        _refuse_spatial_k_and_coords(fam isa Union{Gaussian,Binomial})
    unused(kw, marker) = throw(ArgumentError("drm: `$kw = …` was supplied but the formula " *
        "has no $marker term, so `$kw` would be ignored and an unstructured model fitted. " *
        "Add the marker to the formula or drop the `$kw` argument."))
    tree === nothing || :phylo in kinds ||
        unused("tree", "`phylo(1 | g)` (or `sd(g, phylogenetic) ~ …`)")
    if K !== nothing
        k_ok = :relmat in kinds || (!(fam isa Gaussian) && :spatial in kinds)
        k_ok || unused("K", fam isa Gaussian ? "`relmat(1 | g)`" :
                            "`relmat(1 | g)` or `spatial(1 | g)`")
    end
    A === nothing || :animal in kinds || unused("A", "`animal(1 | g)`")
    Ainv === nothing || :animal in kinds || unused("Ainv", "`animal(1 | g)`")
    coords === nothing || :spatial in kinds || unused("coords", "`spatial(1 | g)`")
    return nothing
end

"""
    _require_profile_ci_used(profile_ci, structured_sigma)

`profile_ci = true` only precomputes the profile intervals of the Gaussian
`phylo(1 | g)`-on-`sigma` location-scale routes (`structured_sigma` is the
`(kind, group)` pair `_split_ranef` returns for the `sigma` formula). On every
other route the flag was dropped and a fit with no profile intervals came back
(#1010), so it is refused here like `tree`, `K`, `A` and `coords`.
"""
function _require_profile_ci_used(profile_ci::Bool, structured_sigma)
    profile_ci || return nothing
    (structured_sigma !== nothing && structured_sigma[1] === :phylo) && return nothing
    throw(ArgumentError("drm: `profile_ci = true` was supplied but the formula has no " *
        "`phylo(1 | g)` term on `sigma`, the only Gaussian route that precomputes profile " *
        "intervals, so `profile_ci` would be ignored and a fit with no profile intervals " *
        "returned. Add the marker to the `sigma` formula or drop the `profile_ci` argument; " *
        "`profile_result(fit)` and `confint(fit, method = :profile)` profile any other " *
        "fit after it is fitted."))
end

"""
    _drm_entry_guard(f, fam, data; tree, K, A, coords)

The input checks every univariate `drm(::DrmFormula, family)` method runs
first: family parameters (#1027), `offset(...)` placement (#938), formula
column lengths (#1022), unused structured keywords (#1010) and non-mean formulas
with no fixed effects (#1626).
"""
function _drm_entry_guard(f::DrmFormula, fam, data; tree = nothing, K = nothing,
                          A = nothing, Ainv = nothing, coords = nothing)
    _require_no_r_minus_one(f)
    _require_simple_bar_groups(f)
    _require_family_dpars(f, fam)
    _require_dpar_fixed_effects(f, fam)
    _require_supported_random_terms(f, data)
    _require_offset_supported(f, fam)
    _require_formula_column_lengths(f, data)
    _require_sd_group_levels(f, data)
    _require_structured_keywords_used(f, fam; tree = tree, K = K, A = A, Ainv = Ainv, coords = coords)
    _require_one_structured_marker(f, fam)
    return nothing
end

"""
    _require_one_structured_marker(f, fam)

Every non-Gaussian univariate route fits at most ONE structured marker (`phylo`, `relmat`,
`animal`, `spatial`) per formula. `_split_ranef` returns only the first one, so a second marker
(`y ~ x + spatial(1 | g) + relmat(1 | h)`) was neither stored nor refused on routes that read
only that slot: the fit used the first term alone and the second was dropped silently. This
refuses it, naming both terms. Gaussian and LogNormal are exempt: the Gaussian mean route fits two
structured terms (`phylo(1 | species) + relmat(1 | id)`) and keeps its own checks, and LogNormal
passes its structured markers to it on `log(y)`.
"""
function _require_one_structured_marker(f::DrmFormula, fam)
    (fam isa Gaussian || fam isa LogNormal) && return nothing   # LogNormal delegates to the Gaussian two-structured router
    for (p, rhs) in f.forms
        marks = _collect_structured(rhs)
        length(marks) > 1 || continue
        show1(m) = "`$(m[1])(… | $(m[2]))`"
        more = length(marks) > 2 ? " (and $(length(marks) - 2) more)" : ""
        throw(ArgumentError("drm: the $(nameof(typeof(fam))) route fits one structured term per formula, " *
            "but `$p` has two: $(show1(marks[1])) and $(show1(marks[2]))$more. Keep one structured term, " *
            "or use `Gaussian()`, whose mean can carry two (for example `phylo(1 | species) + relmat(1 | id)`)."))
    end
    return nothing
end

# ── gap map v2 (2026-11-09): random-effect terms that R refuses ──────────────
#
# Two shapes reached formula handling and failed with a bare `MethodError`
# instead of a refusal. Both are refused by drmTMB, with the same intent here.
#   * a factor (string / symbol) as a random slope, `(f | g)`, `(1 + f | g)`,
#     `(0 + f | g)`: the slope column was converted with `Float64(::String)`;
#   * a random effect inside the `zi` / `hu` formula: `|` reached `modelcols`.
_rhs_terms(rhs) = rhs isa Union{Tuple,AbstractVector} ? collect(Any, rhs) : Any[rhs]

# Columns named on the left of a random-effect bar, looking through `+` and a
# `(lhs | label | g)` label wrapper.
function _bar_lhs_symbols(lhs, out::Vector{Symbol} = Symbol[])
    if lhs isa Term
        push!(out, lhs.sym)
    elseif lhs isa FunctionTerm && (lhs.f === (+) || lhs.f === (|))
        for a in (lhs.f === (|) ? lhs.args[1:1] : lhs.args)
            _bar_lhs_symbols(a, out)
        end
    end
    return out
end

function _require_supported_random_terms(f::DrmFormula, data)
    for (p, rhs) in f.forms
        for t in _rhs_terms(rhs)
            (t isa FunctionTerm && t.f === (|)) || continue
            if p === :zi || p === :hu
                throw(ArgumentError("drm: random effects in the `$p` formula are not implemented " *
                    "(drmTMB refuses them too). Put the random effect on `mu`, e.g. " *
                    "`y ~ x + (1 | g)`, or remove it from the `$p` formula."))
            end
            for v in _bar_lhs_symbols(t.args[1])
                col = _maybe_table_column(data, v)
                col isa AbstractVector || continue
                all(x -> ismissing(x) || x isa Real, col) && continue
                throw(ArgumentError("drm: random-slope variable `$v` must be numeric, but it is " *
                    "a factor (element type $(nonmissingtype(eltype(col)))). drmTMB refuses this " *
                    "too. Use a numeric 0/1 indicator column for one level, e.g. `(0 + $(v)_b | g)`, " *
                    "or put the factor in the fixed effects and keep `(1 | g)`."))
            end
        end
    end
    return nothing
end

# ── #1349: R's `y ~ x - 1` parses as minus, not "drop intercept" ───────────
function _is_r_minus_one_term(t)
    return t isa FunctionTerm && t.f === (-) && length(t.args) == 2 &&
           t.args[2] isa ConstantTerm && isequal(t.args[2].n, 1)
end

function _refuse_r_minus_one(rhs, param::Symbol)
    for t in _rhs_terms(rhs)
        if _is_r_minus_one_term(t)
            throw(ArgumentError(
                "drm: the `$param` formula uses `$(t)` (R's `x - 1` spelling); StatsModels " *
                "does not treat that as 'no intercept'. Write `0 + x` instead."))
        end
        t isa FunctionTerm || continue
        bar = if t.f === (|)
            t
        elseif t.f in (phylo, relmat, animal, spatial, temporal) && !isempty(t.args) &&
               t.args[1] isa FunctionTerm && t.args[1].f === (|)
            t.args[1]
        else
            nothing
        end
        bar === nothing || _refuse_r_minus_one_bar(bar, param)
    end
    return nothing
end

# Inside a random-effect bar the slope-only spelling is `0 + x` (`_re_kind`); `-1 + x`
# is not read as dropping the intercept there, so the hint names `0 + x` only.
function _refuse_r_minus_one_bar(bar::FunctionTerm, param::Symbol)
    lhs = bar.args[1]
    if _is_r_minus_one_term(lhs)
        throw(ArgumentError(
            "drm: the random-effect term `($lhs | $(_bar_text(bar.args[2])))` in the `$param` " *
            "formula uses R's `x - 1` spelling on the left of the bar; StatsModels does not " *
            "treat that as 'no intercept'. For a slope without a random intercept write " *
            "`(0 + x | g)` instead."))
    elseif lhs isa FunctionTerm && lhs.f === (|)
        _refuse_r_minus_one_bar(lhs, param)
    end
    return nothing
end

function _require_no_r_minus_one(f::Union{DrmFormula,BivariateDrmFormula})
    for (p, rhs) in f.forms
        _refuse_r_minus_one(rhs, p)
    end
    return nothing
end

# ── nested and compound random-effect groupings ─────────────────────────────
#
# A random-effect bar groups by ONE plain column: `(1 | g)`. `(1 | g / h)`, `(1 | g & h)`,
# `(1 | h %in% g)`, `(1 | g:h)` and `(1 | f(g))` put an expression after the bar. They reached
# `_split_ranef`, which read `.sym` off a `FunctionTerm` and leaked "type FunctionTerm has no
# field sym" (a FieldError on Julia 1.12 and later). drmTMB refuses the same terms with
# "Random-effect grouping terms must be simple variables", so this is a refusal that names the
# term and the spelling that works: one column per grouping, `(1 | g) + (1 | gh)`.
# Source text of a term: the original expression, with R's `h %in% g` (which Julia reads as
# `(h % in) % g`) written back the way the user typed it.
function _bar_expr_label(t::FunctionTerm)
    if t.f === (%) && length(t.args) == 2 && t.args[1] isa FunctionTerm && t.args[1].f === (%) &&
       length(t.args[1].args) == 2 && t.args[1].args[2] isa Term && t.args[1].args[2].sym === :in
        return string(_bar_text(t.args[1].args[1]), " %in% ", _bar_text(t.args[2]))
    end
    return string(t.exorig)
end
_bar_text(t::FunctionTerm) = _bar_expr_label(t)
_bar_text(t) = string(t)

# The two plain columns an `a / b`, `a & b`, `a:b` or `b %in% a` grouping is made of, as
# `(op, a, b)` with `a` the outer column, or `nothing` when it is not that shape.
function _bar_pair(grp)
    grp isa FunctionTerm || return nothing
    if grp.f === (%) && length(grp.args) == 2 && grp.args[1] isa FunctionTerm && grp.args[1].f === (%) &&
       length(grp.args[1].args) == 2 && grp.args[1].args[2] isa Term && grp.args[1].args[2].sym === :in
        b, a = grp.args[1].args[1], grp.args[2]
        return (a isa Term && b isa Term) ? (:in, a.sym, b.sym) : nothing
    end
    (grp.f in (/, &, :) && length(grp.args) == 2 && all(x -> x isa Term, grp.args)) || return nothing
    return (grp.f === (/) ? :nest : :inter, grp.args[1].sym, grp.args[2].sym)
end

function _refuse_bar_group(lhs::AbstractString, glabel::AbstractString, pair)
    what = pair === nothing ? "an expression" :
           pair[1] === :nest ? "the nested spelling `/`" :
           pair[1] === :in ? "the nested spelling `%in%`" : "an interaction of two columns"
    fix = if pair === nothing
        "Create a plain column first and group by it."
    else
        a, b = pair[2], pair[3]; col = string(a, "_", b)
        make = "add a column `$col = string.($a, \":\", $b)` to the data"
        spell = pair[1] === :nest ? "`($lhs | $a) + ($lhs | $col)`" : "`($lhs | $col)`"
        "To get this model, $make and write $spell."
    end
    throw(ArgumentError("drm: the random-effect term `($lhs | $glabel)` groups by `$glabel`, " *
        "$what rather than one plain column, and this is not supported (drmTMB refuses it too: " *
        "\"Random-effect grouping terms must be simple variables\"). $fix"))
end

# `bar` is a `(lhs | g)` FunctionTerm. `(lhs | label | g)` stores the label inside lhs.
function _require_plain_bar_group(bar::FunctionTerm)
    length(bar.args) == 2 || return nothing
    grp = bar.args[2]
    grp isa Term && return nothing
    # `(1 | p | phylo(species))`: a structured marker is a valid group spelling.
    grp isa FunctionTerm && _is_structured_or_temporal_marker(grp) && return nothing
    _refuse_bar_group(_bar_text(bar.args[1]), _bar_text(grp), _bar_pair(grp))
end

function _require_simple_bar_groups(f::Union{DrmFormula,BivariateDrmFormula})
    for (_, rhs) in f.forms
        for t in _rhs_terms(rhs)
            t isa FunctionTerm || continue
            if t.f === (|)
                _require_plain_bar_group(t)
            elseif t.f === (:) && length(t.args) == 2 && t.args[1] isa FunctionTerm && t.args[1].f === (|)
                # `(1 | g:h)` parses as `(1 | g):h` because `:` binds looser than `|`.
                inner = t.args[1]; g1 = inner.args[2]; h1 = t.args[2]
                pair = (g1 isa Term && h1 isa Term) ? (:inter, g1.sym, h1.sym) : nothing
                _refuse_bar_group(_bar_text(inner.args[1]), string(_bar_text(g1), ":", _bar_text(h1)), pair)
            elseif _is_structured_or_temporal_marker(t) && !isempty(t.args) &&
                   t.args[1] isa FunctionTerm && t.args[1].f === (|)
                _require_plain_bar_group(t.args[1])
            end
        end
    end
    return nothing
end

# ── red team (2026-11-08): `sd(g) ~ …` needs at least two groups ──────────────
#
# One group gives no between-group variation, so a random-effect SD cannot be
# estimated. The Gaussian ordinary route used to fit this anyway (boundary
# estimates +-8 on the log-SD scale, a singular-Hessian warning only) while
# drmTMB refuses it, and the other families failed later with "group-level design
# is rank deficient", which does not name the cause.
function _require_sd_group_levels(f::DrmFormula, data)
    for item in _sd_target_parts(f)
        grp = item.target.group
        col = _maybe_table_column(data, grp)
        col isa AbstractVector || continue
        nlev = length(unique(_group_key.(skipmissing(col))))
        nlev >= 2 && continue
        throw(ArgumentError("drm: `sd($grp) ~ …` models the SD of the random effects over the levels of " *
            "`$grp`, but `$grp` has $(nlev == 0 ? "no observed level" : "only one level") in the data. " *
            "At least two groups are needed to estimate a random-effect SD; check the grouping column, " *
            "or drop the `sd()` formula and the random effect."))
    end
    return nothing
end

# ── #1026: phylo labels are matched by name, never by position ───────────────
#
# Called by the tip matchers once neither every label is a tip name nor every
# label an integer tip index. Labels that carry names (strings, symbols,
# categorical levels) are refused: mapping them to tips by first-seen order put
# species on the wrong tips without a warning whenever the level count equalled
# the tip count. Purely numeric labels (codes outside `1:n_tips`) carry no name
# to match, so the caller keeps its positional fallback for them.
function _refuse_unmatched_tip_labels(labels, leaf_names; context::AbstractString = "drm")
    all(l -> l isa Real, labels) && return nothing
    tips = Set(String.(leaf_names))
    keys_ = unique(string.(labels))
    unmatched = filter(k -> !(k in tips), keys_)
    show_some(v) = join(("\"$x\"" for x in first(v, 3)), ", ") * (length(v) > 3 ? ", …" : "")
    throw(ArgumentError("$context: phylo group labels must be the tree's tip names or " *
        "integer tip indices 1:$(length(leaf_names)). $(length(unmatched)) of " *
        "$(length(keys_)) label(s) are not tip names (e.g. $(show_some(unmatched))); " *
        "tree tips include $(show_some(collect(leaf_names))). Labels are matched by name, " *
        "not by order of appearance — rename the labels or the tree tips so they agree."))
end

# ── #1020: user covariance on the bivariate routes ───────────────────────────
#
# `isposdef(Symmetric(C))` reads one triangle: an asymmetric matrix, or a NaN in
# the ignored triangle, passed. Same rule as the univariate
# `_checked_relmat_symmetric`, plus an explicit finite check that names the cell.
function _require_symmetric_finite_covariance(C::AbstractMatrix, label::AbstractString)
    size(C, 1) == size(C, 2) || throw(ArgumentError(
        "drm: $label must be a square covariance matrix; got $(size(C, 1))×$(size(C, 2))."))
    for I in CartesianIndices(C)
        v = C[I]
        v isa Real || throw(ArgumentError(
            "drm: $label must contain real numeric values; row $(I[1]), column $(I[2]) has $(repr(v))."))
        isfinite(v) ||
            throw(ArgumentError("drm: $label contains a non-finite value ($v) at row " *
                "$(I[1]), column $(I[2])."))
    end
    Cm = Matrix{Float64}(C)
    # A finite entry outside the Float64 range (e.g. BigFloat 1e400) becomes Inf
    # on conversion, so the returned matrix is checked too (W10D-04-F5).
    for I in CartesianIndices(Cm)
        isfinite(Cm[I]) ||
            throw(ArgumentError("drm: $label has a value at row $(I[1]), column $(I[2]) " *
                "that is outside the Float64 range ($(C[I]))."))
    end
    # Compare on a power-of-two-scaled matrix: norm(Cm) can overflow for finite
    # entries near floatmax and make the tolerance infinite (W10D-04-F3). The
    # scaling is exact (ldexp) and the tolerance relative, so ordinary matrices
    # get the same verdict.
    s = maximum(abs, Cm; init = 0.0)
    Cs = s > 0 ? ldexp.(Cm, -exponent(s)) : Cm
    isapprox(Cs, Cs'; rtol = sqrt(eps(Float64))) ||
        throw(ArgumentError("drm: $label is not symmetric (outside a sqrt(eps) relative " *
            "tolerance); only one triangle would be used. Check how the matrix was built."))
    return Cm
end

# ── #1014: known sampling variances ─────────────────────────────────────────
function _require_meta_V_variances(vv, name)
    # Non-negative, like drmTMB (`validate_known_v_diag` refuses only negative and
    # non-finite values; a zero-variance study is legitimate). The fitted variance
    # is v + σ², so a zero v is numerically safe.
    for (i, v) in pairs(vv)
        (v isa Real && isfinite(v) && v >= 0) ||
            throw(ArgumentError("drm: `meta_V($name)` sampling variances must be finite and " *
                "non-negative real numbers; row $i has $(repr(v))."))
        # A finite BigFloat or BigInt can overflow the fitters' Float64 arithmetic.
        isfinite(Float64(v)) || throw(ArgumentError(
            "drm: `meta_V($name)` sampling variance at row $i is outside the Float64 range ($v)."))
    end
    return nothing
end

# ── #957: `A` matched to the data by label ──────────────────────────────────
#
# Rows and columns of the relatedness matrix `A` used to be taken as the levels
# of the `animal(1 | g)` group in order of first appearance, with no check: a
# matrix in sorted-id order (the natural export from a pedigree tool) gave a
# different, silently wrong fit. `A` is now matched by label when labels are
# given, either as a table whose column names are the labels or as a plain
# matrix plus `ids = …` (the label of each row). An unlabelled matrix keeps the
# old first-appearance convention and warns on every call (a second call with a
# differently ordered matrix must not be silent).

_animal_group(f::DrmFormula) = _marker_group(f, animal)

function _marker_group(f::DrmFormula, marker)
    for (_, rhs) in f.forms
        g = _animal_group_term(rhs, marker)
        g === nothing || return g
    end
    return nothing
end

function _animal_group_term(t, marker = animal)
    if t isa Tuple || t isa AbstractVector
        for s in t
            g = _animal_group_term(s, marker)
            g === nothing || return g
        end
    elseif t isa FunctionTerm
        if t.f === marker
            bar = t.args[1]
            (bar isa FunctionTerm && length(bar.args) == 2 && bar.args[2] isa Term) &&
                return bar.args[2].sym
        end
        for a in t.args
            g = _animal_group_term(a, marker)
            g === nothing || return g
        end
    end
    return nothing
end

"""
    _ainv_as_labelled_A(f, data, A, Ainv, ids) -> (A, ids)

Gaussian and Gamma animal routes read the relatedness matrix `A` (covariance), not
a precision. For `Ainv = …` (drmTMB's `animal(…, Ainv = Ainv)`; rows in the order
of first appearance of the animal group in `data`, as for Poisson / NB2 / Binomial)
return the covariance `A = Ainv⁻¹` with `ids` set to those first-seen levels, so
the fitted model is exactly the one `A = inv(Ainv)` would give and no
"unlabelled `A`" warning fires. `Ainv` is validated like the Poisson route:
square, finite, symmetric, positive definite, one row per level. Without `Ainv`
the inputs are returned unchanged.
"""
function _ainv_as_labelled_A(f::DrmFormula, data, A, Ainv, ids)
    Ainv === nothing && return A, ids
    A === nothing || throw(ArgumentError(
        "drm: supply the animal relatedness as `A = …` or as the precision `Ainv = …`, not both."))
    ids === nothing || throw(ArgumentError(
        "drm: `ids = …` labels the rows of `A`; the rows of `Ainv` follow the order of " *
        "first appearance of the animal group in the data."))
    grp = _animal_group(f)
    grp === nothing && throw(ArgumentError(
        "drm: `Ainv = …` was supplied but the formula has no `animal(…)` term, so `Ainv` " *
        "would be ignored. Add the marker to the formula or drop the `Ainv` argument."))
    Ainv isa AbstractMatrix || throw(ArgumentError("drm: `Ainv` must be a numeric matrix."))
    levels = unique(_group_key.(_table_column(data, grp)))
    G = length(levels)
    size(Ainv) == (G, G) || throw(ArgumentError(
        "drm: animal `Ainv` must be a $(G)×$(G) precision matrix ordered by the first-seen levels of `$(grp)`."))
    M = Matrix{Float64}(Ainv)
    all(isfinite, M) || throw(ArgumentError("drm: animal `Ainv` must contain only finite values."))
    # The same absolute tolerance as isapprox(M, M'; atol), written out: isapprox
    # also forms 0 * norm(M), which is NaN when norm(M) overflows on finite entries.
    norm(M .- M') <= 1e-8 * max(1.0, maximum(abs, M)) || throw(ArgumentError(
        "drm: animal `Ainv` must be symmetric."))
    # (M .+ M') ./ 2 overflows for finite entries above floatmax / 2, e.g. the
    # inverse of a 1e-308 precision (W10D-04-F2); _sym_mid avoids that.
    ch = cholesky(Symmetric(_sym_mid.(M, M')); check = false)
    issuccess(ch) || throw(ArgumentError("drm: animal `Ainv` must be positive definite."))
    Acov = Matrix(inv(ch))
    return Matrix(Symmetric(_sym_mid.(Acov, Acov'))), levels
end

# Format a non-missing finite pedigree label; integral floats (e.g. Float64 columns
# holding NaN or 0.0 for unknown founders alongside integer IDs) match integer labels.
function _pedigree_key_string(v)
    if v isa AbstractFloat && isfinite(v) && isinteger(v) && abs(v) <= 9.007199254740992e15
        return string(Int64(v))
    end
    return strip(string(_group_key(v)))
end

# Normalize a pedigree parent entry: `missing`, `nothing`, `NaN`, `""`, and `"0"`
# represent an unknown founder parent (matching drmTMB's `animal(..., pedigree =)`).
function _pedigree_parent_key(v)
    (v === nothing || ismissing(v)) && return nothing
    v isa AbstractFloat && isnan(v) && return nothing
    s = _pedigree_key_string(v)
    (isempty(s) || s == "0") && return nothing
    return s
end

function _pedigree_id_key(v)
    (v === nothing || ismissing(v)) &&
        throw(ArgumentError("drm: animal pedigree `id` column must not contain missing values."))
    v isa AbstractFloat && !isfinite(v) &&
        throw(ArgumentError("drm: animal pedigree `id` column must not contain non-finite values."))
    s = _pedigree_key_string(v)
    isempty(s) && throw(ArgumentError("drm: animal pedigree `id` column must not contain empty labels."))
    return s
end

"""
    _pedigree_to_relatedness(pedigree) -> (A::Matrix{Float64}, ids::Vector{String})

Build the dense additive genetic relationship matrix `A` from a pedigree table
with columns `id`, `dam`, and `sire` (drmTMB's `animal(..., pedigree = pedigree)`).
Unknown parents may be `missing`, `nothing`, `""`, or `"0"`. Individuals may
appear in any row order; parents are topologically sorted before computing `A`
via the tabular method (capturing inbreeding `A[i, i] = 1 + 0.5 * A[d, s]`).
"""
function _pedigree_to_relatedness(pedigree)
    Tables.istable(pedigree) || throw(ArgumentError(
        "drm: animal `pedigree` must be a Tables.jl-compatible table with columns `id`, `dam`, and `sire`."))
    cols = Tables.columntable(pedigree)
    for req in (:id, :dam, :sire)
        haskey(cols, req) || throw(ArgumentError(
            "drm: animal `pedigree` must contain columns `id`, `dam`, and `sire` (missing `$req`)."))
    end
    id_col, dam_col, sire_col = cols.id, cols.dam, cols.sire
    n = length(id_col)
    n > 0 || throw(ArgumentError("drm: animal `pedigree` must contain at least one row."))
    length(dam_col) == n && length(sire_col) == n || throw(ArgumentError(
        "drm: animal `pedigree` columns `id`, `dam`, and `sire` must have equal length."))

    raw_ids = Vector{String}(undef, n)
    id_to_raw = Dict{String,Int}()
    for i in 1:n
        k = _pedigree_id_key(id_col[i])
        haskey(id_to_raw, k) && throw(ArgumentError(
            "drm: animal pedigree `id` values must be unique (duplicated id: \"$k\")."))
        raw_ids[i] = k
        id_to_raw[k] = i
    end

    raw_dam = zeros(Int, n)
    raw_sire = zeros(Int, n)
    children = [Int[] for _ in 1:n]
    indeg = zeros(Int, n)
    for i in 1:n
        dk = _pedigree_parent_key(dam_col[i])
        if dk !== nothing
            haskey(id_to_raw, dk) || throw(ArgumentError(
                "drm: animal pedigree parents must appear in the `id` column (missing parent id: \"$dk\")."))
            d = id_to_raw[dk]
            raw_dam[i] = d
            push!(children[d], i)
            indeg[i] += 1
        end
        sk = _pedigree_parent_key(sire_col[i])
        if sk !== nothing
            haskey(id_to_raw, sk) || throw(ArgumentError(
                "drm: animal pedigree parents must appear in the `id` column (missing parent id: \"$sk\")."))
            s = id_to_raw[sk]
            raw_sire[i] = s
            if s != raw_dam[i]
                push!(children[s], i)
                indeg[i] += 1
            end
        end
    end

    # Kahn topological sort so parents always precede offspring regardless of input row order.
    queue = Int[i for i in 1:n if indeg[i] == 0]
    order = Int[]
    sizehint!(order, n)
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        push!(order, u)
        for v in children[u]
            indeg[v] -= 1
            indeg[v] == 0 && push!(queue, v)
        end
    end
    if length(order) != n
        unresolved = [raw_ids[i] for i in 1:n if indeg[i] > 0]
        throw(ArgumentError(
            "drm: animal pedigree must not contain parent-offspring cycles " *
            "(could not resolve: $(join(repr.(unresolved), ", ")))."))
    end

    topo_pos = zeros(Int, n)
    for (tp, raw_i) in enumerate(order)
        topo_pos[raw_i] = tp
    end

    # Exact tabular additive genetic relationship matrix A.
    A = zeros(Float64, n, n)
    @inbounds for i in 1:n
        ri = order[i]
        d = raw_dam[ri] == 0 ? 0 : topo_pos[raw_dam[ri]]
        s = raw_sire[ri] == 0 ? 0 : topo_pos[raw_sire[ri]]
        for j in 1:(i - 1)
            val = 0.0
            d > 0 && (val += 0.5 * A[j, d])
            s > 0 && (val += 0.5 * A[j, s])
            A[i, j] = val
            A[j, i] = val
        end
        A[i, i] = (d > 0 && s > 0) ? (1.0 + 0.5 * A[d, s]) : 1.0
    end
    ids_topo = String[raw_ids[ri] for ri in order]
    return A, ids_topo
end

function _pedigree_as_labelled_A(f::DrmFormula, pedigree, A, Ainv, ids)
    pedigree === nothing && return A, ids
    A === nothing && Ainv === nothing || throw(ArgumentError(
        "drm: supply animal relatedness via `A`, `Ainv`, or `pedigree`, not more than one."))
    ids === nothing || throw(ArgumentError(
        "drm: do not pass `ids` together with `pedigree`; the pedigree table supplies its own `id` labels."))
    _animal_group(f) === nothing && throw(ArgumentError(
        "drm: `pedigree = ...` was supplied but the formula has no `animal(...)` term."))
    return _pedigree_to_relatedness(pedigree)
end

"""
    _resolve_relatedness_labels(f, data, A, ids) -> A′

Return `A` with its rows and columns in the order the fitters expect (the
levels of the `animal(1 | g)` group in order of first appearance), matching by
label when `A` is a table (column names are the labels) or `ids` is given.
Levels without a row in `A` are an `ArgumentError`; rows of `A` for labels not
in the data are dropped (the marginal of `A` over the observed labels).
"""
function _resolve_relatedness_labels(f::DrmFormula, data, A, ids; coords = nothing)
    if A === nothing
        (ids === nothing || coords !== nothing) ||
            throw(ArgumentError("drm: `ids = …` labels the rows of the relatedness matrix " *
                "`A` or of the site coordinates `coords`, but neither was supplied."))
        return nothing
    end
    labels_A, M = if ids !== nothing
        (collect(ids), A isa AbstractMatrix ? A : Tables.matrix(A))
    elseif !(A isa AbstractMatrix) && Tables.istable(A)
        (String.(collect(Tables.columnnames(Tables.columns(A)))), Tables.matrix(A))
    else
        (nothing, A)
    end
    grp = _animal_group(f)
    grp === nothing && return M      # no animal() term: the #1010 guard has already refused `A`
    if labels_A === nothing
        # once per bootstrap_ci / profile call: its refits run under `_without_boundary_warnings`
        get(task_local_storage(), :drm_quiet_boundary, false) === true && return M
        # the R bridge already matched `A` to this grouping column by label
        get(task_local_storage(), :drm_labels_aligned_A, nothing) === grp && return M
        @warn "drm: `A` has no labels, so its rows and columns are taken to be the levels " *
              "of `$grp` in order of first appearance in the data. Pass `ids = …` (the " *
              "label of each row of `A`), or `A` as a table whose column names are the " *
              "labels, to match `A` by label instead."
        return M
    end
    n = length(labels_A)
    size(M) == (n, n) ||
        throw(ArgumentError("drm: `A` is $(size(M, 1))×$(size(M, 2)) but has $n label(s); " *
            "give one label per row."))
    pos = Dict{String,Int}()
    for (i, l) in enumerate(labels_A)
        k = string(_group_key(l))
        haskey(pos, k) &&
            throw(ArgumentError("drm: the label \"$k\" appears more than once in the labels of `A`."))
        pos[k] = i
    end
    levels = unique(_group_key.(_table_column(data, grp)))   # `_group_index` order
    absent = [string(l) for l in levels if !haskey(pos, string(l))]
    isempty(absent) ||
        throw(ArgumentError("drm: $(length(absent)) level(s) of `$grp` have no row in `A` " *
            "(e.g. " * join(("\"$x\"" for x in first(absent, 3)), ", ") *
            (length(absent) > 3 ? ", …" : "") * "). Every level must be one of the labels of `A`."))
    perm = [pos[string(l)] for l in levels]
    return Matrix{Float64}(M)[perm, perm]
end

# ── #957 (spatial half): `coords` matched to the sites by label ────────────
#
# Row k of `coords` used to be the k-th level of the `spatial(1 | site)` group in
# first-appearance order, checked only by row count; a matrix sorted by site id
# gave a different likelihood and a collapsed range with `converged = true`.
# Same contract as `A`: labels come from `ids = …` (one per row of `coords`) or
# from a Dict keyed by site label; an unlabelled matrix keeps the old convention
# and warns on every call. `ids` labels `A` when the formula has an
# `animal()` term, otherwise `coords`.

function _warn_unlabelled_coords(grp)
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return nothing
    @warn "drm: `coords` has no labels, so its rows are taken to be the levels of `$grp` " *
          "in order of first appearance in the data. Pass `ids = …` (the site label of each " *
          "row of `coords`), or `coords` as a Dict keyed by site label, to match `coords` " *
          "by label instead."
    return nothing
end

"""
    _resolve_coords_labels(f, data, coords, ids) -> coords′

Return `coords` with its rows in the order the spatial fitters expect (the levels
of the `spatial(1 | g)` group in order of first appearance), matching by site
label when `coords` is a `Dict` (site label => coordinate) or `ids` labels its
rows. A level with no coordinates is an `ArgumentError`; coordinates for sites not
in the data are dropped.
"""
function _resolve_coords_labels(f::DrmFormula, data, coords, ids)
    coords === nothing && return nothing
    grp = _marker_group(f, spatial)
    grp === nothing && return coords          # no spatial() term: the entry guard handles `coords`
    labels_c, M = if coords isa AbstractDict
        ks = collect(keys(coords))
        rows = [v isa Real ? [Float64(v)] : Float64.(collect(v)) for v in values(coords)]
        length(unique(length.(rows))) <= 1 ||
            throw(ArgumentError("drm: the coordinates in `coords` have different lengths."))
        (ks, isempty(rows) ? zeros(0, 0) : permutedims(reduce(hcat, rows)))
    elseif ids !== nothing && _animal_group(f) === nothing
        (collect(ids), coords)
    else
        (nothing, coords)
    end
    if labels_c === nothing
        _warn_unlabelled_coords(grp)
        return coords
    end
    isvec = M isa AbstractVector
    n = length(labels_c)
    size(M, 1) == n ||
        throw(ArgumentError("drm: `coords` has $(size(M, 1)) row(s) but $n label(s); " *
            "give one label per row."))
    pos = Dict{String,Int}()
    for (i, l) in enumerate(labels_c)
        k = string(_group_key(l))
        haskey(pos, k) &&
            throw(ArgumentError("drm: the label \"$k\" appears more than once in the labels of `coords`."))
        pos[k] = i
    end
    levels = unique(_group_key.(_table_column(data, grp)))   # `_group_index` order
    absent = [string(l) for l in levels if !haskey(pos, string(l))]
    isempty(absent) ||
        throw(ArgumentError("drm: $(length(absent)) level(s) of `$grp` have no row in `coords` " *
            "(e.g. " * join(("\"$x\"" for x in first(absent, 3)), ", ") *
            (length(absent) > 3 ? ", …" : "") * "). Every level must be one of the labels of `coords`."))
    perm = [pos[string(l)] for l in levels]
    return isvec ? Vector{Float64}(M)[perm] : Matrix{Float64}(M)[perm, :]
end

# #1351: a bare `@formula(...)` passed to `drm` used to fall through to MethodError.
function drm(f::FormulaTerm, fam; kwargs...)
    throw(ArgumentError(
        "drm: `formula` must be created with `drm_formula()` or `bf()`. " *
        "Wrap your formulas, e.g. `bf(@formula(y ~ x), @formula(sigma ~ 1))`."))
end

# The top-level terms of a right-hand side, and the factors of an `&` / `*` interaction.
# Arguments of other calls are not visited: `sum(a:b)` is a valid use of `:`.
function _each_formula_subterm(t)
    t isa Tuple && return mapreduce(_each_formula_subterm, vcat, t; init = AbstractTerm[])
    t isa InteractionTerm && return _each_formula_subterm(Tuple(t.terms))
    return t isa AbstractTerm ? AbstractTerm[t] : AbstractTerm[]
end

# The operand the user wrote next to `:`. Julia reads `a + b:c + d` as `(a + b):(c + d)`, so
# it is the last term of the left side (`pick = last`) and the first of the right side.
_colon_operand(t, pick) =
    t isa FunctionTerm && t.f in (+, -, *, |) ? _colon_operand(pick(t.args), pick) : t

# R-style `a:b` in a `@formula` is Julia's `Colon` call, not StatsModels' `&` interaction.
function _check_r_colon_interactions(rhs, response::Symbol)
    for t in _each_formula_subterm(rhs)
        t isa FunctionTerm && t.f === (:) || continue
        ops = _bar_text.([_colon_operand(first(t.args), last); t.args[2:end-1];
                          _colon_operand(last(t.args), first)])
        throw(ArgumentError(
            "drm: `$(join(ops, ":"))` in a `$response ~ …` formula is R's spelling of an " *
            "interaction. Julia parses `:` as a range, and it binds looser than `+`. " *
            "Use `$(join(ops, " & "))` for the interaction alone, or `$(join(ops, " * "))` " *
            "to add the main effects as well."))
    end
    return nothing
end

"""R-style `x1:x2` parses as a Julia range and then fails in `modelcols` with a raw `MethodError`."""
function _rethrow_formula_build_hint(e)
    if e isa MethodError
        msg = sprint(showerror, e)
        if occursin("StepRangeLen", msg) || occursin("StepRange{", msg)
            throw(ArgumentError(
                "drm: Julia parses `x1:x2` as a numeric range, not an interaction. " *
                "Use `x1 & x2` or `x1 * x2` for an interaction (drmTMB's `x1:x2` spelling)."))
        end
    end
    rethrow(e)
end
