# poly_term.jl -- `poly(x, d)` in a Julia `@formula`: R's orthogonal polynomial basis.
#
# `@formula(y ~ poly(x1, 2))` used to fail with `UndefVarError: poly` raised by the macro (the
# function name is looked up in the caller's scope) before DRModels saw the model. `poly` is now
# exported, so the term parses, and it is a STATEFUL formula term like R's: every fit computes the
# basis from its own data and stores it in the fit (as `alpha` and `norm2`, R's own names), so
# `predict(fit, newdata)` rebuilds that fit's TRAINING basis at the new rows instead of a basis of
# the new rows. A `bf(...)` object holds no basis: reusing it for a second fit gives the same result
# as a fresh one, as R recomputes `poly` on every call.
#
# Basis (R's `stats::poly(x, degree)`, `raw = FALSE`): three-term recurrence on the centred data,
#   Z0 = 1,  Z1 = x - alpha1,  Z_{i+1} = (x - alpha_i) Z_i - (norm2_{i+1} / norm2_i) Z_{i-1},
#   alpha_i = sum(x Z_i^2) / sum(Z_i^2),  norm2_{i+1} = sum(Z_i^2),
# columns Z_1..Z_d divided by sqrt(norm2_2..norm2_{d+1}) (so each has sum of squares 1 on the
# fitting data). Coefficients are therefore R's, named `poly(x1, 2)1`, `poly(x1, 2)2`.
#
# Supported: `poly(column, integer degree >= 1)` on a fixed-effect formula (`mu` or any other
# distributional parameter), alone or combined with other terms and interactions. Refused with a
# message: a degree that is not a positive integer below the number of distinct values, an argument
# other than a plain column, and a direct call outside a formula. Only the positional form
# `poly(x, d)` with a literal integer `d` is accepted: `@formula` itself rejects keyword arguments
# (`raw = true`, `degree = 2`, `coefs = ...`) with its own parser error before DRModels runs, and
# several variables are refused here (write powers as function terms, or use the R bridge).

using StatsModels: AbstractTerm, FunctionTerm, ConstantTerm, Term, Schema
import StatsModels: apply_schema, modelcols, width, terms, termvars
import StatsAPI: coefnames

"""
    poly(x, degree)

R's orthogonal polynomial basis, for use inside a `@formula`, e.g.
`@formula(y ~ poly(x1, 2))`. The columns are those of `stats::poly(x1, 2)` and the coefficients
are named `poly(x1, 2)1`, `poly(x1, 2)2`, so the main-term names match drmTMB's (interaction
names use DRModels' `&`, as for every term). Every fit computes the basis from its own rows and
stores it in the fit; `predict(fit, newdata)` uses the basis of that fit. Only `poly(column, d)`
with a plain column and a literal positive integer degree is supported: `raw = true`,
`degree = 2` and `coefs = ...` are rejected by `@formula` itself. Needs `using DRModels` (or
write `DRModels.poly` in the formula after a plain `import DRModels`). Calling `poly` outside a
formula throws.
"""
poly(args...; kwargs...) = throw(ArgumentError(
    "`poly` is a formula term, not a function: write it inside a formula, " *
    "e.g. `@formula(y ~ poly(x1, 2))`."))

struct PolyTerm <: AbstractTerm
    sym::Symbol
    degree::Int
    alpha::Vector{Float64}
    norm2::Vector{Float64}          # length degree + 2; norm2[1] = 1 and norm2[2] = n as in R
    # W7D-W04-F1: the recurrence runs in CENTRED coordinates, as R's QR construction does.
    # `alpha` keeps R's absolute values (`alphac .+ center`); the columns are built from
    # `x .- center` and `alphac`, so a large `x` (e.g. 1.7e9 time stamps) does not round
    # away the centring correction when `center + alphac` is formed.
    center::Float64
    alphac::Vector{Float64}
end
# Uncentred form (absolute `alpha`), as before.
PolyTerm(sym::Symbol, degree::Integer, alpha::AbstractVector{<:Real}, norm2::AbstractVector{<:Real}) =
    PolyTerm(sym, Int(degree), Vector{Float64}(alpha), Vector{Float64}(norm2), 0.0,
             Vector{Float64}(alpha))

width(t::PolyTerm) = t.degree
termvars(t::PolyTerm) = [t.sym]
coefnames(t::PolyTerm) = ["poly($(t.sym), $(t.degree))$j" for j in 1:t.degree]
Base.show(io::IO, t::PolyTerm) = print(io, "poly($(t.sym), $(t.degree))")

# Key under which a poly term's stored basis sits in the (cached) schema.
_poly_key(sym::Symbol, degree::Integer) = Term(Symbol("poly($sym, $degree)"))

function _poly_args(t::FunctionTerm{typeof(poly)})
    ok = length(t.args) == 2 && t.args[1] isa Term && t.args[2] isa ConstantTerm
    ok || throw(ArgumentError(
        "poly(x, degree): `$(t.exorig)` is not supported. Use `poly(column, degree)` with a plain " *
        "numeric column and an integer degree, e.g. `poly(x1, 2)`. A transformed argument and several " *
        "variables are not supported; write the powers as function terms instead."))
    deg = t.args[2].n
    valid = deg isa Integer ||
            (deg isa AbstractFloat && isfinite(deg) && isinteger(deg))
    valid && 1 <= deg <= typemax(Int) || throw(ArgumentError(
        "poly(x, degree): the degree in `$(t.exorig)` must be a positive integer representable as Int."))
    return t.args[1].sym, Int(deg)
end

# Keep fitting and prediction consistent, including columns whose declared type
# permits missing values but whose actual rows are complete.
function _poly_numeric_column(col, sym::Symbol, degree::Int)
    col isa AbstractVector && nonmissingtype(eltype(col)) <: Real || throw(ArgumentError(
        "poly($sym, $degree): `$sym` must be a numeric column."))
    any(ismissing, col) && throw(ArgumentError(
        "poly($sym, $degree): `$sym` contains `missing`; drop those rows first."))
    return collect(Float64, col)
end

# A ratio of finite positive norms can still overflow or round to zero.
function _poly_beta(norm2, i, sym, degree)
    beta = norm2[i + 1] / norm2[i]
    isfinite(beta) && beta > 0.0 || throw(ArgumentError(
        "poly($sym, $degree): invalid recurrence ratio at degree $i; rescale `$sym` or refit the model."))
    return beta
end

# R's recurrence on the fitting data -> stored basis.
function _poly_fit(x, sym::Symbol, degree::Int)
    degree >= 1 || throw(ArgumentError("poly($sym, $degree): `degree` must be a positive integer."))
    xs = _poly_numeric_column(x, sym, degree)
    all(isfinite, xs) || throw(ArgumentError("poly($sym, $degree): `$sym` must be finite."))
    # Signed zeros are distinct to `unique`, but identical in a polynomial basis.
    nvalues = length(unique(v -> iszero(v) ? 0.0 : v, xs))
    nvalues > degree || throw(ArgumentError(
        "poly($sym, $degree): `degree` must be less than the number of unique values of `$sym` " *
        "($nvalues)."))
    n = length(xs); xbar = sum(xs) / n
    isfinite(xbar) || throw(ArgumentError(
        "poly($sym, $degree): non-finite center; rescale `$sym` before fitting."))
    xc = xs .- xbar
    alpha = zeros(degree); norm2 = ones(degree + 2); norm2[2] = n
    Zprev = zeros(n); Z = ones(n)
    for i in 1:degree
        alpha[i] = sum(xc .* Z .^ 2) / norm2[i + 1]
        isfinite(alpha[i]) && isfinite(alpha[i] + xbar) || throw(ArgumentError(
            "poly($sym, $degree): non-finite recurrence coefficient at degree $i; rescale `$sym`."))
        beta = i > 1 ? _poly_beta(norm2, i, sym, degree) : 0.0
        Znew = (xc .- alpha[i]) .* Z .- beta .* Zprev
        Zprev, Z = Z, Znew
        n2 = sum(abs2, Z)
        isfinite(n2) && n2 > 0.0 || throw(ArgumentError(
            "poly($sym, $degree): the squared norm at degree $i must be finite and positive; " *
            "rescale `$sym` or reduce the degree."))
        # Rounded subnormal squares can leave a positive but inaccurate norm.
        # Check the normalized column without squaring the tiny values again.
        if n2 < floatmin(Float64)
            scale = sqrt(n2)
            isapprox(sum(z -> abs2(z / scale), Z), 1.0) || throw(ArgumentError(
                "poly($sym, $degree): loss of precision in the squared norm at degree $i; " *
                "rescale `$sym` or reduce the degree."))
        end
        norm2[i + 2] = n2
    end
    return PolyTerm(sym, degree, alpha .+ xbar, norm2, xbar, alpha)
end

function modelcols(t::PolyTerm, d::NamedTuple)
    sym, degree = t.sym, t.degree
    hasproperty(d, sym) || throw(ArgumentError(
        "poly($sym, $degree): column `$sym` is not in the data."))
    col = collect(getproperty(d, sym))
    # New data may arrive as `Vector{Any}`; accept it when every entry is a number.
    all(v -> v isa Union{Missing,Real}, col) && (col = convert(Array{Union{Missing,Float64}}, col))
    x = _poly_numeric_column(col, sym, degree)
    # Stored bases can also come from the uncentred compatibility constructor.
    degree >= 1 && length(t.alpha) == degree && length(t.alphac) == degree &&
        length(t.norm2) == degree + 2 && isfinite(t.center) &&
        all(isfinite, t.alpha) && all(isfinite, t.alphac) &&
        all(v -> isfinite(v) && v > 0.0, t.norm2) || throw(ArgumentError(
            "poly($sym, $degree): invalid stored polynomial basis; refit the model."))
    x .-= t.center
    n = length(x)
    Z = ones(n, degree + 1)
    Z[:, 2] .= x .- t.alphac[1]
    for i in 2:degree
        beta = _poly_beta(t.norm2, i, sym, degree)
        Z[:, i + 1] .= (x .- t.alphac[i]) .* Z[:, i] .- beta .* Z[:, i - 1]
    end
    out = Z[:, 2:end] ./ transpose(sqrt.(t.norm2[3:end]))
    # A NaN or Inf input row stays non-finite in its own row only, so the other rows of a
    # prediction remain usable. Finite input must give finite output.
    all(isfinite, view(out, isfinite.(x), :)) || throw(ArgumentError(
        "poly($sym, $degree): evaluating the stored basis produced non-finite values; " *
        "check the scale of `$sym`."))
    return out
end

# `@formula` leaves `poly(x, d)` as a FunctionTerm; the stored basis is looked up in the schema.
function apply_schema(t::FunctionTerm{typeof(poly)}, sch::Schema, Mod::Type)
    sym, degree = _poly_args(t)
    b = get(sch, _poly_key(sym, degree), nothing)
    b === nothing && throw(ArgumentError(
        "poly($sym, $degree): no stored basis for this term. The basis is computed when the model " *
        "is fitted and reused by `predict`; it cannot be rebuilt from new data alone."))
    return b
end

# Reserved `schema_cache` key (as `_FACTOR_LEVELS_KEY`): the poly bases of THIS fit, by term key.
# The cache lives in the fit's own copy of the formula (`_fit_formula`), never in the user's `bf(...)`
# object. Most non-Gaussian fitters build their designs without the `schema_cache`, so, like the factor
# levels, the basis is recorded once at the `drm` entry (`_record_factor_levels!`) from the rows that
# fit uses, and every later design of that fit, fit-time and `predict`, reads this one stored basis.
const _POLY_BASES_KEY = :__poly_bases__

# Complete rows as R's model frame would keep them: every column the formulas and the response
# name is present (and finite when numeric).
function _poly_complete_rows(f, tbl)
    isempty(tbl) && return falses(0)
    cols = Set{Symbol}()
    for (_, rhs) in f.forms
        c = _rhs_columns(rhs)
        c === nothing || union!(cols, c)
    end
    push!(cols, f.response)
    ok = trues(length(first(tbl)))
    for c in cols
        haskey(tbl, c) || continue
        col = tbl[c]
        col isa AbstractVector || continue
        length(col) == length(ok) || throw(ArgumentError(
            "poly: column `$c` has a different number of rows from the other data columns."))
        for (i, v) in enumerate(col)
            (ismissing(v) || (v isa Real && !isfinite(v))) && (ok[i] = false)
        end
    end
    return ok
end

# Never throws: a term whose basis cannot be built is recorded as absent, and `_design` then
# raises the specific refusal at fit time.
function _record_poly_bases!(f, data)
    hasproperty(f, :schema_cache) && hasproperty(f, :forms) || return nothing
    try
        found = Any[]
        for (_, rhs) in f.forms
            _collect_poly_terms!(found, rhs)
        end
        isempty(found) && return nothing
        tbl = Tables.columntable(data)
        ok = _poly_complete_rows(f, tbl)
        # The formula passed in is the fit's own copy (`_fit_formula`), so this dictionary is empty
        # unless this very fit entered `drm` before (a wrapper re-entering on the observed rows,
        # which rebuilds the same basis from the same complete rows).
        bases = Dict{Term,PolyTerm}()
        for t in found
            try
                sym, degree = _poly_args(t)
                haskey(tbl, sym) || continue
                col = tbl[sym]
                col isa AbstractVector && nonmissingtype(eltype(col)) <: Real || continue
                bases[_poly_key(sym, degree)] = _poly_fit(Float64.(col[ok]), sym, degree)
            catch _e
                _e isa InterruptException && rethrow()
            end
        end
        f.schema_cache[][_POLY_BASES_KEY] = bases
    catch _e
        _e isa InterruptException && rethrow()
    end
    return nothing
end

# Add the stored basis of every poly term of `rhs` to `sch` (a schema `_design` has just built, or
# the cached training schema). At fit time with nothing recorded, the basis comes from `data`
# (the fitting rows); in `predict` a missing basis is an error, never a basis of the new rows.
function _add_poly_schema!(sch::Schema, rhs, data, schema_cache, fitting::Bool)
    found = Any[]
    _collect_poly_terms!(found, rhs)
    isempty(found) && return sch
    stored = schema_cache === nothing ? nothing : get(schema_cache[], _POLY_BASES_KEY, nothing)
    for t in found
        sym, degree = _poly_args(t)
        key = _poly_key(sym, degree)
        haskey(sch, key) && continue
        b = stored isa Dict ? get(stored, key, nothing) : nothing
        if b === nothing
            fitting || throw(ArgumentError(
                "predict: the stored basis of poly($sym, $degree) is missing, and it cannot be " *
                "rebuilt from `newdata`. Refit the model with `drm` and predict again."))
            col = try
                _table_column(data, sym)
            catch e
                _missing_column_lookup(e) || rethrow()
                throw(ArgumentError("poly($sym, $degree): column `$sym` is not in the data."))
            end
            b = _poly_fit(col, sym, degree)
        end
        merge!(sch, Schema(key => b))
    end
    return sch
end

_collect_poly_terms!(out, t::FunctionTerm{typeof(poly)}) = (push!(out, t); out)
_collect_poly_terms!(out, t::Union{Tuple,AbstractVector}) = (foreach(x -> _collect_poly_terms!(out, x), t); out)
function _collect_poly_terms!(out, t)
    for p in (:terms, :args)
        hasproperty(t, p) || continue
        v = getproperty(t, p)
        v isa Union{Tuple,AbstractVector} && foreach(x -> _collect_poly_terms!(out, x), v)
    end
    return out
end
