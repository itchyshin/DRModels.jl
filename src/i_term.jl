# i_term.jl -- `I(expr)` in a Julia `@formula`: drmTMB's as-is arithmetic wrapper.
#
# R's `I(...)` and the R bridge evaluate a restricted arithmetic grammar over data
# columns. Native `@formula(y ~ I(x^2))` used to fail with `UndefVarError: I`
# before DRModels saw the model (or hit `LinearAlgebra.I` if LinearAlgebra was
# loaded). `I` is exported like `poly`: one expression, operators `+ - * / ^` only.

using LinearAlgebra
using StatsModels: AbstractTerm, FunctionTerm, ConstantTerm, Term
import StatsModels: apply_schema, modelcols, width, terms, termvars, Schema
import StatsAPI: coefnames
const _I_OPS = Set((+, -, *, /, ^))

"""
    I(expr)

R's `I(...)` wrapper for use inside a `@formula`, e.g. `@formula(y ~ x + I(x^2))`.
The expression is evaluated as restricted arithmetic (`+ - * / ^`) over numeric data
columns and numeric literals — never arbitrary Julia code. Coefficient names mirror the
formula spelling (e.g. `I(x^2)`). Call `I` only inside a formula; a direct call throws.

`I(n::Integer)` still returns the `n×n` identity operator (`LinearAlgebra.I`) for engine
code inside this package.

Needs `using DRModels` so `@formula` resolves `I` to this term.
"""
function I(n::Integer)
    return LinearAlgebra.I(n)
end

# Engine code uses `Matrix{T}(I, n, n)` with DRModels loaded; keep that on `typeof(I)`.
function Base.Matrix{T}(::typeof(I), m::Integer, n::Integer) where {T}
    m == n || throw(DimensionMismatch("identity matrix must be square"))
    return Matrix{T}(LinearAlgebra.I(m))
end

I(args...; kwargs...) = throw(ArgumentError(
    "`I` is a formula term, not a function: write it inside a formula, " *
    "e.g. `@formula(y ~ x + I(x^2))`. For an identity matrix, call `I(n::Integer)`."))

struct ITerm <: AbstractTerm
    inner::Any
    label::String
end

width(::ITerm) = 1
coefnames(t::ITerm) = [t.label]
Base.show(io::IO, t::ITerm) = print(io, t.label)

function _i_label(exorig::AbstractString)
    s = String(exorig)
    startswith(s, "I(") && endswith(s, ")") || return s
    inner = s[3:(end - 1)]
  # Julia's `@formula` pretty-printing spaces operators; drmTMB names do not.
    inner = replace(inner, r"\s*\^\s*" => "^")
    inner = replace(inner, r"\s*([+\-*/])\s*" => s"\1")
    return "I(" * inner * ")"
end

function _i_check_args(t::FunctionTerm{typeof(I)})
    length(t.args) == 1 ||
        throw(ArgumentError("I(...): `$(t.exorig)` is not supported. " *
            "Write `I(expr)` with exactly one arithmetic expression, e.g. `I(x^2)`."))
    return t.args[1]
end

function _i_termvars(term::Term, out::Vector{Symbol}=Symbol[])
    push!(out, term.sym)
    return out
end

_i_termvars(::ConstantTerm, out::Vector{Symbol}=Symbol[]) = out

function _i_termvars(t::FunctionTerm, out::Vector{Symbol}=Symbol[])
    t.f in _I_OPS || throw(ArgumentError(
        "I(...): only arithmetic (+, -, *, /, ^) over data columns and numeric literals " *
        "is supported; got `$(t.exorig)`."))
    for a in t.args
        _i_termvars(a, out)
    end
    return out
end

termvars(t::ITerm) = unique!(_i_termvars(t.inner))

function apply_schema(t::FunctionTerm{typeof(I)}, ::Schema, ::Type)
    inner = _i_check_args(t)
    return ITerm(inner, _i_label(string(t.exorig)))
end

function _i_collect(t::Term, d::NamedTuple)
    sym = t.sym
    hasproperty(d, sym) || throw(ArgumentError("I(...): column `$sym` is not in the data."))
    col = getproperty(d, sym)
    col isa AbstractVector || throw(ArgumentError("I(...): `$sym` must be a column in the data."))
    eltype(col) <: Real || throw(ArgumentError("I(...): `$sym` must be numeric."))
    any(ismissing, col) && throw(ArgumentError("I(...): `$sym` contains `missing`; drop those rows first."))
    v = Float64.(collect(col))
    all(isfinite, v) || throw(ArgumentError("I(...): `$sym` must be finite."))
    return v
end

_i_collect(c::ConstantTerm, ::NamedTuple) =
    c.n isa Number ? Float64(c.n) : throw(ArgumentError("I(...): numeric literals only (got `$(c.n)`)."))

function _i_collect(t::FunctionTerm, d::NamedTuple)
    t.f in _I_OPS || throw(ArgumentError(
        "I(...): only arithmetic (+, -, *, /, ^) is supported inside `I(...)`; got `$(t.exorig)`."))
    vals = Any[_i_collect(a, d) for a in t.args]
    op = t.f
    op === (+) && return broadcast(+, vals...)
    op === (-) && return length(vals) == 1 ? (-).(vals[1]) : broadcast(-, vals...)
    op === (*) && return broadcast(*, vals...)
    op === (/) && return broadcast(/, vals...)
    op === (^) && return broadcast(^, vals...)
    error("unreachable")
end

modelcols(t::ITerm, d::NamedTuple) = reshape(Float64.(_i_collect(t.inner, d)), :, 1)