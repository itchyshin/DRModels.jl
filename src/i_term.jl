# i_term.jl -- `I(expr)` in a Julia `@formula`: drmTMB's as-is arithmetic wrapper.
#
# R's `I(...)` and the R bridge evaluate a restricted arithmetic grammar over data
# columns. Native `@formula(y ~ I(x^2))` used to fail with `UndefVarError: I`
# before DRModels saw the model, or with a `MethodError` on `LinearAlgebra.I` if
# LinearAlgebra was loaded.
#
# `I` here IS `LinearAlgebra.I`: DRModels re-exports that one binding and does not
# define a function of its own. A second `I` owned by DRModels would clash with
# LinearAlgebra's export in any session that loads both (`I` then resolves to
# neither), and would replace the identity operator that the engine files use as
# a value (`Matrix{Float64}(I, n, n)`, `2.0 * I`).
#
# `@formula` records the callee, so `I(x^2)` arrives as a `FunctionTerm` whose
# function is `LinearAlgebra.I`. `bf` re-tags those terms with the package-owned
# marker `_i_asis` (`_i_mark` below), and the schema method dispatches on the
# marker. Dispatching on `LinearAlgebra.I` directly would be type piracy: a
# StatsModels function extended for a LinearAlgebra type.

using LinearAlgebra: I
using StatsModels: AbstractTerm, FunctionTerm, FormulaTerm, ConstantTerm, Term, InteractionTerm
import StatsModels: apply_schema, modelcols, width, terms, termvars, Schema
import StatsAPI: coefnames
const _I_OPS = Set((+, -, *, /, ^))

"""
    ITerm

The schema-applied form of R's `I(expr)` wrapper inside a `@formula`, e.g.
`@formula(y ~ x + I(x^2))`. The expression is evaluated as restricted arithmetic
(`+ - * / ^`) over numeric data columns and numeric literals, never as arbitrary
Julia code. Coefficient names mirror the formula spelling without spaces (e.g. `I(x^2)`,
`I(2*z)`). Brackets follow Julia's printing, so `I(x * z / 2)` is named `I((x*z)/2)`.

`I` is `LinearAlgebra.I`, which `using DRModels` brings into scope, so the same
name is still the identity operator outside a formula.
"""
struct ITerm <: AbstractTerm
    inner::Any
    label::String
end

width(::ITerm) = 1
coefnames(t::ITerm) = [t.label]
Base.show(io::IO, t::ITerm) = print(io, t.label)

# Julia prints a number times a column without the operator (`2 * z` as `2z`). Hold the
# number's place with a symbol while printing, so that the `*` stays in the name.
_i_hold(x, nums) = x
function _i_hold(ex::Expr, nums)
    args = Any[_i_hold(a, nums) for a in ex.args]
    if ex.head === :call && length(args) == 3 && args[1] === :* &&
       args[2] isa Number && args[3] isa Symbol
        push!(nums, string(args[2]))
        args[2] = Symbol("_i_num_", length(nums), "_")
    end
    return Expr(ex.head, args...)
end
function _i_string(ex)
    nums = String[]
    s = string(_i_hold(ex, nums))
    for (k, n) in enumerate(nums)
        s = replace(s, "_i_num_$(k)_" => n)
    end
    return s
end

function _i_label(exorig::AbstractString)
    s = String(exorig)
    startswith(s, "I(") && endswith(s, ")") || return s
    inner = s[3:(end - 1)]
  # Julia's `@formula` pretty-printing spaces operators; drmTMB names do not.
    inner = replace(inner, r"\s*\^\s*" => "^")
    inner = replace(inner, r"\s*([+\-*/])\s*" => s"\1")
    return "I(" * inner * ")"
end

# Package-owned stand-in for `I` inside a formula; never meant to be called.
_i_asis(args...) = throw(ArgumentError(
    "`I(...)` is a formula term: write it inside a formula passed to `bf`, " *
    "e.g. `bf(@formula(y ~ x + I(x^2)), @formula(sigma ~ 1))`."))

# Re-tag every `I(...)` call in a formula right-hand side, at any depth
# (`x & I(z^2)`, `(1 + I(x^2) | g)`). Anything else is returned as is.
_i_mark(t) = t
_i_mark(t::Tuple) = map(_i_mark, t)
_i_mark(t::InteractionTerm) = InteractionTerm(map(_i_mark, t.terms))
function _i_mark(t::FunctionTerm)
    t.f === I && return FunctionTerm(_i_asis, t.args, t.exorig)
    args = map(_i_mark, t.args)
    return all(i -> args[i] === t.args[i], eachindex(args)) ? t : FunctionTerm(t.f, args, t.exorig)
end
# A whole formula: only the right-hand side can hold `I(...)`.
function _i_mark(t::FormulaTerm)
    rhs = _i_mark(t.rhs)
    return rhs === t.rhs ? t : FormulaTerm(t.lhs, rhs)
end
_i_mark_forms!(forms) = map!(p -> first(p) => _i_mark(last(p)), forms, forms)

function _i_check_args(t::FunctionTerm{typeof(_i_asis)})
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

function apply_schema(t::FunctionTerm{typeof(_i_asis)}, ::Schema, ::Type)
    inner = _i_check_args(t)
    return ITerm(inner, _i_label(_i_string(t.exorig)))
end

function _i_collect(t::Term, d::NamedTuple)
    sym = t.sym
    hasproperty(d, sym) || throw(ArgumentError("I(...): column `$sym` is not in the data."))
    col = getproperty(d, sym)
    col isa AbstractVector || throw(ArgumentError("I(...): `$sym` must be a column in the data."))
    any(ismissing, col) && throw(ArgumentError("I(...): `$sym` contains `missing`; drop those rows first."))
    nonmissingtype(eltype(col)) <: Real || throw(ArgumentError("I(...): `$sym` must be numeric."))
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