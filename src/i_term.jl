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
Julia code. Coefficient names are the ones R and the R bridge use: `I(x^2)`, `I(2 * z)`,
and `I(x * z/2)` for `I(x * z / 2)`.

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

# The bridge's R-style printer, so the name equals the one from `drm_bridge` and from R's
# `model.matrix`: `I(x + z)`, `I(2 * z)`, `I(x * z/2)`.
_i_label(ex::Expr) = "I(" * _bridge_r_label(ex.args[2]) * ")"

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

_i_bad_operand(t) = throw(ArgumentError(
    "I(...): expected a data column, numeric literal, or arithmetic expression; got $(typeof(t))."))

_i_termvars(t::AbstractTerm, out::Vector{Symbol}=Symbol[]) = _i_bad_operand(t)

function _i_check_op(t::FunctionTerm)
    op = t.f
    any(f -> f === op, _I_OPS) || throw(ArgumentError(
        "I(...): only arithmetic (+, -, *, /, ^) over data columns and numeric literals " *
        "is supported; got `$(t.exorig)`."))
    n = length(t.args)
    valid = if op === (+) || op === (*)
        n >= 1
    elseif op === (-)
        1 <= n <= 2
    else
        n == 2  # division and exponentiation
    end
    valid || throw(ArgumentError(
        "I(...): invalid number of arguments ($n) for `$(nameof(op))` in `$(t.exorig)`."))
    return op
end

function _i_termvars(t::FunctionTerm, out::Vector{Symbol}=Symbol[])
    _i_check_op(t)
    for a in t.args
        _i_termvars(a, out)
    end
    return out
end

termvars(t::ITerm) = unique!(_i_termvars(t.inner))

function apply_schema(t::FunctionTerm{typeof(_i_asis)}, ::Schema, ::Type)
    inner = _i_check_args(t)
    _i_termvars(inner)  # Validate the arithmetic grammar before formatting the label.
    return ITerm(inner, _i_label(t.exorig))
end

function _i_collect(t::Term, d::NamedTuple)
    sym = t.sym
    hasproperty(d, sym) || throw(ArgumentError("I(...): column `$sym` is not in the data."))
    col = getproperty(d, sym)
    col isa AbstractVector || throw(ArgumentError("I(...): `$sym` must be a column in the data."))
    any(ismissing, col) && throw(ArgumentError("I(...): `$sym` contains `missing`; drop those rows first."))
    nonmissingtype(eltype(col)) <: Real || throw(ArgumentError("I(...): `$sym` must be numeric."))
    v = collect(Float64, col)
    all(isfinite, v) || throw(ArgumentError("I(...): `$sym` must be finite."))
    return v
end

_i_collect(t::AbstractTerm, ::NamedTuple) = _i_bad_operand(t)

function _i_collect(c::ConstantTerm, ::NamedTuple)
    c.n isa Real || throw(ArgumentError("I(...): real numeric literals only (got `$(c.n)`)."))
    v = Float64(c.n)
    isfinite(v) || throw(ArgumentError("I(...): numeric literals must be finite."))
    return v
end

function _i_collect(t::FunctionTerm, d::NamedTuple)
    op = _i_check_op(t)
    vals = Any[_i_collect(a, d) for a in t.args]
    # Only literals may broadcast across rows, not a singleton data column.
    n = nothing
    for v in vals
        v isa AbstractVector || continue
        n === nothing || n == length(v) || throw(ArgumentError(
            "I(...): data columns in `$(t.exorig)` must have the same length."))
        n = length(v)
    end
    result = try
        broadcast(op, vals...)
    catch err
        err isa DomainError || rethrow()
        throw(ArgumentError("I(...): `$(t.exorig)` is outside the real arithmetic domain."))
    end
    # Subexpressions are not checked: an infinite intermediate can still give the right
    # finite value, e.g. `1 / (1 + 2 / x)` at x = 0. `modelcols` checks the final column.
    return result
end

function modelcols(t::ITerm, d::NamedTuple)
    v = _i_collect(t.inner, d)
    all(isfinite, v) || throw(ArgumentError(
        "$(t.label) produced a non-finite value; check for division by zero or overflow."))
    if v isa Real
        # A literal-only expression has no column from which to infer its length.
        isempty(d) && return fill(Float64(v), 0, 1)
        first(d) isa AbstractVector || throw(ArgumentError(
            "I(...): expected a data column to determine the number of rows."))
        return fill(Float64(v), length(first(d)), 1)
    end
    return reshape(v, :, 1)
end