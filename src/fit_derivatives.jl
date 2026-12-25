# fit_derivatives.jl — documented gradient / Hessian accessors of a fitted
# model (#971, owner decision 8a) and the `control_info` report (#994).

"""
    gradient(fit::DrmFit) -> Vector{Float64}

Gradient of the fit's **objective** at the estimate, `∇ fit.nll(θ̂)`.

**Scale and order.** The parameters are the internal ones that `coef(fit)`
returns: in `coef(fit)` order, named by `coefnames(fit)`, on the scale `coef`
reports (for example `log σ` for a `sigma` block, link-scale coefficients for
the mean). `vcov(fit)` uses the same order and scale.

The internal function `fit.nll` takes the parameters in this order too, with one
exception (#1660). For a location-scale fit with linked random effects,
`(1 | p | g)` in both `mu` and `sigma`, it takes the last three values as
`L11, L21, L22`, while `coef(fit)` gives `L11, L22, L21`. So `fit.nll(fit.theta)` is not
`-loglik(fit)` there. `gradient` and `hessian` allow for this.

**Objective.** The objective is the negative log-likelihood the optimiser
minimised: the ML negative log-likelihood on ML fits, including the prior-weighted
one when `weights` were given; the negative REML criterion on REML fits; the
penalised objective on MAP fits. On random-effect routes it is the route's
marginal approximation (Laplace, adaptive quadrature or the negative ELBO).

At a stationary optimum, every entry is close to zero. Together with
[`hessian`](@ref) it gives the scaled Newton decrement `g' H⁻¹ g`, a stationarity
check that does not rely on the optimiser's own `converged` flag.

The gradient comes from the route's exact gradient callback when it has one,
otherwise from forward-mode automatic differentiation. If the objective does
not accept dual numbers, it comes from central finite differences. A fit with
no stored objective throws an `ArgumentError`.

# Example
```julia
fit = drm(bf(@formula(dist ~ 1 + speed), @formula(sigma ~ 1 + speed)), Gaussian(); data = cars)
g = gradient(fit)                 # length(coef(fit)), near zero at the optimum
H = hessian(fit)
g' * (H \\ g)                      # scaled Newton decrement
```
"""
function gradient(fit::DrmFit)
    nll = _fit_objective(fit, "gradient")
    θ = Vector{Float64}(fit.theta)
    if fit.nllgrad !== nothing
        g = zeros(length(θ))
        out = fit.nllgrad(g, θ)
        return _checked_derivative_vector(out === nothing ? g : out, length(θ), "gradient")
    end
    g = try
        ForwardDiff.gradient(nll, θ)
    catch e
        e isa InterruptException && rethrow()
        return _fd_gradient(nll, θ)
    end
    return _checked_derivative_vector(g, length(θ), "gradient")
end

"""
    hessian(fit::DrmFit) -> Matrix{Float64}

Hessian of the fit's objective at the estimate, `∇² fit.nll(θ̂)`: the observed
information on the same parameter scale and in the same `coef(fit)` order as
[`gradient`](@ref) (see there for the objective on each route).

On the fixed-effect routes `vcov(fit)` is the guarded inverse of this matrix,
so `inv(hessian(fit)) ≈ vcov(fit)` there. Some random-effect and structured
routes build `vcov(fit)` another way, for example from the exact Laplace
information of the q=4 engine or from a profiled objective. On those routes the
two can differ by approximation error. The Hessian is recomputed on demand, so
it is also available for a fit made with `control = DRMControl(se = false)`
("point estimates first, standard errors later").

It is computed by forward-mode automatic differentiation. When the objective
does not accept dual numbers, central finite differences of the gradient are
used instead. A fit with no stored objective throws an `ArgumentError`.

# Example
```julia
fit = drm(f, Gaussian(); data = cars, control = DRMControl(se = false))
V = inv(hessian(fit))             # the covariance, computed later
sqrt.(diag(V))                    # standard errors
```
"""
function hessian(fit::DrmFit)
    nll = _fit_objective(fit, "hessian")
    θ = Vector{Float64}(fit.theta)
    H = try
        ForwardDiff.hessian(nll, θ)
    catch e
        e isa InterruptException && rethrow()
        gfun = fit.nllgrad === nothing ? (x -> _fd_gradient(nll, x)) :
                                         (x -> (g = zeros(length(x)); o = fit.nllgrad(g, x); o === nothing ? g : o))
        _fd_jacobian(gfun, θ)
    end
    # (H + H') / 2 overflows for finite entries above floatmax / 2 (W10D-03-F2);
    # _sym_mid halves first only then, so ordinary Hessians are bit-identical.
    return _checked_fit_hessian(H, length(θ))
end

# Midpoint of a and b: the plain (a + b) / 2 when the sum is finite, else halve
# each first (finite operands whose sum overflows), W10D-03-F2 / W10D-04-F2.
_sym_mid(a, b) = (s = a + b; isfinite(s) ? s / 2 : a / 2 + b / 2)
_sym_mid(a::Integer, b::Integer) = (big(a) + big(b)) / 2

function _check_derivative_point(θ::AbstractVector, what::AbstractString)
    isempty(θ) && throw(ArgumentError("$what: the parameter vector must not be empty."))
    all(x -> x isa Real && !(x isa Bool) && isfinite(x), θ) || throw(ArgumentError(
        "$what: parameters must be finite real numbers."))
    return nothing
end

function _derivative_float(x, what::AbstractString)
    x isa Real && !(x isa Bool) || throw(ArgumentError("$what: expected a real scalar, got $(typeof(x))."))
    y = try
        Float64(x)
    catch e
        e isa Union{MethodError,InexactError,OverflowError} || rethrow()
        throw(ArgumentError("$what: result is not representable as a Float64."))
    end
    isfinite(y) || throw(DomainError(x, "$what: result must be finite and representable as a Float64."))
    return y
end

function _checked_derivative_vector(g, p::Integer, what::AbstractString)
    g isa AbstractVector && length(g) == p && p > 0 || throw(ArgumentError(
        "$what: expected a nonempty derivative vector of length $p."))
    # Copy before invoking another callback: callbacks may reuse their output buffer.
    result = Vector{Float64}(undef, p)
    for (i, x) in enumerate(g)
        result[i] = _derivative_float(x, what)
    end
    return result
end

function _checked_fit_hessian(H, p::Integer)
    H isa AbstractMatrix && size(H) == (p, p) && p > 0 || throw(ArgumentError(
        "hessian: expected a nonempty $p × $p matrix."))
    A = Matrix{Float64}(undef, p, p)
    for (i, x) in enumerate(H)
        A[i] = _derivative_float(x, "hessian")
    end
    return _sym_mid.(A, A')
end

function _fit_objective(fit::DrmFit, what::AbstractString)
    fit.nll === nothing && throw(ArgumentError(
        "$what(fit): this route did not store its objective (`fit.nll`), so the " *
        "$what cannot be evaluated"))
    _check_derivative_point(fit.theta, what)
    if fit.nll isa LocScaleObjective
        p = size(fit.nll.Xμ, 2) + size(fit.nll.Xψ, 2) + 3
        length(fit.theta) == p || throw(ArgumentError(
            "$what: the location-scale objective expects $p parameters, got $(length(fit.theta))."))
    end
    return _public_order_objective(fit.nll)
end

function _fd_points(θ::Vector{Float64}, j::Int)
    h = cbrt(eps()) * max(abs(θ[j]), 1.0)
    tp = copy(θ); tp[j] += h
    tm = copy(θ); tm[j] -= h
    isfinite(tp[j]) && isfinite(tm[j]) || throw(DomainError(θ[j],
        "finite differences: perturbation at coordinate $j is outside the finite Float64 range."))
    return tp, tm, h
end

function _fd_quotient(a::Float64, b::Float64, h::Float64)
    d = a - b
    # A finite quotient can exist even when the numerator overflows.
    q = isfinite(d) ? d / (2h) : (a / 2 - b / 2) / h
    isfinite(q) || throw(DomainError(q, "finite differences: derivative is not finite."))
    return q
end

function _fd_gradient(f, θ::Vector{Float64})
    _check_derivative_point(θ, "finite-difference gradient")
    g = similar(θ)
    for j in eachindex(θ)
        tp, tm, h = _fd_points(θ, j)
        a = _derivative_float(f(tp), "finite-difference objective")
        b = _derivative_float(f(tm), "finite-difference objective")
        g[j] = _fd_quotient(a, b, h)
    end
    return g
end

function _fd_jacobian(gfun, θ::Vector{Float64})
    _check_derivative_point(θ, "finite-difference Jacobian")
    p = length(θ)
    J = zeros(p, p)
    for j in 1:p
        tp, tm, h = _fd_points(θ, j)
        a = _checked_derivative_vector(gfun(tp), p, "finite-difference gradient")
        b = _checked_derivative_vector(gfun(tm), p, "finite-difference gradient")
        for i in 1:p
            J[i, j] = _fd_quotient(a[i], b[i], h)
        end
    end
    return J
end

"""
    control_info(fit::DrmFit) -> Union{DRMControlReport, Nothing}

What `drm(...; control, weights)` did for this fit (a [`DRMControlReport`](@ref)),
or `nothing` when neither keyword was given. Use it to see the log-likelihood
reached from each `multi_start` start (`start_logliks`), which start was kept
(`kept_start`), whether the starts agree (`starts_agree`), and whether
`se = false` skipped the Hessian or discarded it (`se`).

# Example
```julia
fit = drm(f, Gamma(); data = dat, control = DRMControl(multi_start = 5))
info = control_info(fit)
info.start_logliks, info.kept_start, info.starts_agree
```
"""
control_info(fit::DrmFit) = fit.control_info
