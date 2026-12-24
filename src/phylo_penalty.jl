# Penalized (MAP) phylogenetic variance components, matching drmTMB's
# drm_phylo_penalty() and drm_phylo_penalty_sweep(). The penalty changes the
# objective and its curvature, but not the reported data log-likelihood.
#
# The SD prior includes the Jacobian for v = log(sd). The correlation prior
# is on Fisher z, NOT on the Cholesky off-diagonal L21. In the coupled block
# z = atanh(L21 / hypot(L21, L22)) = asinh(L21 / L22).

# Specifications are stored in Float64, so validate both the supplied number
# and its representation. In particular, a positive BigFloat can round to zero.
function _phylo_spec_number(x, name, probability = false)
    msg = probability ? "a single number in (0, 1)" : "a single positive number"
    if !(x isa Real) || x isa Bool || !isfinite(x) || !(x > 0) ||
       (probability && !(x < 1))
        throw(ArgumentError("drm_phylo_penalty: `$name` must be $msg (got $x)"))
    end
    y = try
        Float64(x)
    catch e
        e isa InterruptException && rethrow()
        e isa OutOfMemoryError && rethrow()
        throw(ArgumentError("drm_phylo_penalty: `$name` must be representable as Float64"))
    end
    (isfinite(y) && y > 0 && (!probability || y < 1)) ||
        throw(ArgumentError("drm_phylo_penalty: `$name` must be $msg after conversion to Float64 (got $x)"))
    return y
end

"""
    PhyloPenalty

A penalty specification for phylogenetic variance components — drmTMB's
`drm_phylo_penalty()` object. Fields `sd_u`, `sd_alpha`, `rate`, `cor_sd`.

`rate` is derived, not supplied to `drm_phylo_penalty`: `rate = -log(sd_alpha) / sd_u`,
so that a priori `P(sd > sd_u) = sd_alpha`.
"""
struct PhyloPenalty
    sd_u::Float64
    sd_alpha::Float64
    rate::Float64
    cor_sd::Union{Nothing,Float64}

    function PhyloPenalty(sd_u, sd_alpha, rate, cor_sd)
        u = _phylo_spec_number(sd_u, :sd_u)
        alpha = _phylo_spec_number(sd_alpha, :sd_alpha, true)
        r = _phylo_spec_number(rate, :rate)
        s = cor_sd === nothing ? nothing : _phylo_spec_number(cor_sd, :cor_sd)
        return new(u, alpha, r, s)
    end
end

"""
    PhyloCorPenaltyNeedsTwoSD(msg)

Raised when `cor_sd` is requested on a model that has no phylogenetic
correlation parameter to penalize. It is a distinct type, not a bare
`ArgumentError`, because [`drm_phylo_penalty_sweep`](@ref) must catch precisely
this condition — a `cor_sd` sweep over a model with no correlation would return
identical rows and look like a prior-sensitivity check while being a no-op.

Mirrors drmTMB's classed condition `drm_phylo_cor_penalty_needs_two_sd`.
"""
struct PhyloCorPenaltyNeedsTwoSD <: Exception
    msg::String
end
Base.showerror(io::IO, e::PhyloCorPenaltyNeedsTwoSD) = print(io, e.msg)

"""
    drm_phylo_penalty(; sd_u = 1.0, sd_alpha = 0.05, cor_sd = nothing)

A PC-prior-style penalty on phylogenetic variance components — the Julia twin of
drmTMB's `drm_phylo_penalty()`. Passing it to [`drm`](@ref) as `penalty = …` turns the fit
into a **MAP** estimate.

- `sd_u`, `sd_alpha`: an exponential prior on each phylogenetic SD, calibrated so
  that a priori `P(sd > sd_u) = sd_alpha`. Smaller `sd_u` shrinks harder.
- `cor_sd`: optional SD of a mean-zero normal prior on the *unconstrained*
  (Fisher-z) phylogenetic correlation. Only meaningful for a route that actually
  estimates a correlation — the coupled mean↔σ block. Requesting it elsewhere
  raises [`PhyloCorPenaltyNeedsTwoSD`](@ref) rather than silently doing nothing.

Scales and the derived rate must be positive and finite in Float64. The
probability must remain strictly between zero and one in Float64.

The penalized fit reports an **unpenalized** `loglik`; the penalty value is on
`fit.phylo_penalty`. Standard errors come from the penalized curvature and are
credible-interval-shaped — do not read them as frequentist, and do not compare
penalized fits with `aic` / `lrtest` (both refuse).

!!! warning "`sd_u` is measured on YOUR tree's scale"
    `sd_u` is a threshold on the phylogenetic SD, and that SD is only meaningful
    relative to the tree's scale. DRModels.jl builds its phylogenetic covariance from
    the **branch lengths as supplied**, so a tree of height `h` has tip variance
    `h` and the fitted SD carries a factor `sqrt(h)`. drmTMB instead standardises
    via `ape::vcv(tree, corr = TRUE)`, whose tips always have variance 1.

    (The Gaussian `phylo(1 | g)` mean route with a constant `sigma` on an ultrametric
    tree is the exception: it fits at unit height and reports the correlation scale, so
    `sd_u` is already on drmTMB's scale there, #979.)

    So the same `sd_u` is the **same prior on both sides only when the tree has
    unit height**. Copying `sd_u = 1` from an R script onto a raw tree of height
    2 gives a prior roughly `sqrt(2)` tighter than intended. Rescale first:

    ```julia
    # ape: tree\$edge.length <- tree\$edge.length / max(diag(vcv(tree)))
    ```

    Measured: on an `ape::rcoal` tree of height 1.5285 the two SDs differed by
    exactly `sqrt(1.5285) = 1.2363` while the log-likelihoods agreed to five
    decimals — the same fit, two scales. See `tools/parity_phylo_penalty.R`.

# Example
```julia
pen = drm_phylo_penalty(sd_u = 0.5, sd_alpha = 0.05)
fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)),
          Gaussian(); data = dat, tree = tree, penalty = pen)
fit.phylo_penalty        # the penalty at the optimum
loglik(fit)              # UNPENALIZED data log-likelihood
```
"""
function drm_phylo_penalty(; sd_u::Real = 1.0, sd_alpha::Real = 0.05,
                           cor_sd::Union{Nothing,Real} = nothing)
    u = _phylo_spec_number(sd_u, :sd_u)
    alpha = _phylo_spec_number(sd_alpha, :sd_alpha, true)
    s = cor_sd === nothing ? nothing : _phylo_spec_number(cor_sd, :cor_sd)
    rate = -log(alpha) / u
    (isfinite(rate) && rate > 0) || throw(ArgumentError(
        "drm_phylo_penalty: `sd_u` and `sd_alpha` must give a positive finite Float64 rate"))
    return PhyloPenalty(u, alpha, rate, s)
end

# Do not convert fitted parameters to Float64: they may carry AD partials.
@inline function _phylo_parameter(x, name)
    (x isa Real && !(x isa Bool) && isfinite(x)) ||
        throw(ArgumentError("phylo penalty: `$name` must be a finite real number (got $x)"))
    return x
end

@inline function _phylo_scale(x::Real, name)
    (!(x isa Bool) && isfinite(x) && x > 0) ||
        throw(ArgumentError("phylo penalty: `$name` must be positive and finite (got $x)"))
    return x
end

# On the log-SD scale, write x = log(rate) + v. Computing exp(x) rather
# than rate*exp(v) avoids both premature underflow and premature overflow.
# expm1 also retains the small score near the mode. For very negative x,
# use exp directly so its AD derivative need not be recovered from 1 + (-1).
@inline function _phylo_sd_term(rate, v)
    x = v + log(rate)
    if abs(x) < 0.5
        d = expm1(x)
        return (one(x) + (d - x), d)
    end
    t = exp(x)
    return (t - x, t - one(t))
end

@inline function _phylo_pen_sd(rate::Real, v::Real)
    _phylo_scale(rate, :rate)
    _phylo_parameter(v, :log_sd)
    # Keep a constant rate scalar when differentiating v. Promoting it to
    # a Dual before log can multiply a zero partial by an infinite reciprocal
    # for a subnormal but valid rate. Widen ordinary low-precision inputs.
    r = rate * 1.0
    x = v * 1.0
    if x isa BigFloat && !(r isa BigFloat)
        r = r * one(x)
    end
    return _phylo_sd_term(r, x)
end

# COR term on the unconstrained Fisher-z scale. Divide twice rather than
# squaring s, and halve before multiplying to avoid overflowing q^2 when
# q^2/2 is still representable.
@inline function _phylo_cor_term(s, z)
    q = z / s
    return ((0.5 * q) * q + log(s) + 0.5 * log(2π), q / s)
end

@inline function _phylo_pen_cor(s::Real, z::Real)
    _phylo_scale(s, :cor_sd)
    _phylo_parameter(z, :z)
    # Keep a constant scale scalar when z is a Dual. Promoting a constant
    # to a Dual can introduce spurious 0/0 terms in quotient derivatives.
    return _phylo_cor_term(s * 1.0, z * 1.0)
end

const _PHYLO_PEN_NO_COR_MSG =
    "penalty: `cor_sd` needs a phylogenetic correlation parameter to penalize, " *
    "and this model has none. Only the coupled mean↔σ block (`phylo_coupled = true`, " *
    "with matching `phylo(1 | g)` on both `mu` and `sigma`) estimates one. " *
    "Drop `cor_sd` to penalize the SDs alone."

_phylo_pen_refuse_cor() = throw(PhyloCorPenaltyNeedsTwoSD(_PHYLO_PEN_NO_COR_MSG))

# Route appliers add to (rather than overwrite) the data gradient. Validate
# all accessed coordinates before writing so an invalid later parameter or
# a short gradient cannot leave a partially updated gradient.
function _phylo_pen_apply_single!(g, pen::PhyloPenalty, v, idx::Int)
    pen.cor_sd === nothing || _phylo_pen_refuse_cor()
    val, dv = _phylo_pen_sd(pen.rate, v[idx])
    g === nothing || (g[idx] += dv)
    return val
end

function _phylo_pen_apply_separate!(g, pen::PhyloPenalty, θ, i1::Int, i2::Int)
    pen.cor_sd === nothing || _phylo_pen_refuse_cor()
    v1, d1 = _phylo_pen_sd(pen.rate, θ[i1])
    v2, d2 = _phylo_pen_sd(pen.rate, θ[i2])
    if g !== nothing
        checkbounds(g, i1)
        checkbounds(g, i2)
        g[i1] += d1
        g[i2] += d2
    end
    return v1 + v2
end

# Sigma-axis SD and optional correlation, with a = L21, t = logL22.
# In the ordinary range use the direct closed forms. Outside it the same
# expressions are evaluated with a wider exponent range, then rounded only
# after combining the score terms. This also avoids Inf - Inf when the SD
# and correlation scores have opposite signs at a subnormal radius.
@inline function _phylo_sigma_terms(rate, s, a, t)
    b = exp(t)
    r = hypot(a, b)
    u = a / r
    w = b / r
    val, d = _phylo_sd_term(rate, log(r))
    da = (d * u) / r
    dt = (d * w) * w
    if s !== nothing
        vc, dz = _phylo_cor_term(s, asinh(a / b))
        val += vc
        da += dz / r
        dt -= dz * u
    end
    return val, da, dt
end

# Even MPFR's exponent range is finite. At these log scales the smaller
# component is negligible for every representable Float64 scale. Keep the
# log coordinate itself, including the uncapped Fisher z, in the calculation.
function _phylo_sigma_extreme(rate, s, a, t)
    if t > 1.0e7
        val, dt = _phylo_sd_term(rate, t)
        if s !== nothing
            val += _phylo_cor_term(s, zero(a))[1]
        end
        return val, zero(a), dt
    elseif t < -1.0e7
        # A seeded Dual at zero need not satisfy iszero: its derivative
        # component can be nonzero. Branch on the primal coordinate only.
        if iszero(_phylo_primal(a))
            val, dt = _phylo_sd_term(rate, t)
            if s !== nothing
                val += _phylo_cor_term(s, zero(a))[1]
            end
            return val, zero(a), dt
        end
        la = log(abs(a))
        val, d = _phylo_sd_term(rate, la)
        da = d / a
        dt = zero(t)
        if s !== nothing
            z = sign(a) * (la + log(2.0) - t)
            vc, dz = _phylo_cor_term(s, z)
            val += vc
            da += dz / abs(a)
            dt = -sign(a) * dz
        end
        return val, da, dt
    end
    return _phylo_sigma_terms(rate, s, a, t)
end

@inline _phylo_primal(x) = x
@inline _phylo_primal(x::ForwardDiff.Dual) = _phylo_primal(ForwardDiff.value(x))

@noinline function _phylo_sigma_wide(rate, s, a, t)
    # Arithmetic promotion (not BigFloat(a)) retains ForwardDiff tags and
    # partials. No global precision changes, including on threaded fits.
    unit = BigFloat(1)
    aw, tw = a * unit, t * unit
    sw = s === nothing ? nothing : BigFloat(s)
    val, da, dt = _phylo_sigma_extreme(BigFloat(rate), sw, aw, tw)
    T = promote_type(typeof(a), typeof(t), Float64)
    return convert(T, val), convert(T, da), convert(T, dt)
end

# lambda = theta[i0:i0+2] = [logL11, L21, logL22]. Lambda = L*L' is a
# covariance, hence sd_mu = L11 and sd_psi = hypot(L21, L22).
# The Fisher-z derivatives are 1/r and -L21/r, respectively.
function _phylo_pen_apply_coupled!(g, pen::PhyloPenalty, θ, i0::Int)
    logL11 = _phylo_parameter(θ[i0], :logL11)
    a = _phylo_parameter(θ[i0 + 1], :L21) * 1.0
    t = _phylo_parameter(θ[i0 + 2], :logL22) * 1.0
    a, t = promote(a, t)
    val, d11 = _phylo_pen_sd(pen.rate, logL11)
    s = pen.cor_sd
    # Leave room for products, quotients and their AD intermediates. The
    # wide path is exceptional, not part of an ordinary optimizer iteration.
    # Use primal values for dispatch so seeding a zero coordinate never
    # changes the arithmetic path taken by an otherwise ordinary fit.
    ap = abs(_phylo_primal(a))
    tp = abs(_phylo_primal(t))
    if tp > 300 || ap > 1e130 || (0 < ap < 1e-130) ||
       pen.rate > 1e130 || pen.rate < 1e-130 ||
       (s !== nothing && (s < 1e-130 || s > 1e130)) ||
       (s !== nothing && ap > 0 && log(ap) - _phylo_primal(t) > 350)
        vr, da, dt = _phylo_sigma_wide(pen.rate, s, a, t)
    else
        vr, da, dt = _phylo_sigma_terms(pen.rate, s, a, t)
    end
    if g !== nothing
        checkbounds(g, i0)
        checkbounds(g, i0 + 1)
        checkbounds(g, i0 + 2)
        g[i0] += d11
        g[i0 + 1] += da
        g[i0 + 2] += dt
    end
    return val + vr
end

"""
    drm_phylo_penalty_sweep(f, fam; data, cor_sd = [0.25, 0.5, 1.0],
                            sd_u = 1.0, sd_alpha = 0.05,
                            phylo_coupled = true, kwargs...)

Prior-sensitivity sweep over the phylogenetic-correlation penalty — the Julia
twin of drmTMB's `drm_phylo_penalty_sweep()`. Refits the model once per `cor_sd`
value and reports whether the conclusion moves as the prior tightens.

Returns `(; summary, fits)`. `summary` is a `Vector{NamedTuple}` with fields
`cor_sd`, `converged`, `vcov_posdef`, `loglik`, `cor`, and `error` — a failed fit
contributes a row of `NaN`/`missing` plus its message rather than aborting the
sweep. `fits` is a `Dict` keyed `"cor_sd=<value>"`, one entry per row of `summary`:
a value that is repeated gets the key `"cor_sd=<value> (2)"`, `"cor_sd=<value> (3)"`
and so on.

`phylo_coupled = true` is the default because only the coupled mean↔σ block
estimates a phylogenetic correlation at all; sweeping `cor_sd` over any other
block would produce identical rows and *look* like a sensitivity check while
being a no-op. That case raises [`PhyloCorPenaltyNeedsTwoSD`](@ref) from a probe
fit before any of the sweep runs, so the no-op is reported rather than sold.

Extra `kwargs...` are forwarded to [`drm`](@ref) (`tree`, `g_tol`, …).

# Example
```julia
sw = drm_phylo_penalty_sweep(
        bf(@formula(y ~ x + phylo(1 | species)),
            @formula(sigma ~ 1 + phylo(1 | species))),
        Gaussian(); data = dat, tree = tree, cor_sd = [0.25, 0.5, 1.0])
sw.summary          # one row per cor_sd
```
"""
function drm_phylo_penalty_sweep(f, fam; data,
                                 cor_sd = [0.25, 0.5, 1.0],
                                 sd_u::Real = 1.0, sd_alpha::Real = 0.05,
                                 phylo_coupled::Bool = true,
                                 kwargs...)
    msg = "drm_phylo_penalty_sweep: `cor_sd` must be a non-empty vector of positive finite numbers (got $cor_sd)"
    (cor_sd isa Number || !applicable(iterate, cor_sd) ||
     (cor_sd isa AbstractArray && ndims(cor_sd) != 1)) && throw(ArgumentError(msg))
    # Collect into a one-based vector without promoting heterogeneous values
    # (notably Bool to an integer) before validation. Validate every row before
    # starting the probe, even when an invalid scale occurs near the end.
    cs = Any[]
    for x in cor_sd
        (x isa Real && !(x isa Bool) && isfinite(x) && x > 0) || throw(ArgumentError(msg))
        _phylo_spec_number(x, :cor_sd)
        push!(cs, x)
    end
    isempty(cs) && throw(ArgumentError(msg))
    probe = drm_phylo_penalty(sd_u = sd_u, sd_alpha = sd_alpha, cor_sd = first(cs))
    try
        drm(f, fam; data = data, phylo_coupled = phylo_coupled, penalty = probe, kwargs...)
    catch e
        e isa PhyloCorPenaltyNeedsTwoSD && throw(PhyloCorPenaltyNeedsTwoSD(
            "drm_phylo_penalty_sweep: this model has no phylogenetic correlation to penalize, " *
            "so every `cor_sd` would return an IDENTICAL row — a sweep here would look like a " *
            "prior-sensitivity check while being a no-op. " * _PHYLO_PEN_NO_COR_MSG))
        rethrow()
    end

    summary = NamedTuple[]
    fits = Dict{String,Any}()
    counts = Dict{String,Int}()
    for s in cs
        pen = drm_phylo_penalty(sd_u = sd_u, sd_alpha = sd_alpha, cor_sd = s)
        base = "cor_sd=$(s)"
        k = get(counts, base, 0) + 1
        counts[base] = k
        key = k == 1 ? base : "$base ($(k))"
        try
            fit = drm(f, fam; data = data, phylo_coupled = phylo_coupled, penalty = pen, kwargs...)
            fits[key] = fit
            V = fit.vcov
            pd = all(isfinite, V) && isposdef(Symmetric(V))
            ρ = haskey(fit.scales, :lambda_cor) ? fit.scales[:lambda_cor][1] : NaN
            push!(summary, (cor_sd = Float64(s), converged = fit.converged, vcov_posdef = pd,
                            loglik = loglik(fit), cor = ρ, error = nothing))
        catch e
            e isa InterruptException && rethrow()
            e isa OutOfMemoryError && rethrow()
            fits[key] = e
            push!(summary, (cor_sd = Float64(s), converged = false, vcov_posdef = false,
                            loglik = NaN, cor = NaN, error = sprint(showerror, e)))
        end
    end
    return (; summary, fits)
end
