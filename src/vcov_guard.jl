# vcov_guard.jl — one guarded Hessian→covariance step for every fitter.
#
# Every family fitter used to end with a bare `V = inv(ForwardDiff.hessian(nll, θ̂))`. That is
# unsafe whenever the MLE sits on a variance/dispersion boundary, where the
# corresponding coordinate is unidentified and the Hessian is singular *by
# construction* — e.g. fitting NB2 to Poisson-generated data drives the size
# parameter to r → ∞, leaving that row/column numerically zero.
#
# Relying on `inv` to throw is not enough, and this is the bug it caused: on
# 2026-08-14 the `anchor (c)` VA test (test/test_variational.jl:105) threw
# SingularException(3) on CI Julia 1.10.11 and passed on 1.10.0 locally and on
# 1.11 in CI — same seeded data, same code. At the optimum θ̂[3] = −19.06
# (r = 3.6e16), diag(H)[3] = 9.9e-16 and cond(H) = 9.1e16: exactly the knife
# edge where LAPACK either reports a zero pivot or returns a finite but
# meaningless inverse. A try/inv/catch/pinv guard makes the *crash* go away but
# keeps the outcome platform-dependent and, worse, silently reports SE ≈ 0 for a
# parameter that is not estimable.
#
# So decide on the conditioning explicitly, identically on every platform, and
# say so out loud when the fit is at a boundary.

"""
Relative tolerance below which a Hessian eigenvalue counts as numerically zero.
"""
# CALIBRATED 2026-08-26 against the measured distribution, not chosen by feel.
# Was 1e-12, which only caught Hessians singular to MACHINE PRECISION and missed
# merely catastrophic ones -- a fit with a variance of 1.5e+07 in one direction
# reported an SE of ~3937 with no warning at all.
#
# Instrumented every _vcov_from_hessian call in the full suite (1,970 calls) on
# Linux, under both inner-solve tolerances. The distribution is BIMODAL below
# ~1e-7 and a smooth continuum of ordinary condition numbers above it:
#
#   arm            non-singular degenerate cluster    next point    empty gap
#   newton_tol 1e-8    9.84e-09 .. 1.62e-08           1.09e-07      0.83 orders
#   newton_tol 1e-10   4.14e-12 .. 5.53e-09           1.09e-07      1.30 orders
#
# 3e-8 splits that confirmed-empty gap: +0.73 orders above the degenerate cluster
# and +0.56 below the nearest other point. ZERO healthy fits are newly warned on
# in either arm -- the 38 calls that newly fire are 23 fixtures across three
# sparse-Laplace routes, every one with an implied SE of 2,192-6,136.
#
# NOTE this threshold is a fix for a specific hole, NOT a general boundary
# detector: above ~1e-7 the distribution is continuous, so no relative-ratio
# threshold up there could be principled.
#
# ALSO NOTE the hole is PRE-EXISTING, not introduced by tightening newton_tol:
# 6 calls already sit in the missed zone at the OLD tolerance. Tightening the
# inner solve widened it from 6 to 38 by moving fits off exact float zero onto
# the solver's own noise floor -- it made a latent weakness visible.
#
# Falsified by: a genuinely healthy fixture measuring <= ~1e-7; or this cluster's
# top (5.53e-9) creeping toward 3e-8 on another BLAS/LAPACK build -- the margin
# is 0.73 orders, comfortable but not enormous.
const _VCOV_RTOL = 3e-8

"""
    _vcov_from_hessian(H; context = "")

Covariance matrix from an observed-information (Hessian) matrix, guarded against
boundary degeneracy.

Symmetrises `H`, then inverts it, unless it is numerically singular or not
positive definite. A clearly negative eigenvalue means the point is not a
minimum: the function warns and returns a `NaN` covariance rather than
`inv(H)` or a pseudo-inverse. A numerically zero eigenvalue (a variance
boundary) still falls back to the Moore–Penrose pseudo-inverse and warns,
naming the flat coordinates. The decision is made from the eigenvalues rather
than from whether `inv` happens to throw, so the result does not depend on the
LAPACK build or CPU.

The pseudo-inverse keeps a fit usable, but standard errors for the flagged
coordinates are not trustworthy: at a variance boundary the sampling
distribution is not the usual normal approximation. Use `method = :profile` or
the bootstrap entry points for those targets (see `src/inference.jl`), or the
χ̄² boundary machinery in `src/chibar.jl`.
"""
function _vcov_from_hessian(H::AbstractMatrix; context::AbstractString = "")
    Hs = Matrix(H)
    Hs = Matrix(Symmetric((Hs + Hs') / 2))
    isempty(Hs) && return Hs

    # #1220: `eigvals` on a non-finite matrix raises LAPACK's bare "matrix contains
    # Infs or NaNs". Throw the same exception type (callers and owner decision 14
    # rely on it) but say what went wrong and what the user can do.
    if !all(isfinite, Hs)
        bad = sort!(unique!([i[1] for i in findall(!isfinite, Hs)]))
        ctx = isempty(context) ? "" : " ($(context))"
        throw(ArgumentError(
            "The Hessian of the negative log-likelihood at the optimum$(ctx) contains " *
            "Inf or NaN entries (parameter indices $(bad)), so the covariance matrix and " *
            "Wald standard errors cannot be computed. Likely causes: missing or non-finite " *
            "values (NaN/Inf) in the response or predictors, or a fit whose maximum " *
            "likelihood estimate does not exist, e.g. (quasi-)complete separation in a " *
            "binomial-type response, where a coefficient runs off towards ±Inf. What to do: " *
            "check the data for NaN/Inf; check whether a predictor perfectly separates " *
            "successes from failures (tabulate the response against it); simplify the model " *
            "or rescale predictors. `se = false` skips this step, but point estimates from " *
            "such a fit are not meaningful."))
    end

    # #972: a clearly negative eigenvalue on the unscaled Hessian is a saddle or a
    # ridge, not a variance boundary. `minimum(abs, ev)` cannot see it, and `inv`
    # of that matrix has a negative diagonal. Do not pseudo-invert it either.
    # This test stays on the raw matrix. The unit-diagonal scaling below divides
    # by sqrt(H_ii); a vanished diagonal would otherwise be normalised to ±1.
    ev_raw = eigvals(Symmetric(Hs))
    scale_raw = maximum(abs, ev_raw)
    if scale_raw != 0 && minimum(ev_raw) < -_VCOV_RTOL * scale_raw
        neg = findall(<( -_VCOV_RTOL * scale_raw), ev_raw)
        @warn """
              Hessian is not positive definite at the optimum. Wald standard errors are withheld.
              A negative eigenvalue means this point is not a minimum, so inv(H) is not a covariance.
              """ context negative_eigenvalue_indices = neg
        return fill(NaN, size(Hs))
    end

    # #936: the singularity ratio on the raw Hessian depends on the units of y and
    # X. Decide it on the unit-diagonal correlation instead. A diagonal that is
    # non-positive or tiny relative to the largest |diagonal| is already a flat
    # coordinate (all-singleton σ_b, #1114; q=2 structured L22). Dividing it by
    # itself maps that flat direction to ±1, which hides it or turns finite-
    # difference roundoff into a fake negative eigenvalue. Leave those on the
    # singular path. Rayleigh: H_ii = e_i' H e_i, so a vanished diagonal implies
    # a raw eigenvalue inside the same relative tolerance once #972 has passed.
    d = diag(Hs)
    dmax = maximum(abs, d)
    vanished = dmax == 0 || any(di -> di <= _VCOV_RTOL * dmax, d)
    if vanished
        ev = ev_raw
        scale = scale_raw
    else
        Dinv = Diagonal(1 ./ sqrt.(d))
        ev = eigvals(Symmetric(Matrix(Symmetric(Dinv * Hs * Dinv))))
        scale = maximum(abs, ev)
        if scale != 0 && minimum(ev) < -_VCOV_RTOL * scale
            neg = findall(<( -_VCOV_RTOL * scale), ev)
            @warn """
                  Hessian is not positive definite at the optimum. Wald standard errors are withheld.
                  A negative eigenvalue means this point is not a minimum, so inv(H) is not a covariance.
                  """ context negative_eigenvalue_indices = neg
            return fill(NaN, size(Hs))
        end
    end

    if vanished || scale == 0 || minimum(abs, ev) <= _VCOV_RTOL * scale
        d = abs.(diag(Hs))
        dmax = maximum(d)
        flat = dmax == 0 ? collect(eachindex(d)) : findall(<=(_VCOV_RTOL * dmax), d)
        # #1110: an aliased design column explains the singularity and was already
        # warned about by name; do not also blame a variance boundary.
        _design_rank_pending() || @warn """
              Hessian is numerically singular at the optimum — using a pseudo-inverse.
              The fit is at a variance/dispersion boundary, so standard errors for the
              flagged coordinates are NOT trustworthy. Prefer `confint(fit, method = :profile)`
              or the bootstrap entry points for those targets.
              """ context flat_coordinates = flat rcond = scale == 0 ? 0.0 : minimum(abs, ev) / scale
        V0 = pinv(Hs)
        # A noise-level negative eigenvalue is not a clear saddle (#972 already
        # returned those). `pinv` drops that mode and can leave a tiny positive
        # variance, which prints as SE ≈ 0 for an unidentified coordinate. Snap
        # that junk diagonal to 0 so `_boundary_se` reports Inf.
        if scale != 0 && minimum(ev) < 0
            thr = 1e4 * eps(float(one(eltype(V0))))
            for i in flat
                if 0 <= V0[i, i] < thr
                    V0[i, i] = 0
                end
            end
        end
    else
        V0 = inv(Hs)
    end

    return Matrix(Symmetric((V0 + V0') / 2))
end

"""
    _vcov_from_hessian_checked(H, data_finite; context = "") -> (V, hessian_finite)

[`_vcov_from_hessian`](@ref) for a ForwardDiff Hessian at an optimum whose
objective may have run off to a degenerate limit (#968, #961): a residual scale
collapsing towards 0 overflows the curvature to `Inf`/`NaN`. When the DATA are
finite that is a degenerate fit, not a NaN input, so it warns and returns an
all-`NaN` covariance plus `hessian_finite = false` (callers report
`converged = false`) instead of the LAPACK `ArgumentError` the guard raises on a
non-finite matrix. With non-finite data the guard is called unchanged and keeps
throwing (owner decision 14: NaN-predictor fits rely on it).
"""
function _vcov_from_hessian_checked(H::AbstractMatrix, data_finite::Bool;
                                    context::AbstractString = "")
    hf = all(isfinite, H)
    (hf || !data_finite) && return (_vcov_from_hessian(H; context = context), hf)
    @warn "The Hessian is not finite at the optimum (a scale parameter has run off " *
          "towards a degenerate limit, e.g. a constant or badly scaled response). Wald " *
          "standard errors are withheld and the fit is reported as not converged." context
    return (fill(NaN, size(H)), false)
end

"""
    _vcov_from_gram(G; context = "")

Inverse of a design Gram / GLS information block `X'WX`. Its eigenvalue ratio
reflects the units of the predictors (an uncentred `year ≈ 2000` gives ~1e-11),
which says nothing about identifiability, so a positive-definite Gram is inverted
directly and silently (as before the REML sites went through the guard, #956).
Only a matrix that is not numerically positive definite is passed to
[`_vcov_from_hessian`](@ref), which warns and falls back.
"""
function _vcov_from_gram(G::AbstractMatrix; context::AbstractString = "")
    Gs = Matrix(Symmetric((Matrix(G) + Matrix(G)') / 2))
    all(isfinite, Gs) || return _vcov_from_hessian(Gs; context = context)
    F = cholesky(Symmetric(Gs); check = false)
    return issuccess(F) ? Matrix(Symmetric(inv(F))) : _vcov_from_hessian(Gs; context = context)
end

_all_finite(xs...) = all(x -> all(isfinite, x), xs)

"""
    _fd_hessian_from_grad(grad_at, θ̂; hstep = 1e-6, retry_step = 1e-4) -> (H, ok)

Central finite-difference Hessian of an analytic gradient `grad_at(θ)`.
The sparse LSS `eval_core` / `_lss_sparse_multi_objective_and_grad` return an
EMPTY gradient when the nll or gradient is not finite at a probe point. Each
column is retried once with `retry_step`; if the retry also fails (empty,
wrong length, or non-finite), `ok = false` is returned instead of throwing a
`DimensionMismatch`. `scaled = false` uses `hstep` as an absolute step (no
`max(|θ̂ₖ|, 1)` scaling). Callers report the NaN-vcov convention when `!ok`.
"""
function _fd_hessian_from_grad(grad_at, θ̂::AbstractVector; hstep::Real = 1e-6,
                               retry_step::Real = 1e-4, scaled::Bool = true)
    np = length(θ̂)
    H = zeros(np, np)
    usable(g) = length(g) == np && all(isfinite, g)
    for k in 1:np
        gp = gm = Float64[]
        step = scaled ? hstep * max(abs(θ̂[k]), 1.0) : Float64(hstep)
        for (attempt, s) in enumerate((step, Float64(retry_step)))
            step = s
            θp = collect(Float64, θ̂); θm = collect(Float64, θ̂)
            θp[k] += step; θm[k] -= step
            gp = grad_at(θp); gm = grad_at(θm)
            usable(gp) && usable(gm) && break
        end
        (usable(gp) && usable(gm)) || return (H, false)
        H[:, k] .= (gp .- gm) ./ (2 * step)
    end
    H .= 0.5 .* (H .+ H')
    return (H, true)
end

"""
    _fd_hessian_from_values(f, θ̂; hstep = 1e-5, sentinel = 1e16) -> (H, ok)

Central finite-difference Hessian of an objective VALUE `f(θ)` (4-point mixed
differences, upper triangle mirrored). Value-based sibling of
[`_fd_hessian_from_grad`](@ref). Several objectives signal a failed evaluation
(non-PD factor, non-finite nll) with a finite `1e18` penalty rather than `NaN`;
differencing that sentinel yields a huge but finite garbage Hessian that then
passes the eigenvalue guard. Any probe that is non-finite or `≥ sentinel`
returns `ok = false` at once, and the caller reports the NaN-vcov convention.
"""
function _fd_hessian_from_values(f, θ̂::AbstractVector; hstep::Real = 1e-5,
                                 sentinel::Real = 1e16)
    np = length(θ̂)
    H = zeros(np, np)
    usable(v) = isfinite(v) && v < sentinel
    for k in 1:np, j in k:np
        sk = hstep * max(abs(θ̂[k]), 1.0)
        sj = hstep * max(abs(θ̂[j]), 1.0)
        θpp = collect(Float64, θ̂); θpm = copy(θpp); θmp = copy(θpp); θmm = copy(θpp)
        θpp[k] += sk; θpp[j] += sj
        θpm[k] += sk; θpm[j] -= sj
        θmp[k] -= sk; θmp[j] += sj
        θmm[k] -= sk; θmm[j] -= sj
        vpp, vpm, vmp, vmm = f(θpp), f(θpm), f(θmp), f(θmm)
        (usable(vpp) && usable(vpm) && usable(vmp) && usable(vmm)) || return (H, false)
        H[k, j] = (vpp - vpm - vmp + vmm) / (4 * sk * sj)
        H[j, k] = H[k, j]
    end
    return (H, true)
end

"""
    _vcov_from_fd_hessian(H; context = "")

[`_vcov_from_hessian`](@ref) for a Hessian from `_finite_hessian`, which signals a
failed stencil (non-finite probe or the failed-fit sentinel) with an all-NaN
matrix and a warning. That failure is reported as the same-shape all-NaN vcov (the
NaN-vcov convention of the other guarded Hessian helpers) rather than crashing in
`eigvals`. Deliberately NOT folded into `_vcov_from_hessian`: elsewhere a NaN
Hessian (e.g. NaN in a predictor) must keep throwing.
"""
function _vcov_from_fd_hessian(H::AbstractMatrix; context::AbstractString = "")
    all(isfinite, H) || return fill(NaN, size(H)...)
    return _vcov_from_hessian(H; context = context)
end
