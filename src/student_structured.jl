# student_structured.jl: Student `spatial(1 | g, coords)` and `spatial(1 + x | g, coords)` on the mean,
# fitted as drmTMB fits them (gap-map cells `student|spatial|lab0|q{1,2}|sd-none`, R-only before this file).
#
# Model. With the fixed-range kernel R = correlation form of exp(-d / r) + 1e-6 I (r the median positive
# pairwise distance; no range parameter, as the Poisson, Gamma and NB2 routes),
#
#     eta_i = X_i' beta + b_1[g(i)] + x_i b_2[g(i)],     b_k ~ N(0, s_k^2 R) independently,
#
# the second component only for `(1 + x | g)` (drmTMB's bare form is the independent intercept and slope,
# correlation fixed at 0). Student observation model as `_fit_indep_re_laplace` (identity link, log sigma,
# nu = 2 + exp(eta_nu)). The TMB-convention Laplace marginal (the (2 pi) constants cancel) is
#
#     nll = sum_i -log f(y_i | eta_i(b)) + 1/2 sum_k b_k' R^-1 b_k / s_k^2 + sum_k [G log s_k - 1/2 logdet R^-1]
#           + 1/2 logdet H(b),
#
# H the Hessian in b of the penalised negative log-likelihood. Same Newton inner mode and dual-number
# lifting of the mode as `_fit_indep_re_laplace` (whose observation terms it reuses); H is dense,
# (K G) x (K G), which is small for site-level kernels.
#
# For s_k < 1 the code integrates over the scaled effect c_k = b_k / s_k instead (#1772). The same
# value is then, for that effect,
#
#     sum_i -log f(y_i | eta_i(s c)) + 1/2 c_k' R^-1 c_k - 1/2 logdet R^-1 + 1/2 logdet H_c(c),
#
# H_c the Hessian in c: the Jacobian s_k^G of the change of variable cancels G log s_k, and a Laplace
# value does not change under a linear change of variable. No 1 / s_k^2 appears, so the value stays
# finite and accurate as s_k -> 0 (it tends to the model without that effect), and no fixed box on
# the log SDs is needed. For s_k >= 1 the effect is b_k itself, with prior precision 1 / s_k^2 <= 1.
# In the code `tsc[k]` = min(s_k, 1) multiplies the effect and `prec[k]` = min(1, 1 / s_k^2) is its
# prior precision.

function _fit_student_structured_laplace(fam::Student, y, Xμ, Xσ, Xν, C, labels, slope, slope_name,
                                         nmμ, nmσ, nmν, grp, g_tol; se::Bool = true)
    size(Xσ, 2) == 1 && size(Xν, 2) == 1 && all(==(1.0), Xσ) && all(==(1.0), Xν) || throw(ArgumentError(
        "Student `spatial(...)` on the mean requires `sigma ~ 1` and `nu ~ 1`; covariate `sigma` or `nu` " *
        "formulas are not implemented on this route."))
    Q, gidx = _general_cov_setup(C, labels; normalize = true)
    G = size(Q, 1)
    Qd = Matrix{Float64}(Q)
    logdetQ = logdet(cholesky(Symmetric(Qd)))
    n = length(y); yv = Float64.(y)
    pμ = size(Xμ, 2); k0 = pμ + 2
    w = slope === nothing ? [ones(n)] : [ones(n), Float64.(slope)]
    K = length(w); q = K * G
    cols = [(k - 1) * G .+ gidx for k in 1:K]

    # `b` holds the effect divided by `tsc[k]` throughout this function and its callers.
    function joint_terms(b, η0, ησ, ην, tsc, prec; expected::Bool = false)
        T = promote_type(eltype(b), typeof(η0[1]), typeof(ησ), typeof(ην), eltype(tsc), eltype(prec))
        H = zeros(T, q, q); grad = zeros(T, q); data = zero(T)
        @inbounds for i in 1:n
            η = η0[i]
            for k in 1:K
                η += w[k][i] * tsc[k] * b[cols[k][i]]
            end
            v, g1, wt, wE = _indep_obs_terms(Val(:student), yv[i], η, ησ, ην)
            expected && (wt = wE)
            data += v
            for k in 1:K
                wk = w[k][i] * tsc[k]; iszero(w[k][i]) && continue
                ck = cols[k][i]
                grad[ck] += wk * g1
                for l in 1:K
                    wl = w[l][i] * tsc[l]; iszero(w[l][i]) && continue
                    H[ck, cols[l][i]] += wk * wl * wt
                end
            end
        end
        pen = zero(T)
        for k in 1:K
            r = (k - 1) * G .+ (1:G)
            bk = b[r]; Qb = Qd * bk
            grad[r] .+= prec[k] .* Qb
            H[r, r] .+= prec[k] .* Qd
            pen += prec[k] * dot(bk, Qb)
        end
        return data + 0.5 * pen, grad, H
    end
    function inner_mode(η0, ησ, ην, tsc, prec, b0; maxiter::Int = 200, tol::Real = 1e-10)
        b = copy(b0)
        for it in 1:maxiter
            J0, grad, H = joint_terms(b, η0, ησ, ην, tsc, prec)
            isfinite(J0) || return b, false
            ch = cholesky(Symmetric(H); check = false)
            if !issuccess(ch)                          # indefinite: expected-information direction
                ch = cholesky(Symmetric(last(joint_terms(b, η0, ησ, ην, tsc, prec; expected = true)));
                              check = false)
                issuccess(ch) || return b, false
            end
            step = ch \ grad
            norm(step) <= tol * (1 + norm(b)) && return b, true
            _newton_decrement_floor(grad, step, J0) && return b .- step, true
            _newton_stall_floor(it, step, b) && return b, true
            α = 1.0; accepted = false
            while α >= 1e-10
                trial = b .- α .* step
                Jt = first(joint_terms(trial, η0, ησ, ην, tsc, prec))
                if isfinite(Jt) && Jt <= J0
                    b = trial; accepted = true; break
                end
                α /= 2
            end
            accepted || return b, norm(grad, Inf) <= 1e-6 * (1 + n)
        end
        return b, false
    end

    last_b = zeros(q)
    function nll(θ)
        T = eltype(θ)
        η0 = Xμ * θ[1:pμ]; ησ = θ[pμ+1]; ην = θ[pμ+2]; lsg = θ[k0+1:k0+K]
        # No fixed box on the log SDs or the residual log scale (#1772): a value that is really
        # not finite is rejected by the checks below.
        small = [_indep_primal(l) < 0 for l in lsg]
        tsc = [small[k] ? exp(lsg[k]) : one(T) for k in 1:K]
        prec = [small[k] ? one(T) : exp(-2 * lsg[k]) for k in 1:K]
        f0 = (_indep_primal.(η0), _indep_primal(ησ), _indep_primal(ην), _indep_primal.(tsc),
              _indep_primal.(prec))
        b̂, ok = inner_mode(f0..., last_b)
        ok || ((b̂, ok) = inner_mode(f0..., zeros(q)))
        ok || return T(1e18)
        T === Float64 && (last_b .= b̂)
        b = Vector{T}(b̂)
        for _ in 1:2                                   # lift b̂ to b̂(θ) in dual arithmetic
            _, grad, H = joint_terms(b, η0, ησ, ην, tsc, prec)
            ch = cholesky(Symmetric(H); check = false)
            issuccess(ch) || return T(1e18)
            b = b .- (ch \ grad)
        end
        J, _, H = joint_terms(b, η0, ησ, ην, tsc, prec)
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return T(1e18)
        val = J + G * sum(k -> small[k] ? zero(T) : lsg[k], 1:K) - 0.5 * K * logdetQ + 0.5 * logdet(ch)
        isfinite(val) || return T(1e18)
        return val
    end

    # Start as the independent-effects route: OLS mean, sigma at half the residual spread, nu = 2 + e^eta at 12.
    θ0 = zeros(k0 + K)
    βμ0 = Xμ \ yv
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(yv - Xμ * βμ0) + eps()) - log(2.0)
    θ0[pμ+2] = log(10.0)
    for k in 1:K
        sw = all(==(1.0), w[k]) ? 1.0 : max(std(w[k]), 1e-8)
        θ0[k0+k] = θ0[pμ+1] - log(sw)
    end
    opts = Optim.Options(g_tol = g_tol, iterations = 1000, f_reltol = NaN, x_abstol = NaN, x_reltol = NaN)
    res, nllhat, converged, V = _student_structured_optimize(nll, θ0, opts; se = se,
                                                             warm = last_b)
    # Never expose a non-finite objective as a competitive log-likelihood.
    nllhat = isfinite(nllhat) ? nllhat : 1e18
    θ̂ = Optim.minimizer(res)
    sdlabels = K == 1 ? [String(grp)] : [String(grp), "$(grp):$(slope_name)"]
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:pμ, :sigma => (pμ+1):(pμ+1), :nu => (pμ+2):(pμ+2),
                                         :resd => (k0+1):(k0+K)]
    names = Pair{Symbol,Vector{String}}[:mu => nmμ, :sigma => nmσ, :nu => nmν, :resd => sdlabels]
    means = Dict(:mu => Xμ * θ̂[1:pμ]); obs = Dict(:mu => yv)
    ην_hat = Float64(θ̂[pμ+2])
    scales = Dict{Symbol,Vector{Float64}}(:sigma => fill(exp(θ̂[pμ+1]), n),
                                          :nu => fill(_student_nu_response(ην_hat), n),
                                          :eta_nu => fill(ην_hat, n))
    fit = DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, converged, means, obs, scales)
    return _withiterations(_withmarginal(_withnll(fit, nll), :Laplace), Optim.iterations(res))
end

# The value of `nll` at `θ` once two successive calls below the failure marker agree, or NaN.
function _student_settled_nll(nll, θ)
    value = nll(θ)
    for _ in 1:50
        again = nll(θ)
        again < 1e17 && isapprox(again, value; rtol = 1e-10) && return again
        value = again
    end
    return NaN
end

# Judge every accepted minimizer by the same stationarity rule, including the
# last allowed restart. Keep its Hessian for covariance rather than recomputing it.
# `warm` is the inner-mode start that `nll` reads and writes. The Student inner
# objective can have several modes, so a rejected restart must give it back, or
# `nll` would no longer reproduce the reported value at the returned point.
function _student_structured_optimize(nll, θ0, opts; se::Bool, warm = Float64[])
    res = Optim.optimize(nll, θ0, Optim.BFGS(), opts; autodiff = :forward)
    nllhat = 1e18
    converged = false
    H = nothing
    for k in 0:8                                       # initial fit plus bounded restarts (#827)
        incumbent_warm = copy(warm)
        trial = if k == 0
            res
        else
            Optim.optimize(nll, Optim.minimizer(res), isodd(k) ? Optim.LBFGS() : Optim.BFGS(),
                           opts; autodiff = :forward)
        end
        θ̂ = Optim.minimizer(trial)
        if !all(isfinite, θ̂)
            warm .= incumbent_warm
            break
        end
        # A failed line search can leave Optim's cached minimum stale (#827).
        value = nll(θ̂)
        valid = isfinite(value) && value < 1e17
        if k > 0 && (!valid || (isfinite(nllhat) && value >= nllhat))
            warm .= incumbent_warm
            break
        end
        res, nllhat = trial, value
        capped = _optim_capped(res)
        # A constant barrier has zero derivatives, not a stationary likelihood.
        # se=false suppresses covariance, not the curvature test.
        H = valid && (!capped || se) ? ForwardDiff.hessian(nll, θ̂) : nothing
        if H !== nothing && !all(isfinite, H)
            H = nothing
        end
        if H !== nothing && !capped
            g = ForwardDiff.gradient(nll, θ̂)
            if all(isfinite, g)
                converged = _unitfree_converged(H, g)
                converged && break
            else
                H = nothing
            end
        end
    end
    # The inner mode is warm-started and the Student inner objective can have several
    # modes, so report only a value that a further call to `nll` repeats.
    θ̂ = Optim.minimizer(res)
    if all(isfinite, θ̂) && isfinite(nllhat) && nllhat < 1e17
        settled = _student_settled_nll(nll, θ̂)
        if !isapprox(settled, nllhat; rtol = 1e-10)
            nllhat = settled
            converged = false
            H = nothing
            if isfinite(settled) && settled < 1e17
                H = ForwardDiff.hessian(nll, θ̂)
                g = ForwardDiff.gradient(nll, θ̂)
                all(isfinite, H) && all(isfinite, g) || (H = nothing)
                converged = H !== nothing && !_optim_capped(res) && _unitfree_converged(H, g)
            end
        end
    end
    V = se && H !== nothing ?
        _vcov_from_hessian(H; context = "Laplace Student (coordinate spatial effect)") :
        fill(NaN, length(θ0), length(θ0))
    return res, nllhat, converged, V
end
