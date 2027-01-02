# ordinary_laplace.jl — opt-in `marginal = :Laplace` for an ordinary random
# intercept `(1 | g)` on the mean of Poisson, Binomial, NegBinomial2, Gamma and
# Beta (Arc 2, drmTMB same-target parity).
#
# Why a separate route. The default `marginal = :LA` integrates an ordinary
# `(1 | g)` by 32-node Gauss–Hermite quadrature per group (see the
# `_fit_*_ranef` fitters). drmTMB (TMB) integrates the same model by the
# Laplace approximation, so the two engines fit the same model but report
# different log-likelihoods and estimates. `:Laplace` fits the TMB objective:
#
#     −log L(θ) ≈ −ℓ(y | b̂) + ½ b̂′b̂/σ² + G·log σ + ½ log det H(b̂)
#
# with b̂ the joint inner mode and H the Hessian of the penalized negative
# log-likelihood in b (the `(2π)` constants cancel). The Laplace approximation is
# invariant to the affine reparameterisation b = σu, so this equals TMB's value
# on its `u`-scale parameterisation exactly.
#
# The machinery is not new: it is the verified sparse-Laplace spine of the
# structured routes (`sparse_laplace_glmm.jl`: phylo/relmat/animal), with the
# prior precision Q = I (independent groups) and the observation→latent map
# equal to the group index. Differences from those routes, all so that value
# and gradient describe TMB's function everywhere: the random-effect log-SD and
# the dispersion are unclamped (`raw_scales = true`); NB2 uses a kernel that
# stays accurate at a huge size 1/σ² (`Val(:nb2_raw)`, below); and the inner
# mode is solved to 1e-13 (`_ORDINARY_LAPLACE_NEWTON_TOL`).
#
# Student() takes the same opt-in through its own `drm` method (see the end of this
# file, `_fit_student_ordinary_laplace`; #714).
#
# Scope (everything else is refused, never silently rerouted to `:LA`):
#   * exactly one ordinary `(1 | g)` on `mu` (Poisson may add one `offset(...)`,
#     #941); no `(1 + x | g)`, `(0 + x | g)`,
#     crossed/multiple terms, structured markers, `meta_V`, `zi`/`hu`;
#   * NegBinomial2 / Gamma / Beta with `sigma ~ 1` or fixed-effect `sigma` covariates (no
#     random effect on sigma, no coupled location–scale `(1 | p | g)`); covariates on
#     `sigma` use the adaptive quadrature at one node, which is the Laplace approximation;
#   * maximum likelihood only (`method = :REML` is refused).
#
# The family `drm` methods delegate here with one line placed before any of
# their own routing; `:LA`, `:VA` and `:AGHQ` never reach this file.

_scalar_laplace_requested(marginal) =
    marginal isa Symbol && Symbol(uppercase(String(marginal))) === :LAPLACE

# Kind of a random-effect term's left-hand side without `_re_kind`'s errors on three or more coefficients:
# `:intercept`, `:slope` (`0 + x`), `:corr` (`1 + x [+ z [+ w]]`) or `:other`.
function _laplace_lhs_kind(lhs)
    lhs isa ConstantTerm && return lhs.n == 1 ? :intercept : :other
    (lhs isa FunctionTerm && lhs.f === (+)) || return :other
    consts = filter(t -> t isa ConstantTerm, lhs.args)
    vars = filter(t -> t isa Term, lhs.args)
    length(consts) + length(vars) == length(lhs.args) && length(consts) == 1 && !isempty(vars) || return :other
    consts[1].n == 1 && return :corr
    return length(vars) == 1 ? :slope : :other
end

# `marginal = :Laplace` on one ordinary correlated block `(1 + x | g)` (Poisson, NegBinomial2, Binomial; q = 2
# for the counts, q = 2 to 4 for Binomial), constant SDs. The counts reuse the identity-kernel Laplace of
# `ordinary_q2_sd.jl`; Binomial reuses the SD-regression group integral with a single adaptive node, which
# is the Laplace approximation. A Poisson mean `offset(...)` is applied (it agrees with drmTMB 0.8.1, pinned in
# `test_laplace_parity.jl`); NegBinomial2 and Binomial refuse offsets here. `meta_V`, `zi`/`hu` and a `sigma` formula stay refused.
function _ordinary_corr_laplace(f::DrmFormula, fam, fixed_mu, lhs, group::Symbol;
                                data, tree, K, A, coords, g_tol, se)
    (tree === nothing && K === nothing && A === nothing && coords === nothing) ||
        _ordinary_laplace_reject(fam, "structured covariance inputs")
    if fam isa Binomial
        fixed_mu, off = _extract_offset(fixed_mu)
        off === nothing || _refuse_offset_route(fam, "`marginal = :Laplace`")
        vars = [t.sym for t in lhs.args if t isa Term]
        any(t -> t isa ConstantTerm && t.n == 1, lhs.args) && 2 <= length(vars) + 1 <= 4 ||
            _ordinary_laplace_reject(fam, "`$lhs` (up to four coefficients `(1 + x1 + x2 + x3 | g)` are covered)")
        s, ntr = _binomial_response(f, data)
        _, Xμ, nmμ = _design(f.response, fixed_mu, data)
        gidx, G = _group_index(getproperty(data, group); col = group)
        n = length(s)
        Zre = ones(n, length(vars) + 1)
        for (j, v) in enumerate(vars)
            x = getproperty(data, v)
            x isa AbstractVector{<:Real} && all(isfinite, x) || _ordinary_laplace_reject(fam,
                "a non-numeric or non-finite random-slope predictor `$v`")
            Zre[:, j + 1] = Float64.(x)
            _binomial_check_slope_identifiable(Float64.(x), gidx, G, group)
        end
        members = [:intercept; vars]
        Zgs = [ones(G, 1) for _ in members]
        nmsds = [["$(group):log_sd_$m"] for m in members]
        blocks = Symbol[Symbol("sdconst_", m) for m in members]
        fit = _fit_binomial_sd_regression(fam, s, ntr, Xμ, Zgs, nmsds, gidx, G, nmμ, group, g_tol, blocks;
                                          nq = 1, Zre = Zre, correlated = true)
        return _withformula(_withmarginal(fit, :Laplace), f)
    end
    block = _ordinary_q2_block(Dict(f.forms)[:mu])
    block === nothing && _ordinary_laplace_reject(fam, "`$lhs` (only the two-coefficient block `(1 + x | g)` is covered)")
    return _withmarginal(_drm_count_ordinary_q2_sd(f, fam, block; data, tree, K, A, Ainv = nothing, coords, g_tol, se, plain = true), :Laplace)
end

function _ordinary_laplace_reject(fam, what)
    throw(ArgumentError(
        "marginal = :Laplace is not available for $(nameof(typeof(fam)))() with $what. " *
        "This route covers exactly one ordinary random intercept `(1 | g)` on the mean for " *
        "Poisson, Binomial, NegBinomial2, Gamma, Beta and BetaBinomial (fixed-effect `sigma` formulas " *
        "for the three scale families), fitted by maximum likelihood. Omit `marginal` (the default `:LA`) for " *
        "other models."))
end

_ordinary_laplace_has_sigma(::Union{NegBinomial2,Gamma,Beta}) = true
_ordinary_laplace_has_sigma(_) = false

"""
    _drm_ordinary_laplace(f, fam; data, tree, K, A, coords, g_tol, se, method)

Front end for `drm(f, fam; marginal = :Laplace)` on Poisson, Binomial,
NegBinomial2, Gamma and Beta. Validates the admitted shape (one ordinary
`(1 | g)` on the mean; `sigma ~ 1` for scale families; ML), then fits the
TMB-convention Laplace marginal. Returns a `DrmFit` tagged `marginal = :Laplace`
with blocks `:mu`, (`:sigma`,) `:resd` (the random-effect log-SD).
"""
function _drm_ordinary_laplace(f::DrmFormula, fam; data, tree = nothing,
                               K = nothing, A = nothing, coords = nothing,
                               g_tol::Real = 1e-8, se::Bool = true,
                               method = nothing)
    meth = _reject_method_as_marginal(fam, method; allow_reml = true)
    meth === :REML && _ordinary_laplace_reject(fam, "`method = :REML`")
    missing_fit = _fit_observed_response_rows(f, data) do data_observed
        _drm_ordinary_laplace(f, fam; data = data_observed, tree = tree, K = K,
                              A = A, coords = coords, g_tol = g_tol, se = se,
                              method = method)
    end
    missing_fit !== nothing && return missing_fit

    _lss_only_gaussian_guard(f, fam)
    rhs = Dict(f.forms)
    # Poisson / NB2 `zi` or `hu` with a random intercept: same Laplace objective, own front end.
    if fam isa Union{Poisson,NegBinomial2} && (haskey(rhs, :zi) || haskey(rhs, :hu)) &&
       !isempty(_split_ranef(rhs[:mu])[2])
        return _drm_zi_re_laplace(f, fam; data = data, g_tol = g_tol)
    end
    has_sigma = _ordinary_laplace_has_sigma(fam)
    for (pname, r) in f.forms
        pname === :mu && continue
        if pname === :sigma && has_sigma
            _, re2, mv2, st2 = _split_ranef(r)
            (isempty(re2) && mv2 === nothing && st2 === nothing) ||
                _ordinary_laplace_reject(fam, "a random effect on `sigma`")
        elseif pname === :sigma && r === ConstantTerm(1)
            continue                                   # `bf` fills `sigma ~ 1` for mean-only families
        else
            _ordinary_laplace_reject(fam, "a `$pname` formula")
        end
    end
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    # #941 / #938: `offset(...)` (coefficient fixed at 1) is applied for Poisson and
    # for the scale families of `_fit_scale_ordinary_laplace` (NegBinomial2, Gamma,
    # Beta); Binomial refuses it here rather than letting `_design` build it.
    fixed_mu, offset_term = _extract_offset(fixed_mu)
    mv === nothing || _ordinary_laplace_reject(fam, "a `meta_V` marker")
    st === nothing || _ordinary_laplace_reject(fam, "a phylogenetic/structured random effect")
    # Independent intercept-plus-slope terms already take the dense TMB-convention Laplace by default.
    if length(re) > 1 && _has_indep_slopes(re) && !(fam isa Binomial && fam.link !== :logit)
        return drm(f, fam; data = data, tree = tree, K = K, A = A, coords = coords,
                   g_tol = g_tol, se = se, method = method)
    end
    # Three or more crossed intercepts `(1 | g) + (1 | h) + (1 | k)` for Binomial: the default route is the dense
    # TMB-convention Laplace spine and tags its fit `:Laplace`, so `update()` (which repeats the stored tag) and an
    # explicit `marginal = :Laplace` call must reach that same fit. Exactly two crossed intercepts keep the
    # explicit refusal below (their default fit is tagged `:LA`).
    if length(re) > 2 && fam isa Binomial && all(r -> _laplace_lhs_kind(r[1]) === :intercept, re)
        return drm(f, fam; data = data, tree = tree, K = K, A = A, coords = coords,
                   g_tol = g_tol, se = se, method = method)
    end
    length(re) == 1 || _ordinary_laplace_reject(fam,
        isempty(re) ? "no random effect (fixed-effects-only)" : "crossed/multiple random effects")
    # Render the term as the user wrote it: a FunctionTerm such as `1 + x`
    # prints as `:(1 + x)`, so show its original expression instead.
    lhs = re[1][1]
    lhs_text = hasproperty(lhs, :exorig) ? string(lhs.exorig) : string(lhs)
    # A single independent slope `(0 + x | g)` already takes the dense TMB-convention Laplace route
    # (`indep_slopes_laplace.jl`) by default, so the explicit keyword is the same fit.
    if _laplace_lhs_kind(lhs) === :slope && haskey(rhs, :mu) && !(fam isa Binomial && fam.link !== :logit)
        return drm(f, fam; data = data, tree = tree, K = K, A = A, coords = coords,
                   g_tol = g_tol, se = se, method = method)
    end
    # A correlated block `(1 + x | g)` with constant SDs: the same model as `sd(.) ~ 1` on every coefficient,
    # fitted with the group integral of the SD-regression routes (see `_ordinary_corr_laplace`).
    if _laplace_lhs_kind(lhs) === :corr && fam isa Union{Poisson,NegBinomial2,Binomial} && re[1][2] isa Symbol
        return _ordinary_corr_laplace(f, fam, fixed_mu, lhs, re[1][2]; data, tree, K, A, coords, g_tol, se)
    end
    lhs isa ConstantTerm && lhs.n == 1 ||
        _ordinary_laplace_reject(fam, "`($lhs_text | $(re[1][2]))` (only `(1 | g)` is covered)")
    grp = re[1][2]
    gidx, G = _group_index(getproperty(data, grp); col = grp)

    if fam isa Binomial
        s, ntr = _binomial_response(f, data)
        _, Xμ, nmμ = _design(f.response, fixed_mu, data)
        off = _offset_for_fit(fam, offset_term, data, length(s))
        # :probit / :cloglog: the sparse kernel is logit-only, so the group integral is the existing adaptive
        # quadrature at one node, which is the Laplace approximation (the same device as the correlated block).
        fit = fam.link === :logit ?
            _fit_binomial_ordinary_laplace(fam, s, ntr, Xμ, gidx, G, nmμ, grp, g_tol; se = se, offset = off) :
            _fit_binomial_ranef(fam, s, ntr, Xμ, gidx, G, nmμ, grp, g_tol; nq = 1, offset = off)
    else
        y, Xμ, nmμ = _design(f.response, fixed_mu, data)
        if fam isa Poisson
            all(yi -> yi ≥ 0 && isinteger(yi), y) ||
                error("Poisson() requires non-negative integer counts as the response")
            off = offset_term === nothing ? zeros(length(y)) : _offset_vector(offset_term, data)
            length(off) == length(y) ||
                error("Poisson(): `offset(...)` must have one value per observation")
            fit = _fit_poisson_ordinary_laplace(fam, y, Xμ, gidx, G, nmμ, grp, g_tol;
                                                se = se, offset = off,
                                                prior_w = _ctl_weights_or_nothing(length(y)))
        else
            _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
            if size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])
                fit = _fit_scale_ordinary_laplace(fam, y, Xμ, gidx, G, nmμ, nmσ, grp, g_tol; se = se,
                                                  offset = _offset_for_fit(fam, offset_term, data, length(y)))
            else
                # Fixed-effect covariates on `sigma`: the sparse kernel holds one dispersion, so the group
                # integral is the existing adaptive quadrature at one node, which is the Laplace approximation.
                offset_term === nothing || _refuse_offset_route(fam, "`marginal = :Laplace` with a `sigma` formula")
                fit = fam isa NegBinomial2 ? _fit_negbin2_ranef(fam, y, Xμ, Xσ, gidx, G, nmμ, nmσ, grp, g_tol; K = 1) :
                      fam isa Gamma ? _fit_gamma_ranef(fam, y, Xμ, Xσ, gidx, G, nmμ, nmσ, grp, g_tol; K = 1) :
                      _fit_beta_ranef(fam, y, Xμ, Xσ, gidx, G, nmμ, nmσ, grp, g_tol; K = 1)
            end
        end
    end
    return _withformula(_withmarginal(fit, :Laplace), f)
end

# Shared outer loop. `fg(θ, b0, grad)` is one of the verified sparse-Laplace
# kernels closed over its data; it returns `(val, g, b, ok)` when `grad` and
# `(val, b, ok)` otherwise. The optimiser sequence is the structured routes'
# (LBFGS/backtracking, short polish, #422 boundary polish, #491 convergence
# flag, finite-difference Hessian for the Wald covariance), plus a scale-free
# Newton-decrement fallback for the convergence flag (see below).
function _ordinary_laplace_optimize(fg, θ0, n::Int, q::Int, g_tol; se::Bool,
                                    context::AbstractString,
                                    polish_iterations::Int = 15)
    last_b = zeros(q)
    function eval_laplace(θ, grad::Bool)
        out = fg(θ, last_b, grad)
        ok = out[end]
        ok || (out = fg(θ, zeros(q), grad); ok = out[end])
        if !ok
            return grad ? (1e18, fill(NaN, length(θ))) : 1e18
        end
        last_b .= out[end-1]
        return grad ? (out[1], out[2]) : out[1]
    end
    nll(θ) = eval_laplace(θ, false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ, true)
        Gout .= g
        return Gout
    end
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = try
        θp = Optim.minimizer(res_fast)
        odp = Optim.OnceDifferentiable(nll, grad!, θp)
        Optim.optimize(odp, θp, Optim.LBFGS(),
                       Optim.Options(g_tol = g_tol, iterations = polish_iterations))
    catch e
        e isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    if nllhat > nll(Optim.minimizer(res_fast))          # polish may only improve
        θ̂ = Optim.minimizer(res_fast); nllhat = nll(θ̂)
    end
    θ̂, nllhat = _laplace_boundary_polish(nll, grad!, θ̂, nllhat)   # issue #422
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    # A small family `sigma` (e.g. 0.01) makes the curvature in the mean
    # coefficients ~1e6: LBFGS then stops ~1e-6 from the optimum, where the
    # raw gradient is still ~1e-2 and the gradient rule above says "not
    # converged" although the fit matches native drmTMB. Only in that case, ask
    # the scale-free question instead. Fits that already pass are untouched.
    # LBFGS leaves θ̂ ~1e-4 SE from the optimum there, which can miss a 1e-5
    # relative parity bar on a coefficient; a few Newton steps on the outer
    # gradient close that gap before the question is asked.
    if !converged && isfinite(nllhat) && nllhat < 1e17
        θ̂, gfinal = _ordinary_laplace_newton_polish(grad!, θ̂, gfinal)
        nllhat = nll(θ̂)
        converged = _ordinary_laplace_newton_converged(grad!, θ̂, gfinal)
    end
    V = _ordinary_laplace_vcov(nll, θ̂, n; se = se, context = context, grad! = grad!)
    return θ̂, nllhat, converged, V, nll, grad!
end

# Wald covariance from the Hessian of the outer objective, or a NaN matrix when `se = false`.
# The Hessian is a central difference of the exact outer gradient (#1091); second differences of
# the objective value carry its evaluation error divided by h². The scales of these routes are
# unclamped, so the gradient holds everywhere. The value differences stay for a random-effect SD
# that has collapsed (`_SE_LOGSD_LO`; the last coordinate is its log), where the objective is
# flat, and for a gradient Hessian that is not finite or not positive definite, whose report
# belongs to the covariance guard.
function _ordinary_laplace_vcov(nll, θ̂, n::Int; se::Bool, context::AbstractString,
                                grad! = nothing)
    V = if se
        H = grad! === nothing || θ̂[end] < _SE_LOGSD_LO ? nothing :
            _finite_hessian_from_gradient(grad!, θ̂; require_pd = false, context = context)
        if H === nothing || !all(isfinite, H) || !isposdef(Symmetric(H))
            H = _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        end
        _vcov_from_fd_hessian(H; context = context)
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    return Matrix(V)
end

# Hessian of the outer objective by central differences of its analytic gradient.
function _ordinary_laplace_grad_hessian(grad!, θ; h::Real = 1e-5)
    p = length(θ)
    H = zeros(p, p)
    gp = zeros(p); gm = zeros(p)
    for i in 1:p
        hi = h * (1 + abs(θ[i]))
        e = zeros(p); e[i] = hi
        grad!(gp, θ .+ e); grad!(gm, θ .- e)
        H[:, i] .= (gp .- gm) ./ (2hi)
    end
    return Symmetric(_sym_mid.(H, H'))
end

# Scale-free convergence: the Newton decrement λ² = g′H⁻¹g at θ̂. It does not
# change when a parameter is rescaled; λ²/2 is the objective gap to the local
# quadratic minimum, and every coordinate lies within λ standard errors of it.
# λ² ≤ 1e-8 means each estimate is within 1e-4 SE of the optimum. It uses the
# analytic gradient only: at σ ≈ 0.01 the objective VALUE is reproducible only
# to ~1e-9 (inner-mode accuracy), below which a value-based check cannot see.
# It needs a positive-definite Hessian, so a flat (collapsed-variance)
# direction never passes here; such fits keep the gradient rule's verdict.
const _ORDINARY_LAPLACE_DECREMENT_TOL = 1e-8

# Up to `maxiter` Newton steps θ ← θ − H⁻¹g with H the central-difference
# Hessian of the analytic gradient. Only from inside the quadratic basin
# (λ² ≤ 1e-2), and a step is kept only if it lowers the Newton decrement, so it
# can only move θ̂ closer to the optimum it already sits next to. It judges by
# the gradient, not the value, for the reason given below.
function _ordinary_laplace_newton_polish(grad!, θ̂, gfinal; maxiter::Int = 3)
    θ = copy(θ̂); g = copy(gfinal)
    all(isfinite, g) || return θ, g
    for _ in 1:maxiter
        C = cholesky(_ordinary_laplace_grad_hessian(grad!, θ); check = false)
        issuccess(C) || break
        step = C \ g
        λ2 = dot(g, step)
        (λ2 <= 1e-2 && λ2 > 0) || break
        θt = θ .- step
        gt = zeros(length(θ)); grad!(gt, θt)
        all(isfinite, gt) || break
        Ct = cholesky(_ordinary_laplace_grad_hessian(grad!, θt); check = false)
        issuccess(Ct) || break
        dot(gt, Ct \ gt) < λ2 || break
        θ, g = θt, gt
    end
    return θ, g
end

function _ordinary_laplace_newton_converged(grad!, θ̂, gfinal)
    all(isfinite, gfinal) || return false
    C = cholesky(_ordinary_laplace_grad_hessian(grad!, θ̂); check = false)
    issuccess(C) || return false
    return dot(gfinal, C \ gfinal) <= _ORDINARY_LAPLACE_DECREMENT_TOL
end

_ordinary_laplace_Q(G::Int) = spdiagm(0 => ones(Float64, G))

# Inner-mode tolerance (relative Newton step). The outer gradient assumes the
# inner gradient is zero at b̂; its error is ≈ H_bb·δb. A small family `sigma`
# makes H_bb large (≈ 1e6 per group at Gamma sigma = 0.003), so the structured
# routes' 1e-10 leaves a ~1e-3 error in the mean-coefficient gradient and the
# outer optimum drifts ~1e-5 from TMB's. Newton is quadratic here, so 1e-13
# costs about one extra inner step.
const _ORDINARY_LAPLACE_NEWTON_TOL = 1e-13

# Fitted-row modes for `fitted(fit)` (the conditional default) on the ordinary `(1 | g)` routes: one
# inner-mode solve at the final θ̂ with the objective's own kernel `fg` (cold start, tolerance 1e-13),
# loaded to the rows by the group index. It does not touch the fit's values, closures or optimiser state.
_record_ordinary_laplace_modes!(scales, fg, θ̂, G, gidx) =
    _record_laplace_modes!(scales, (θ, b0) -> fg(θ, b0, false), θ̂, zeros(G), gidx)

function _fit_poisson_ordinary_laplace(fam::Poisson, y, Xμ, gidx, G, nmμ, grp, g_tol;
                                       se::Bool = true,
                                       offset::AbstractVector{<:Real} = zeros(length(y)),
                                       prior_w = nothing)
    n = length(y); pμ = size(Xμ, 2)
    Q = _ordinary_laplace_Q(G)
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    off = Float64.(offset)                               # #941: offset() coefficient fixed at 1
    has_off = any(!iszero, off)
    fg = (θ, b0, grad) -> _poisson_phylo_laplace_fg(y, Xμ, gidx, Q, 0.0, lf, θ;
                                                    grad = grad, b0 = b0, raw_scales = true,
                                                    newton_tol = _ORDINARY_LAPLACE_NEWTON_TOL,
                                                    offset = has_off ? off : nothing,
                                                    weights = prior_w)
    β0 = _poisson_fixed_start(y, Xμ)
    has_off && (β0[1] -= sum(off) / n)
    θ0 = vcat(β0, log(0.4))
    θ̂, nllhat, conv, V, nll, grad! = _ordinary_laplace_optimize(
        fg, θ0, n, G, g_tol; se = se, context = "ordinary Laplace Poisson (1 | $grp)")
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+1)]
    names = [:mu => nmμ, :resd => [String(grp)]]
    means = Dict(:mu => exp.(Xμ * θ̂[1:pμ] .+ off))
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict{Symbol,Vector{Float64}}()
    _record_ordinary_laplace_modes!(scales, fg, θ̂, G, gidx)   # modes for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, conv, means, obs, scales)
    return _withnll(fit, nll, grad!)
end

function _fit_binomial_ordinary_laplace(fam::Binomial, s, ntr, Xμ, gidx, G, nmμ, grp,
                                        g_tol; se::Bool = true, offset = nothing)
    n = length(s); pμ = size(Xμ, 2)
    Q = _ordinary_laplace_Q(G)
    sint = round.(Int, s); nint = round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) -
                 _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = (s = sint, ntr = nint, logchoose = logchoose)
    kind = Val(:binomial)
    fg = (θ, b0, grad) -> _phylo_mean_laplace_fg(kind, aux, n, Xμ, gidx, Q, 0.0, θ;
                                                 grad = grad, b0 = b0, raw_scales = true,
                                                 newton_tol = _ORDINARY_LAPLACE_NEWTON_TOL,
                                                 offset = offset)
    p̄ = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    θ0 = zeros(pμ + 1); θ0[1] = log(p̄ / (1 - p̄)); θ0[end] = log(0.4)
    θ0[1:pμ] .= _offset_start(θ0[1:pμ], Xμ, offset)   # #1337
    θ̂, nllhat, conv, V, nll, grad! = _ordinary_laplace_optimize(
        fg, θ0, n, G, g_tol; se = se, context = "ordinary Laplace Binomial (1 | $grp)")
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+1)]
    names = [:mu => nmμ, :resd => [String(grp)]]
    η̂ = _eta_with_offset(Xμ, θ̂[1:pμ], offset)
    means = Dict(:mu => [_laplace_mean(kind, η̂[i]) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, aux, i) for i in 1:n])
    scales = Dict(:trials => Float64.(nint))
    _record_ordinary_laplace_modes!(scales, fg, θ̂, G, gidx)   # modes for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, conv, means, obs, scales)
    return _withnll(fit, nll, grad!)
end

_ordinary_laplace_scale_setup(::NegBinomial2, y, Xμ) =
    (Val(:nb2_raw), _ordinary_laplace_nb2_setup(y, Xμ)...)
_ordinary_laplace_scale_setup(::Gamma, y, Xμ) =
    (Val(:gamma_fixed), _gamma_laplace_setup(y, Xμ; raw_scales = true)...)
_ordinary_laplace_scale_setup(::Beta, y, Xμ) =
    (Val(:beta_fixed), _beta_laplace_setup(y, Xμ; raw_scales = true)...)

# ---- NB2 on unclamped scales: a large-size-stable kernel (`Val(:nb2_raw)`) ----
# With the dispersion unclamped, near-Poisson data drive the size r = 1/σ² far
# above e^20. The structured kernel `:nb2_fixed` then subtracts numbers of size
# r·log r (`loggamma(y + r) − loggamma(r)`, and the digamma difference) and loses
# every digit: at r ≈ e^115 it reports a log-likelihood near 0 for data whose true
# value is −613, and the optimiser walks there. `:nb2_raw` is the same log-density,
#
#     log p = A(y, r) − log y! + y log μ − (y + r) log1p(μ/r),
#     A(y, r) = log Γ(y + r) − log Γ(r) − y log r,
#
# written without those cancellations (the idea behind TMB's
# `dnbinom_robust`): A and its r-derivative come from the Stirling series when
# r ≥ `_NB2_RAW_STIRLING_MIN`, and every ratio μ/r enters through log1p. It is
# used only by the ordinary `marginal = :Laplace` route. `:nb2_fixed` (the default
# and structured routes) shares the mean terms (`_nb2_raw_pql`, #1770) but keeps the
# plain log Γ difference, which is accurate there because it holds r at or below e^8.
const _NB2_RAW_STIRLING_MIN = 100.0

_nb2_raw_tail(z) = inv(12z) - inv(360z^3) + inv(1260z^5)          # log Γ Stirling tail
_nb2_raw_tail_d(z) = -inv(12z^2) + inv(120z^4) - inv(252z^6)      # its derivative

# A(y, r) = log Γ(y + r) − log Γ(r) − y log r.
function _nb2_raw_lgamma_ratio(y, r)
    r < _NB2_RAW_STIRLING_MIN && return loggamma(y + r) - loggamma(r) - y * log(r)
    z = r + y
    return (z - 0.5) * log1p(y / r) - y + _nb2_raw_tail(z) - _nb2_raw_tail(r)
end

# ∂A/∂r = ψ(y + r) − ψ(r) − y/r.
function _nb2_raw_digamma_ratio(y, r)
    r < _NB2_RAW_STIRLING_MIN && return digamma(y + r) - digamma(r) - y / r
    z = r + y
    # r*z can overflow even while both the size and the score are finite.
    return log1p(y / r) - (y / r) * ((z - 0.5) / z) + _nb2_raw_tail_d(z) - _nb2_raw_tail_d(r)
end

# Same starts as the structured NB2 routes; the aux carries the stable
# A(y, r) − log y! instead of `loggamma(y + r) − loggamma(r) − log y!`.
function _ordinary_laplace_nb2_setup(y, Xμ)
    _, θβ0, θσ0 = _nb2_laplace_setup(y, Xμ)
    yv = Float64.(round.(Int, y))
    function aux_from(logσ)
        # drmTMB uses α = σ² + 1e-300. Above logσ = -300 the addition
        # rounds away, so retain the direct size calculation there.
        r, chain = if logσ < -300
            σ² = exp(2 * logσ)
            α = σ² + 1e-300
            (inv(α), σ² / α)
        else
            (exp(-2 * logσ), 1.0)
        end
        lconst = [_nb2_raw_lgamma_ratio(yv[i], r) - _logfactorial(round(Int, yv[i]))
                  for i in eachindex(yv)]
        return (y = yv, size = r, lconst = lconst, chain = chain)
    end
    return aux_from, θβ0, θσ0
end

# #1770: the log mean is used as supplied, with no ±30 clip (as drmTMB's
# `drm_count_kernels.h` scores it), so the value and its derivatives describe the same
# function at every η. The terms are formed on the log scale so they stay finite there:
# with x = η − log r, p = μ/(r + μ) = logistic(x), q = r/(r + μ) = logistic(−x) and
# L = log1p(μ/r) = log(1 + eˣ).
@inline function _nb2_raw_pql(η, r)
    x = η - log(r)
    e = exp(-abs(x))
    hi = 1 / (1 + e); lo = e / (1 + e)
    return x >= 0 ? (hi, lo, x + log1p(e)) : (lo, hi, log1p(e))
end

function _laplace_value(::Val{:nb2_raw}, aux, i, η)
    y = aux.y[i]; r = aux.size
    _, _, L = _nb2_raw_pql(η, r)
    return -(aux.lconst[i] + y * η - (y + r) * L)
end

function _laplace_d12(::Val{:nb2_raw}, aux, i, η)
    y = aux.y[i]; r = aux.size
    p, q, _ = _nb2_raw_pql(η, r)
    return r * p - y * q, (y + r) * p * q
end

function _laplace_v123_nuisance(::Val{:nb2_raw}, aux, i, η)
    y = aux.y[i]; r = aux.size
    p, q, L = _nb2_raw_pql(η, r)
    v = -(aux.lconst[i] + y * η - (y + r) * L)
    d1 = r * p - y * q                               # r(μ − y)/(r + μ)
    d2 = (y + r) * p * q
    d3 = d2 * (q - p)
    # ψ = log σ, ∂r/∂ψ = −2r σ²/α. Apply the same factor to both mixed derivatives.
    dlogp_dr = _nb2_raw_digamma_ratio(y, r) - L + (y / r + 1) * p
    nv = 2 * aux.chain * r * dlogp_dr
    nd1 = -2 * aux.chain * p * d1
    nd2 = -2 * aux.chain * p * q * (p * (y + 2r) - q * y)
    return v, d1, d2, d3, nv, nd1, nd2
end

_laplace_mean(::Val{:nb2_raw}, η) = exp(η)
_laplace_obs(::Val{:nb2_raw}, aux, i) = aux.y[i]

function _ordinary_laplace_check_response(::NegBinomial2, y)
    all(yi -> yi ≥ 0 && isinteger(yi), y) ||
        error("NegBinomial2() requires non-negative integer counts as the response")
end
_ordinary_laplace_check_response(::Gamma, y) =
    all(>(0), y) || error("Gamma() requires a strictly positive response")
_ordinary_laplace_check_response(::Beta, y) =
    all(yi -> 0 < yi < 1, y) || error("Beta() requires a response strictly inside (0, 1)")

# Below this fitted log σ (σ ≈ 3e-4) the scale route re-fits from log σ = −1.
const _ORDINARY_LAPLACE_PLATEAU_LOGSIGMA = -8.0

function _fit_scale_ordinary_laplace(fam, y, Xμ, gidx, G, nmμ, nmσ, grp, g_tol;
                                     se::Bool = true, offset = nothing)
    _ordinary_laplace_check_response(fam, y)
    n = length(y); pμ = size(Xμ, 2)
    Q = _ordinary_laplace_Q(G)
    kind, aux_from, θβ0, θσ0 = _ordinary_laplace_scale_setup(fam, y, Xμ)
    fg = (θ, b0, grad) -> _phylo_mean_laplace_nuisance_fg(
        kind, aux_from, n, Xμ, gidx, Q, 0.0, θ; grad = grad, b0 = b0, raw_scales = true,
        newton_tol = _ORDINARY_LAPLACE_NEWTON_TOL, offset = offset)   # #938
    θ0 = vcat(_offset_start(θβ0, Xμ, offset), θσ0, log(0.4))
    ctx = "ordinary Laplace $(nameof(typeof(fam))) (1 | $grp)"
    # Both stages run with se = false: the covariance is computed once, below,
    # for the fit the guard keeps. A discarded plateau fit's Hessian is singular
    # in log σ and would print false warnings on a well-conditioned result.
    θ̂, nllhat, conv, _, nll, grad! = _ordinary_laplace_optimize(
        fg, θ0, n, G, g_tol; se = false, context = ctx)
    # Plateau guard. With the scale unclamped, one large LBFGS step can carry
    # log σ from the start to −20 or below, where the objective is flat (NB2:
    # the Poisson limit, ∂nll/∂log σ ~ 1e-14). The optimiser never returns and
    # the gradient rule reports convergence at a worse point (a review NB2
    # cell: logLik 0.81 below native drmTMB). Only then, re-fit from an
    # interior start and keep the lower objective; every other fit is untouched.
    if θ̂[pμ+1] < _ORDINARY_LAPLACE_PLATEAU_LOGSIGMA
        θ1 = copy(θ0); θ1[pμ+1] = -1.0
        alt = _ordinary_laplace_optimize(fg, θ1, n, G, g_tol; se = false, context = ctx)
        if alt[2] < nllhat
            θ̂, nllhat, conv, _, nll, grad! = alt
        end
    end
    V = _ordinary_laplace_vcov(nll, θ̂, n; se = se, context = ctx, grad! = grad!)
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+1), :resd => (pμ+2):(pμ+2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)]]
    auxhat = aux_from(θ̂[pμ+1])
    offv = offset === nothing ? zeros(n) : offset         # #938: offset at coefficient 1
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ]) + offv[i]) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, auxhat, i) for i in 1:n])
    scales = Dict(:sigma => fill(exp(θ̂[pμ+1]), n))
    _record_ordinary_laplace_modes!(scales, fg, θ̂, G, gidx)   # modes for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, conv, means, obs, scales)
    return _withnll(fit, nll, grad!)
end

# ---- Student-t: ordinary `(1 | g)` on the mean by the TMB Laplace ----------------
# `drm(bf(y ~ x + (1 | g), sigma ~ ..., nu ~ ...), Student(); marginal = :Laplace)`
# (#714). The Student route has no sparse-Laplace kernel, so this fits the same
# TMB objective as the structured routes with its own per-group scalar inner
# problem. For group g with b = b_g,
#
#   J_g(b) = Σ_{i ∈ g} −log f(yᵢ | η0ᵢ + b) + ½ b²/σ_b²,
#   −log L(θ) ≈ Σ_g [ J_g(b̂_g) + log σ_b + ½ log J_g″(b̂_g) ],
#
# the (2π) constants cancelling. The Student data term is not log-concave, so the
# inner Newton falls back to the always-positive expected information for its
# direction when J″ ≤ 0, with a step-halving line search; the Laplace term uses
# the OBSERVED J″ and the evaluation fails closed (1e18) if it is not positive at
# the mode. Derivatives are ForwardDiff: the Float64 mode is lifted into dual
# arithmetic by two Newton steps (implicit-function theorem), which also makes
# the Hessian behind the Wald covariance exact. θ = [βμ; βσ; βν; log σ_b].
# d/dμ of −log f at t = (y − μ)/σ, r = 1/ν (overflow-free, as `_student_logpdf_std`):
#   −(1 + r) t / (σ (1 + r t²)),   (1 + r)(1 − r t²) / (σ² (1 + r t²)²).
function _student_obs_terms(yi, μ, lσ, ην)
    σ = exp(lσ); t = (yi - μ) / σ
    r = ην > 0 ? exp(-ην) / (1 + 2 * exp(-ην)) : 1 / (2 + exp(ην))
    d = 1 + r * t^2
    val = lσ - _student_logpdf_std(t, ην)
    g1 = -(1 + r) * t / (σ * d)
    w = (1 + r) * (1 - r * t^2) / (σ^2 * d^2)
    wE = (1 + r) / ((1 + 3r) * σ^2)
    return val, g1, w, wE
end

function _fit_student_ordinary_laplace(fam::Student, y, Xμ, Xσ, Xν, gidx, G, nmμ, nmσ, nmν,
                                       grp, g_tol; se::Bool = true, offset = nothing)
    n = length(y); pμ, pσ, pν = size(Xμ, 2), size(Xσ, 2), size(Xν, 2)
    k = pμ + pσ + pν
    yv = Float64.(y)
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    # (J, J′, J″) of one group at b; `expected` swaps the observed curvature for
    # the expected information (mode search only, never the Laplace term).
    function group_terms(b, mem, η0, ησ, ην, invg; expected::Bool = false)
        T = promote_type(typeof(b), eltype(η0), eltype(ησ), eltype(ην), typeof(invg))
        J = zero(T); gr = zero(T); H = zero(T)
        @inbounds for i in mem
            v, g1, w, wE = _student_obs_terms(yv[i], η0[i] + b, ησ[i], ην[i])
            J += v; gr += g1; H += expected ? wE : w
        end
        return J + invg * b^2 / 2, gr + invg * b, H + invg
    end
    function group_mode(mem, η0, ησ, ην, invg, b0; maxiter::Int = 100, tol::Real = 1e-13)
        b = b0
        for _ in 1:maxiter
            J0, gr, H = group_terms(b, mem, η0, ησ, ην, invg)
            H > 0 || (H = last(group_terms(b, mem, η0, ησ, ην, invg; expected = true)))
            step = gr / H
            # Converged on a tiny Newton step or a gradient at the roundoff floor of
            # a sum of O(1) terms (the objective itself can no longer resolve it).
            (abs(step) <= tol * (1 + abs(b)) || abs(gr) <= 1e-12 * (1 + length(mem))) &&
                return b, true
            α = 1.0; accepted = false
            while α >= 1e-10
                trial = b - α * step
                # A decrease smaller than the roundoff of J (~1e-15 relative) is accepted.
                if first(group_terms(trial, mem, η0, ησ, ην, invg)) <= J0 + 1e-13 * (1 + abs(J0))
                    b = trial; accepted = true; break
                end
                α /= 2
            end
            accepted || return b, abs(gr) <= 1e-8 * (1 + length(mem))
        end
        return b, false
    end
    last_b = zeros(G)
    function nll(θ)
        T = eltype(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; βν = θ[pμ+pσ+1:k]; lsg = θ[k+1]
        abs(_student_fval(lsg)) > 30 && return T(1e18)
        η0 = _eta_with_offset(Xμ, βμ, offset); ησ = Xσ * βσ; ην = Xν * βν
        invg = exp(-2lsg)
        isfinite(_student_fval(invg)) || return T(1e18)
        η0f = _student_fval.(η0); ησf = _student_fval.(ησ); ηνf = _student_fval.(ην)
        invgf = _student_fval(invg)
        total = zero(T)
        @inbounds for g in 1:G
            mem = members[g]
            b̂, ok = group_mode(mem, η0f, ησf, ηνf, invgf, last_b[g])
            ok || ((b̂, ok) = group_mode(mem, η0f, ησf, ηνf, invgf, 0.0))
            ok || return T(1e18)
            T === Float64 && (last_b[g] = b̂)
            b = convert(T, b̂)
            for _ in 1:2                          # lift b̂ to b̂(θ) in dual arithmetic
                _, gr, H = group_terms(b, mem, η0, ησ, ην, invg)
                _student_fval(H) > 0 || return T(1e18)
                b = b - gr / H
            end
            J, _, H = group_terms(b, mem, η0, ησ, ην, invg)
            _student_fval(H) > 0 || return T(1e18)   # observed curvature must be positive at the mode
            total += J + lsg + log(H) / 2
        end
        return total
    end
    yc = offset === nothing ? yv : yv .- offset       # #938: start on the offset-free response
    βμ0 = Xμ \ yc
    θ0 = zeros(k + 1)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(yc - Xμ * βμ0) + eps())
    θ0[pμ+pσ+1] = log(10.0)
    θ0[k+1] = log(0.5)
    opts = Optim.Options(g_tol = g_tol, iterations = 1000)
    function run_from(start)
        res = Optim.optimize(nll, start, Optim.LBFGS(), opts; autodiff = :forward)
        # Restart from θ̂ while a run stops early (the fail-closed 1e18 region can end a
        # line search); same discipline as the crossed Student route. `nll` is
        # re-evaluated at each minimizer because Optim's `minimum` can report a rejected probe.
        for _ in 1:8
            Optim.converged(res) && break
            res2 = Optim.optimize(nll, Optim.minimizer(res), Optim.LBFGS(), opts; autodiff = :forward)
            nll(Optim.minimizer(res2)) < nll(Optim.minimizer(res)) || break
            res = res2
        end
        return res
    end
    res = run_from(θ0)
    # #937: as on the default route, one second start (ν = 4, σ_b at half the residual SD)
    # when ν ran off to the Gaussian limit or the run did not converge; keep the better one.
    iν = (pμ+pσ+1):k
    if _student_nu_runoff(2 .+ exp.(Xν * Optim.minimizer(res)[iν])) || !Optim.converged(res)
        θ1 = copy(θ0); θ1[iν] = _student_nu_second_start(Xν); θ1[k+1] = θ0[pμ+1] - log(2.0)
        fill!(last_b, 0.0)
        res2 = try
            run_from(θ1)
        catch err
            err isa Union{ErrorException,AssertionError} || rethrow()
            nothing
        end
        cold_nll(θ) = (fill!(last_b, 0.0); nll(θ))
        res2 === nothing || (res = _better_restart(cold_nll, res, res2))
        fill!(last_b, 0.0)
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    gfinal = ForwardDiff.gradient(nll, θ̂)
    converged = nllhat < 1e17 && all(isfinite, gfinal) &&
                (Optim.converged(res) || _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol))
    V = se ? _vcov_from_hessian(ForwardDiff.hessian(nll, θ̂);
                                context = "ordinary Laplace Student (1 | $grp)") :
             fill(NaN, k + 1, k + 1)
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):k, :resd => (k+1):(k+1)]
    names = [:mu => nmμ, :sigma => nmσ, :nu => nmν, :resd => [String(grp)]]
    means = Dict(:mu => _eta_with_offset(Xμ, θ̂[1:pμ], offset)); obs = Dict(:mu => yv)       # population μ (b = 0)
    ην_hat = Float64.(Xν * θ̂[(pμ+pσ+1):k])
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
                  :nu => _student_nu_response.(ην_hat),
                  :eta_nu => ην_hat)
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales), nll),
        Optim.iterations(res))
end
