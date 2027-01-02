# gaussian_bivariate_sigma_re.jl -- bivariate Gaussian with an ORDINARY correlated random
# intercept pair `(1 | p | g)` on sigma1 and sigma2 (drmTMB's `biv_gaussian()` with
# `sigma1 = ~ 1 + (1 | p | g)`, `sigma2 = ~ 1 + (1 | p | g)`), estimated by the Laplace
# approximation like drmTMB (TMB).
#
# Model.  Row i of group g:  (y1, y2)_i ~ N((X1 b1, X2 b2)_i, S_i),  S_i = [s1^2, rho s1 s2; rho s1 s2, s2^2],
#   log s1_i = Xs1_i c1 + u_g1,   log s2_i = Xs2_i c2 + u_g2,   u_g = (u_g1, u_g2) ~ N(0, Sigma_g),
# with atanh(rho / RHO_GUARD) linear in its own design (the residual route's link). The random
# effects enter ADDITIVELY on the log-sigma scale and are correlated across the two scales
# (drmTMB: `log_sigma1 += random effect`). The means carry no random effect.
#
# Likelihood.  The density is not Gaussian in u, so the marginal is not closed-form. With
# u = L z, Sigma_g = L L', z ~ N(0, I) (the standardised form TMB uses), group g contributes
#   f_g(z) = sum_i -log phi2(y_i | u = L z) + z'z / 2,
#   -log marginal_g  =  f_g(z_hat) + (1/2) log det grad^2 f_g(z_hat)        (d = 2: the 2 pi terms cancel).
# z_hat is found by damped Newton. The outer objective is differentiated with ForwardDiff: the
# mode enters the dual numbers through a few Newton steps taken with dual-valued parameters
# from the converged Float64 mode (each step makes one more derivative order exact), so the
# gradient and the Hessian that give the standard errors are exact derivatives of this Laplace
# objective, not finite differences. Whitening (u = L z) keeps a boundary Sigma_g (L -> 0) finite.
#
# Units. As on the mean route, the fit is done on each response centred on its seed regression and
# divided by the root mean square of those residuals, so nothing depends on the units of the data:
# theta = t0 .+ dT .* z, where only the mean coefficients are scaled and log(s_k) moves into the
# log sigma_k coefficients. The group effects sit on the log scale and have no units.
#
# Conventions follow the sibling mean route (`gaussian_bivariate_re.jl`): the group covariance is the
# `:groupcov` block with entries `Sigma_g:L11/L21/L22`, `fit.ranef.Sigma_g` is Sigma_g, and the modes
# are in `ranef(fit)`. `fit.scales[:sigma1]`/`[:sigma2]` hold exp(Xs c), the part without the
# group effects (as `fit.means` holds X b only); the conditional scale of row i is
# `fit.scales[:sigma1][i] * exp(U[1, group_index[i]])` with `U = fit.ranef.effects[group]`.
# ML only: REML with a random effect on the scale is not implemented.

_sre_fv(x) = x isa ForwardDiff.Dual ? _sre_fv(ForwardDiff.value(x)) : x

# f_g(z), its gradient and Hessian in z for one group, in closed form (no nested AD). With
# a = (log s1 + u1, log s2 + u2), z1 = r1 e^-a1, z2 = r2 e^-a2, a row's -log phi2 is
#   log 2pi + a1 + a2 + log(om)/2 + (z1^2 - 2 rho z1 z2 + z2^2) / (2 om),   om = 1 - rho^2,
# with d/da1 = 1 - (z1^2 - rho z1 z2)/om, d/da2 = 1 - (z2^2 - rho z1 z2)/om,
# d2/da1^2 = (2 z1^2 - rho z1 z2)/om, d2/da2^2 = (2 z2^2 - rho z1 z2)/om, d2/da1da2 = -rho z1 z2/om.
# Then u = L z gives grad_z = L' grad_a + z and Hess_z = L' Hess_a L + I. Generic in the element type,
# so ForwardDiff passes straight through it.
function _sre_fgh(z, L, rows, r1, r2, ls1, ls2, ρ, om)
    l11 = L[1, 1]; l21 = L[2, 1]; l22 = L[2, 2]
    u1 = l11 * z[1]
    u2 = l21 * z[1] + l22 * z[2]
    f = (z[1] * z[1] + z[2] * z[2]) / 2
    G1 = zero(f); G2 = zero(f); A11 = zero(f); A22 = zero(f); A12 = zero(f)
    @inbounds for i in rows
        a1 = ls1[i] + u1
        a2 = ls2[i] + u2
        z1 = r1[i] * exp(-a1)
        z2 = r2[i] * exp(-a2)
        c = ρ[i] * z1 * z2
        o = om[i]
        f += log(2π) + a1 + a2 + log(o) / 2 + (z1 * z1 - 2 * c + z2 * z2) / (2 * o)
        G1 += 1 - (z1 * z1 - c) / o
        G2 += 1 - (z2 * z2 - c) / o
        A11 += (2 * z1 * z1 - c) / o
        A22 += (2 * z2 * z2 - c) / o
        A12 -= c / o
    end
    g = [l11 * G1 + l21 * G2 + z[1], l22 * G2 + z[2]]
    # L' M L with M = [A11 A12; A12 A22], L lower triangular
    m11 = A11 * l11 + A12 * l21;  m12 = A12 * l22
    m21 = A12 * l11 + A22 * l21;  m22 = A22 * l22
    H = [l11 * m11 + l21 * m21 + 1  l11 * m12 + l21 * m22;
         l22 * m21                  l22 * m22 + 1]
    H[2, 1] = H[1, 2]
    return f, g, H
end

# Damped Newton for the group mode, Float64 only. Returns (z, converged). Stops when the Newton
# decrement g'H^-1 g / 2 (the predicted gain in f) is below 1e-13 of max(1, |f|): a gradient test
# alone cannot be met to 1e-10 when f is a few hundred (rounding in f). The derivative orders
# that the outer ForwardDiff passes need are made exact by the dual Newton steps afterwards.
function _sre_mode(fgh::F, z0::Vector{Float64}) where {F}
    z = copy(z0)
    fcur, g, H = fgh(z)
    for _ in 1:200
        λ = 0.0
        step = zeros(2)
        ok = false
        for _ in 1:60
            ch = cholesky(Symmetric(H + λ * I); check = false)
            if issuccess(ch)
                step = ch \ g
                ok = true
                break
            end
            λ = λ == 0.0 ? 1e-6 : 10λ
        end
        ok || return z, false
        scale = max(1.0, abs(fcur))
        dec = dot(g, step) / 2
        (dec <= 1e-13 * scale || norm(g, Inf) <= 1e-9 * scale) && return z, true
        t = 1.0
        accepted = false
        for _ in 1:60
            zn = z .- t .* step
            fn, gn, Hn = fgh(zn)
            if isfinite(fn) && fn <= fcur - 1e-4 * t * dot(g, step)
                z = zn; fcur = fn; g = gn; H = Hn; accepted = true
                break
            end
            t /= 2
        end
        accepted || return z, dec <= 1e-9 * scale
    end
    return z, false
end

# The three starts for the group covariance (group SD, group correlation). The likelihood in Sigma_g is
# flat and, on small or weakly informative data, has its best mode on the boundary of a group correlation
# of +-1. A start with a modest correlation can slide to Sigma_g = 0 instead, a worse local optimum; the
# strongly correlated starts reach the boundary mode. Not a global search.
const _BIV_SIGMA_RE_STARTS = ((0.2, 0.0), (0.1, 0.99), (0.1, -0.99))

# Optimise from every start and return the best result. `run(start)` optimises, `obj(x)` is the Float64
# objective. A start that stops with a numerical error, or on a point the objective refused, is
# skipped with one warning; the fit fails only when every start fails, and the error then carries
# each start's own message. Of two starts within `_BIV_RE_START_GAIN` a converged one is preferred.
function _biv_sigma_re_best_start(run, obj, starts = _BIV_SIGMA_RE_STARTS)
    best = nothing; vbest = Inf
    failed = Tuple{Int,Exception}[]
    for (k, st) in enumerate(starts)
        r = try
            run(st)
        catch err
            _biv_re_start_failure(err) || rethrow()
            push!(failed, (k, err))
            continue
        end
        v = obj(Optim.minimizer(r))
        if !(isfinite(v) && v < _BIV_RE_REJECT)
            push!(failed, (k, ArgumentError("ended where the likelihood could not be evaluated (objective $v)")))
            continue
        end
        better = best === nothing || v < vbest - _BIV_RE_START_GAIN ||
                 (v < vbest + _BIV_RE_START_GAIN && Optim.converged(r) && !Optim.converged(best))
        better && (best = r; vbest = v)
    end
    best === nothing && throw(ArgumentError(
        "drm: all $(length(starts)) starts of the bivariate sigma random-effect fit failed. " *
        join(("Start $k ($(starts[k][1]) / $(starts[k][2])): " * first(sprint(showerror, e), 200)
              for (k, e) in failed), " ")))
    # One warning per fit; bootstrap and profile refits run under `_without_boundary_warnings` and stay quiet.
    isempty(failed) || get(task_local_storage(), :drm_quiet_boundary, false) === true ||
        @warn "drm: $(length(failed)) of $(length(starts)) starts of the bivariate sigma " *
        "random-effect fit stopped with a numerical error ($(join(unique(nameof(typeof(e)) for (_, e) in failed), ", "))); " *
        "the fit is the best of the other starts."
    return best
end

function _fit_bivariate_sigma_re(f::BivariateDrmFormula, fam::Gaussian, data, fixed, spec;
                                 g_tol::Real, method::Symbol = :ML)
    method === :ML || throw(ArgumentError(
        "drm: `method = :$method` is not supported with a random effect on `sigma1`/`sigma2`; " *
        "use method = :ML (the default)."))
    tag, grp = spec
    d = _biv_residual_designs(f, fixed, data)
    all(d.obs1) && all(d.obs2) || throw(ArgumentError(
        "drm: the bivariate sigma random-effect route needs both responses observed on every row; " *
        "drop incomplete rows (the default `missing` policy does)."))
    y1, X1, nm1, y2, X2, nm2 = Vector{Float64}(d.y1), d.X1, d.nm1, Vector{Float64}(d.y2), d.X2, d.nm2
    Xs1, nms1, Xs2, nms2, Xr, nmr = d.Xs1, d.nms1, d.Xs2, d.nms2, d.Xr, d.nmr
    n, offs = d.n, d.offs
    p1, p2 = size(X1, 2), size(X2, 2)
    pβ = p1 + p2
    nfix = offs[end]
    rng(k) = (offs[k]+1):offs[k+1]
    gidx, G = _group_index(getproperty(data, grp); col = grp)
    G >= 2 || throw(ArgumentError("drm: grouping factor `$grp` needs at least 2 levels"))
    G == n && throw(ArgumentError(
        "drm: grouping factor `$grp` has only singleton groups. " *
        "At least one group must have repeated observations."))
    rows_of = [findall(==(k), gidx) for k in 1:G]

    # Internal units: theta = t0 .+ dT .* z (see the head of this file).
    β1 = X1 \ y1; β2 = X2 \ y2
    e1 = y1 - X1 * β1; e2 = y2 - X2 * β2
    _biv_re_refuse_exact(f.response1, y1, e1, spec)
    _biv_re_refuse_exact(f.response2, y2, e2, spec)
    s1, c1 = _biv_re_unit(e1, Xs1)
    s2, c2 = _biv_re_unit(e2, Xs2)
    lu1, lu2 = log(s1), log(s2)
    Y1 = e1 ./ s1; Y2 = e2 ./ s2
    dT = vcat(fill(s1, p1), fill(s2, p2), ones(nfix - pβ + 3))
    t0 = vcat(β1, β2, lu1 .* c1, lu2 .* c2, zeros(size(Xr, 2) + 3))
    jac = n * (lu1 + lu2)                       # -loglik(theta) = internal objective + jac

    # Laplace objective in internal units. Returns (value, modes), the modes being the Float64 z_hat per
    # group (`nothing` when a group failed; the value is then the rejection value). A rejected trial is
    # one large finite constant, as on the mean route: the line search asserts finite values.
    zstart = [zeros(2) for _ in 1:G]
    function nll_parts(z)
        # Declared local: the fitting function assigns some of these names too, and a closure
        # assignment to such a name would write to the shared variable (a race between threaded calls).
        local r1, r2, ls1, ls2, ηr, ρ, om, L, tot, zs
        T = eltype(z)
        reject = convert(T, _BIV_RE_REJECT)
        r1 = Y1 .- X1 * z[rng(1)]
        r2 = Y2 .- X2 * z[rng(2)]
        ls1 = Xs1 * z[rng(3)]
        ls2 = Xs2 * z[rng(4)]
        ηr = Xr * z[rng(5)]
        ρ = RHO_GUARD .* tanh.(ηr)
        om = 1 .- ρ .* ρ
        L = Matrix(lc_to_chol(z[(nfix+1):(nfix+3)], 2).L)
        r1v, r2v, ls1v, ls2v, ρv, omv, Lv = _sre_fv.(r1), _sre_fv.(r2), _sre_fv.(ls1), _sre_fv.(ls2),
                                            _sre_fv.(ρ), _sre_fv.(om), _sre_fv.(L)
        tot = zero(T)
        zs = Vector{Vector{Float64}}(undef, G)
        for (k, rows) in enumerate(rows_of)
            zh, ok = _sre_mode(b -> _sre_fgh(b, Lv, rows, r1v, r2v, ls1v, ls2v, ρv, omv), zstart[k])
            ok || return reject, nothing
            zs[k] = zh
            zT = Vector{T}(zh)
            if T !== Float64
                for _ in 1:3
                    _, gT, HT = _sre_fgh(zT, L, rows, r1, r2, ls1, ls2, ρ, om)
                    zT = zT .- HT \ gT
                end
            end
            fval, _, HT = _sre_fgh(zT, L, rows, r1, r2, ls1, ls2, ρ, om)
            ch = cholesky(Symmetric(Matrix(HT)); check = false)
            issuccess(ch) || return reject, nothing
            tot += fval + logdet(ch) / 2
        end
        return isfinite(tot) ? tot : reject, zs
    end
    function nll(z)
        v, zs = nll_parts(z)
        if zs !== nothing && eltype(z) === Float64
            for k in 1:G; zstart[k] = zs[k]; end      # warm start the next evaluation
        end
        return v
    end
    # The objective stored on the fit, on the reported coefficients. It never writes `zstart` (it starts
    # from the modes the optimisation left behind), so threaded profile calls share nothing mutable.
    function nll_full(θ)
        local v
        v, _ = nll_parts((θ .- t0) ./ dT)
        return v < _BIV_RE_REJECT ? v + jac : v
    end

    z0 = zeros(nfix + 3)
    z0[offs[3]+1] = _seed_ls(Y1, y1 ./ s1)
    z0[offs[4]+1] = _seed_ls(Y2, y2 ./ s2)
    res = _biv_sigma_re_best_start(z -> first(nll_parts(z))) do (sd0, cr0)
        zs0 = copy(z0)
        zs0[(nfix+1):(nfix+3)] .= cov_to_lc(Matrix(Symmetric(sd0^2 .* [1.0 cr0; cr0 1.0])))
        for k in 1:G; zstart[k] = zeros(2); end       # each start begins from the same modes
        Optim.optimize(nll, zs0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    end
    ẑ = Optim.minimizer(res)
    Vz = _vcov_from_hessian(ForwardDiff.hessian(nll, ẑ);
                            context = "bivariate Gaussian sigma random-effect (Laplace)")
    θ̂ = t0 .+ dT .* ẑ
    V = _derived_vcov(v -> v .* (dT * dT'), Vz, 1:length(ẑ))
    vz, zs = nll_parts(ẑ)
    ll = -nll_full(θ̂)
    # `theta -> z` rounds: never report the rejection value as a log-likelihood (as on the mean route).
    ll > -_BIV_RE_REJECT || (ll = -(vz + jac))

    L = Matrix(lc_to_chol(θ̂[(nfix+1):(nfix+3)], 2).L)
    U = hcat((L * zg for zg in zs)...)
    blocks = [:mu1 => rng(1), :mu2 => rng(2), :sigma1 => rng(3), :sigma2 => rng(4),
              :rho12 => rng(5), _BIV_RE_GROUP_BLOCK => (nfix+1):(nfix+3)]
    names = [:mu1 => nm1, :mu2 => nm2, :sigma1 => nms1, :sigma2 => nms2, :rho12 => nmr,
             _BIV_RE_GROUP_BLOCK => _biv_re_group_names()]
    means = Dict(:mu1 => X1 * θ̂[rng(1)], :mu2 => X2 * θ̂[rng(2)])
    obs = Dict(:mu1 => y1, :mu2 => y2)
    scales = Dict(:sigma1 => exp.(Xs1 * θ̂[rng(3)]), :sigma2 => exp.(Xs2 * θ̂[rng(4)]),
                  :rho12 => RHO_GUARD .* tanh.(Xr * θ̂[rng(5)]))
    fit = DrmFit(fam, blocks, names, θ̂, V, ll, n, Optim.converged(res), means, obs, scales)
    # `internal`: the change of units, read by `convergence_status` (see `_fit_relative_gradient`).
    re = (; effects = Dict(Symbol(grp) => U), Sigma_g = L * L', axes = (:sigma1, :sigma2),
          kind = :ordinary_sigma, tag = tag, group = grp, group_index = gidx,
          internal = (shift = t0, scale = dT, constant = jac))
    return _withiterations(_withranef(_withformula(_withnll(fit, nll_full), f), re), Optim.iterations(res))
end

# `simulate(fit; data)` and the parametric bootstrap: per group a fresh u_g ~ N(0, Sigma_g) shifts
# log sigma1 and log sigma2 of every row of the group, then the bivariate residual pair is drawn.
# Same refusals as the mean route: the table must be the fitted one, row for row.
_is_biv_sigma_re_fit(fit) =
    fit.formula isa BivariateDrmFormula && fit.ranef isa NamedTuple &&
    get(fit.ranef, :kind, nothing) === :ordinary_sigma && haskey(fit.ranef, :Sigma_g)

function _biv_sigma_re_simulator(fit::DrmFit, data)
    gidx, G, Lg = _biv_re_redraw(fit, data)
    mu1, mu2 = fit.means[:mu1], fit.means[:mu2]
    σ1, σ2, ρ = fit.scales[:sigma1], fit.scales[:sigma2], fit.scales[:rho12]
    n = length(mu1)
    return function (rng)
        u = Lg * randn(rng, 2, G)
        z1 = randn(rng, n); z2 = randn(rng, n)
        return Dict(:mu1 => mu1 .+ σ1 .* exp.(u[1, gidx]) .* z1,
                    :mu2 => mu2 .+ σ2 .* exp.(u[2, gidx]) .* (ρ .* z1 .+ sqrt.(1 .- ρ .^ 2) .* z2))
    end
end
