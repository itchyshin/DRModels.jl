# Timing baseline for the present Gaussian ML and REML fits (explicit L-BFGS or automatic selection).
#
#   julia --project=. bench/aireml_baseline.jl [--solver=lbfgs|auto] [--method=REML|ML]
#         [--route=R --size=N --pmean=2|10] [--smoke] [--shared]
#
# Routes: phylo (size = tips), relmat (size = levels), ranef (size = groups), q2 (size = tips).
# pmean = number of mean coefficients in total (2 or 10, 4 or 10 for q2).
# The 10-coefficient case is run at the middle size only. p_fixed in the CSV is pmean.
# Output: bench/out/aireml/cell_<solver>_<method>_<route>_<size>_p<pmean>.csv (one row per seed;
# minimum over 3 repeats) and raw_<...>.csv (every repeat, flushed as made).
# --shared writes shared_ranef.csv and shared_ranef_estimates.toml only.
#
# total_seconds is a `drm(...; method)` call. For solver = lbfgs, optimiser_seconds (the search)
# and se_seconds are timed on a REPLICA of the fitter's optimiser block and SE block, built here
# from the package internals (src/ is not edited). The replica's theta and vcov are compared with
# the drm() fit (`CHECK` lines); if they do not match, the split is written as NA.
# The replica runs separately. Its times need not add up to the whole fit.
# For q2 the search is the two `fit_coevolution_q2_*` calls and SE is the finite-difference
# Hessian of `fit.nll`.
#
# How evaluations are counted (search only, all starts and restarts, SE step excluded):
#   objective_evals = calls that ask for the likelihood value alone;
#   gradient_evals  = calls that ask for a gradient (which also returns or repeats the value).
#   phylo : counted in the `fg!` closure; one gradient = one exact value-and-score call.
#   relmat, ranef : counting wrapper round the objective; a ForwardDiff Dual call is one gradient
#           (one pass, since there are at most 12 parameters), a Float64 call is one value.
#   q2    : counted in an extra untimed run that wraps the likelihood (`_q2_reml_ll` for REML,
#           `coevo_marginal_cov` for ML); calls made from inside the finite-difference gradient
#           are not values: gradient_evals = those calls / (2 * number of outer parameters).
# outer_iterations for ranef is that of the kept LBFGS run only; other routes sum all runs.
# For automatic selection, report only measured whole-fit time. Neither
# subtracting a separate SE computation nor timing the L-BFGS replica
# measures the search of an eigendecomposition or AI-REML fit.

using DRModels
using LinearAlgebra, Random, Statistics, SparseArrays, Printf
# Take Optim from DRModels: the test project, which also includes this file, does not list it.
using DRModels.Optim, ForwardDiff
const D = DRModels

include("aireml_parity.jl")

const SIZES = (phylo = [64, 512, 4096], relmat = [50, 200, 500],
               ranef = [50, 500, 5000], q2 = [32, 128, 512])
const SEEDS = (1, 2, 3)
const NREP = 3
const NPER = 4
const HEADER = "route,q,n_groups,n_obs,p_fixed,solver,method,rep,outer_iterations,objective_evals,gradient_evals,optimiser_seconds,se_seconds,total_seconds,reml_loglik,converged,fallback_used,git_sha,julia_version,blas_threads,host,finished,fastest_repeat"

opt(name, default) = begin
    for a in ARGS
        startswith(a, "--$name=") && return String(split(a, "=", limit = 2)[2])
    end
    default
end
const SOLVER = opt("solver", "lbfgs")
const METHOD = Symbol(opt("method", "REML"))
const REML = METHOD === :REML
const NV = Ref(0)
const NG = Ref(0)
counted(f) = θ -> (eltype(θ) <: ForwardDiff.Dual ? (NG[] += 1) : (NV[] += 1); f(θ))
const OUTDIR = opt("out", joinpath(@__DIR__, "out", "aireml"))
const GIT_SHA = get(ENV, "GIT_SHA") do
    try readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`) catch; "NA" end
end
const ALGORITHM = Symbol(SOLVER)
# These two univariate routes pass no keyword for L-BFGS; `measure_fit` asks for that engine.
# The sparse phylo fitter is selected by the default keyword only.
default_route_kw() = ALGORITHM === :lbfgs ? NamedTuple() : (algorithm = ALGORITHM,)

timed(f) = (GC.gc(); t = time_ns(); v = f(); ((time_ns() - t) / 1e9, v))
maxdiff(a, b) = size(a) != size(b) || !all(isfinite, a) || !all(isfinite, b) ? Inf :
    maximum(abs(x - y) for (x, y) in zip(a, b))
scaleof(a) = max(1.0, maximum((isfinite(x) ? abs(x) : 0.0) for x in a))

# Extra mean predictors for the 10-coefficient cases (true coefficient 0.2 each).
extras(rng, n, k) = NamedTuple{ntuple(i -> Symbol(:z, i), k)}(ntuple(_ -> randn(rng, n), k))
design(x, z) = hcat(ones(length(x)), x, values(z)...)
zsum(z, i) = isempty(z) ? 0.0 : 0.2 * sum(v[i] for v in values(z))

# ── phylo(1 | species), sparse route ─────────────────────────────────────────
function make_phylo(p, seed, pmean)
    rng = MersenneTwister(1000 + seed)
    phy = D.random_balanced_tree(p)
    Q, leaf_pos, _ = D.augmented_tree_precision(phy)
    u = cholesky(Symmetric(sparse(Q))).UP \ randn(rng, size(Q, 1))
    height = 0.1 * ceil(log2(p))
    species = repeat(1:p, inner = NPER)
    x = randn(rng, length(species))
    z = extras(rng, length(x), pmean - 2)
    y = [0.3 + 0.5x[i] + zsum(z, i) + 0.7 * u[leaf_pos[species[i]]] / sqrt(height) + 0.5randn(rng) for i in eachindex(x)]
    dat = merge((; y, x, species = [phy.leaf_names[k] for k in species]), z)
    f = pmean == 2 ? @formula(y ~ x + phylo(1 | species)) :
        @formula(y ~ x + z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8 + phylo(1 | species))
    form = bf(f, @formula(sigma ~ 1))
    fit = () -> drm(form, Gaussian(); data = dat, tree = phy, method = METHOD, default_route_kw()...)
    return (; fit, n = length(y), p_fixed = pmean, q = 1, dat, phy, X = design(x, z))
end

function replica_phylo(c)
    phy, _ = D._phylo_mean_correlation_tree(c.phy)
    gidx = D._phylo_mean_leaf_index(phy, c.dat.species)
    y, X = c.dat.y, c.X
    prob = D.make_loc_problem(phy, y, X; species = gidx)
    s0 = std(y - X * (X \ y)) + eps()
    starts = [[log(s0 + eps()), log(s0 / 2 + eps())],
              [log(s0 / sqrt(2) + eps()), log(s0 / sqrt(2) + eps())],
              [log(s0 / 2 + eps()), log(s0 + eps())]]
    pμ = size(X, 2)
    function vg(v)    # value, gradient, solve-ok
        REML && return D._loconly_reml_fg(prob, v[1], v[2])
        val, grad, β, _ = D._loconly_profile_fg(prob, v[1], v[2])
        return val, grad, β !== nothing
    end
    function fg!(F, G, v)
        if G === nothing
            F === nothing && return nothing
            NV[] += 1
            return REML ? D._loconly_reml_nll(prob, v[1], v[2]) : vg(v)[1]
        end
        NG[] += 1
        val, grad, _ = vg(v)
        copyto!(G, grad)
        return F === nothing ? nothing : val
    end
    NV[] = 0; NG[] = 0
    t_opt, o = timed() do
        ls = Optim.LBFGS(; linesearch = Optim.LineSearches.BackTracking(; order = 3))
        opts = Optim.Options(; g_tol = 1e-8, iterations = 500, f_reltol = 1e-9)
        od = Optim.NLSolversBase.only_fg!(fg!)
        best, bv, it = nothing, Inf, 0
        for s in starts
            res = Optim.optimize(od, s, ls, opts)
            val = D._objective_at_minimizer_fg(fg!, res)
            it += Optim.iterations(res)
            isfinite(val) && val < bv && ((best, bv) = (res, val))
        end
        (; v = Optim.minimizer(best), it)
    end
    v̂ = o.v
    β̂, _, chM = D._loconly_profile_beta(prob, v̂[1], v̂[2])
    θ̂ = vcat(β̂, v̂)
    nf, ng = NV[], NG[]
    t_se, V = timed() do
        σ² = exp(2θ̂[pμ+1])
        VX = D.Vinv_mul(prob, chM, σ², prob.X)
        V = zeros(length(θ̂), length(θ̂))
        V[1:pμ, 1:pμ] .= inv(Symmetric((prob.X' * VX + VX' * prob.X) ./ 2))
        vhat = [θ̂[pμ+1], θ̂[pμ+2]]
        ok = Ref(true)
        gv! = function (g, v)
            _, gr, flag = vg(v)
            flag || (ok[] = false)
            g .= gr
            return g
        end
        Hg = D._finite_hessian_from_gradient(gv!, vhat; require_pd = false,
                                             context = "bench phylo")
        H = ok[] && all(isfinite, Hg) && isposdef(Symmetric(Hg)) ? Hg :
            D._finite_hessian(v -> REML ? D._loconly_reml_nll(prob, v[1], v[2]) : vg(v)[1], vhat;
                              h = D._fd_hessian_step(length(y)))
        Vvv = D._vcov_from_fd_hessian(H; context = "bench phylo")
        Gβ = zeros(pμ, 2)
        if any(isfinite, Vvv)
            Gj = D._loconly_beta_jacobian(prob, vhat)
            Gj === nothing || (Gβ = Gj)
        end
        Vβ = V[1:pμ, 1:pμ]
        D._derived_vcov(w -> D._joint_vcov(Vβ, Gβ, w), Vvv, (pμ+1):(pμ+2))
    end
    return (; t_opt, t_se, θ̂, V, it = o.it, nf, ng)
end

# ── relmat(1 | id), dense route ──────────────────────────────────────────────
function make_relmat(G, seed, pmean)
    rng = MersenneTwister(2000 + seed)
    A = randn(rng, G, G)
    S = A * A' ./ G + 0.5I
    d = sqrt.(diag(S))
    K = Matrix(Symmetric(S ./ (d * d')))
    u = 0.7 .* (cholesky(Symmetric(K)).L * randn(rng, G))
    id = repeat(1:G, inner = NPER)
    x = randn(rng, length(id))
    z = extras(rng, length(id), pmean - 2)
    y = [0.3 + 0.5x[i] + zsum(z, i) + u[id[i]] + 0.5randn(rng) for i in eachindex(x)]
    dat = merge((; y, x, id), z)
    f = pmean == 2 ? @formula(y ~ x + relmat(1 | id)) :
        @formula(y ~ x + z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8 + relmat(1 | id))
    form = bf(f, @formula(sigma ~ 1))
    fit = () -> drm(form, Gaussian(); data = dat, K = K, method = METHOD, algorithm = ALGORITHM)
    return (; fit, n = length(y), p_fixed = pmean, q = 1, dat, K, G, X = design(x, z))
end

# Copy of the `nll` / `nll_reml` closures of `_fit_structured_gaussian` (pσ = 1).
function relmat_objective(y, Xμ, Xσ, gidx, G, K)
    n = length(y); pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    Kfac = D._checked_relmat_chol(K, :id)
    Kinv = inv(Kfac); logdetK = logdet(Kfac)
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; lσs = θ[pμ+pσ+1]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        σs² = exp(2 * lσs)
        T = eltype(θ)
        S = zeros(T, G); C = zeros(T, G); rv = zeros(T, n)
        cnt = zeros(Int, G); last = zeros(Int, G)
        logdetD = zero(T)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i]); r = y[i] - ημ[i]; k = gidx[i]
            rv[i] = r
            S[k] += invD; C[k] += r * invD; logdetD += 2 * ησ[i]
            cnt[k] += 1; last[k] = i
        end
        P = Kinv ./ σs²
        M = P + Diagonal(S)
        Mfac = cholesky(Symmetric(M); check = false)
        issuccess(Mfac) || return convert(eltype(θ), 1e18)
        rbar = [s > 0 ? c / s : zero(T) for (c, s) in zip(C, S)]
        @inbounds for k in 1:G
            (cnt[k] == 1 && S[k] > 0) && (rbar[k] = rv[last[k]])
        end
        SSW = zero(T)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i]); k = gidx[i]
            dev = rv[i] - rbar[k]
            SSW += invD * dev^2
        end
        MinvC = Mfac \ C
        quad = SSW + dot(rbar, P * MinvC)
        logdetV = logdetD + G * log(σs²) + logdetK + logdet(Mfac)
        return 0.5 * (logdetV + quad) + 0.5 * n * log(2π)
    end
    Zs = D._structured_Z(gidx, G) * D._psd_factor(K)
    function nll_reml(θ)
        val = nll(θ)
        σs = exp(θ[pμ+pσ+1])
        sdinv = exp.(-(Xσ * θ[pμ+1:pμ+pσ]))
        return D._reml_add_restriction(val, D._reml_xtvinvx_qr(σs .* Zs, sdinv, Xμ), pμ)
    end
    return REML ? nll_reml : nll
end

function replica_relmat(c)
    y, X = c.dat.y, c.X
    obj = relmat_objective(y, X, ones(length(y), 1), c.dat.id, c.G, c.K)
    βμ0 = X \ y; res0 = y - X * βμ0
    θ0 = vcat(βμ0, log(std(res0) + eps()), log(std(res0) / 2 + eps()))
    cobj = counted(obj); NV[] = 0; NG[] = 0
    t_opt, res = timed(() -> Optim.optimize(cobj, θ0, Optim.LBFGS(), Optim.Options(g_tol = 1e-8);
                                            autodiff = :forward))
    θ̂ = Optim.minimizer(res)
    nf, ng = NV[], NG[]
    t_se, V = timed() do
        H = ForwardDiff.hessian(obj, θ̂)
        ForwardDiff.gradient(obj, θ̂)
        D._vcov_from_hessian(H)
    end
    return (; t_opt, t_se, θ̂, V, it = Optim.iterations(res), nf, ng)
end

# ── ordinary (1 | g), Woodbury route ─────────────────────────────────────────
function make_ranef(G, seed, pmean)
    rng = MersenneTwister(3000 + seed)
    u = 0.7 .* randn(rng, G)
    g = repeat(1:G, inner = NPER)
    x = randn(rng, length(g))
    z = extras(rng, length(g), pmean - 2)
    y = [0.3 + 0.5x[i] + zsum(z, i) + u[g[i]] + 0.5randn(rng) for i in eachindex(x)]
    dat = merge((; y, x, g), z)
    f = pmean == 2 ? @formula(y ~ x + (1 | g)) :
        @formula(y ~ x + z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8 + (1 | g))
    form = bf(f, @formula(sigma ~ 1))
    fit = () -> drm(form, Gaussian(); data = dat, method = METHOD, default_route_kw()...)
    return (; fit, n = length(y), p_fixed = pmean, q = 1, dat, G, X = design(x, z))
end

# Copy of the `nll_ml` / `nll_reml` closures of `_fit_ranef_gaussian` (no weights, no priors).
function ranef_objective(y, Xμ, Xσ, gidx, G, w)
    n = length(y); pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    const_2pi = 0.5 * n * log(2π); const_pμ = 0.5 * pμ * log(2π)
    function nll_ml(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; lσb = θ[pμ+pσ+1]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        σb² = exp(2lσb)
        T = eltype(θ)
        S = zeros(T, G); C = zeros(T, G)
        rv = Vector{T}(undef, n); invDv = Vector{T}(undef, n)
        logdetD = zero(T)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i])
            r = y[i] - ημ[i]
            rv[i] = r; invDv[i] = invD
            k = gidx[i]; wi = w[i]
            S[k] += wi * wi * invD
            C[k] += wi * r * invD
            logdetD += 2 * ησ[i]
        end
        logdetCap = zero(T)
        @inbounds for k in 1:G
            logdetCap += log(1 + σb² * S[k])
        end
        quad = D._re_quad_stable(rv, invDv, w, gidx, fill(1 / σb², G), S, C)
        return 0.5 * (logdetD + logdetCap + quad) + const_2pi
    end
    function nll_reml(θ)
        βσ = θ[pμ+1:pμ+pσ]; σb² = exp(2 * θ[pμ+pσ+1])
        ησ = Xσ * βσ
        T = eltype(θ)
        S = zeros(T, G); invDv = Vector{T}(undef, n)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i]); invDv[i] = invD
            S[gidx[i]] += w[i] * w[i] * invD
        end
        XtVinvX = D._re_xtvinvx_stable(Xμ, invDv, w, gidx, fill(1 / σb², G), S)
        v = nll_ml(θ)
        ch = cholesky(Symmetric(XtVinvX); check = false)
        issuccess(ch) || return v + T(D.REML_NONPD_PENALTY)
        ld = logdet(ch)
        isfinite(ld) || return v + T(D.REML_NONPD_PENALTY)
        return v + 0.5 * ld - const_pμ
    end
    return REML ? nll_reml : nll_ml
end

function replica_ranef(c)
    y, X = c.dat.y, c.X
    n = length(y); Xσ = ones(n, 1); gidx = c.dat.g; G = c.G
    obj = ranef_objective(y, X, Xσ, gidx, G, ones(n))
    βμ0 = X \ y; res0 = y - X * βμ0
    θ0 = vcat(βμ0, D._ranef_sigma_ols_start(Xσ, res0), D._ranef_sdg_mom_start(res0, gidx, G))
    θ0r = vcat(βμ0, log(std(res0) + eps()), log(std(res0) / 2 + eps()))
    cobj = counted(obj); NV[] = 0; NG[] = 0
    t_opt, res = timed(() -> D._re_lbfgs_with_restart(cobj, θ0, θ0r, 1e-8, size(X, 2) + 2, std(res0)))
    θ̂ = Optim.minimizer(res)
    nf, ng = NV[], NG[]
    t_se, V = timed() do
        H = ForwardDiff.hessian(obj, θ̂)
        V, _ = D._vcov_from_hessian_checked(H, true; context = "bench ranef")
        ForwardDiff.gradient(obj, θ̂)
        V
    end
    return (; t_opt, t_se, θ̂, V, it = Optim.iterations(res), nf, ng)
end

# ── bivariate q = 2 phylo ────────────────────────────────────────────────────
function make_q2(p, seed, pmean)
    rng = MersenneTwister(4000 + seed)
    phy = D.random_balanced_tree(p; branch_length = 0.2)
    β = [0.20 -0.15; 0.25 0.10]
    Λ = [0.22 0.07; 0.07 0.18]
    Σr = [0.12 0.04; 0.04 0.16]
    Q, leaf_pos, _ = D.augmented_tree_precision(phy)
    P = D.prior_precision(Q, inv(Λ))
    u = cholesky(Symmetric(P)).UP \ randn(rng, size(P, 1))
    species = repeat(1:p, inner = NPER)
    n = length(species)
    x = randn(rng, n); X = hcat(ones(n), x)
    L = cholesky(Symmetric(Σr)).L
    z = extras(rng, n, pmean ÷ 2 - 2)
    X = design(x, z)
    β = vcat(β, fill(0.2, length(z), 2))
    Y = X * β
    for i in 1:n
        base = 2 * (leaf_pos[species[i]] - 1)
        Y[i, :] .+= u[base+1:base+2] .+ L * randn(rng, 2)
    end
    dat = merge((; y1 = Y[:, 1], y2 = Y[:, 2], x, species = [phy.leaf_names[k] for k in species]), z)
    f1, f2 = pmean == 4 ?
        (@formula(y1 ~ x + phylo(1 | species)), @formula(y2 ~ x + phylo(1 | species))) :
        (@formula(y1 ~ x + z1 + z2 + z3 + phylo(1 | species)), @formula(y2 ~ x + z1 + z2 + z3 + phylo(1 | species)))
    form = bf(mu1 = f1, mu2 = f2,
              sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
              rho12 = @formula(rho12 ~ 1))
    fit = () -> drm(form, Gaussian(); data = dat, tree = phy, method = METHOD, algorithm = ALGORITHM)
    return (; fit, n, p_fixed = pmean, q = 2, dat, phy, X, Y)
end

# Same two starts as `_fit_bivariate_q2_structured` (g_tol = 1e-8, iterations = 300).
function replica_q2(c, ref)
    y1, y2, X = c.dat.y1, c.dat.y2, c.X
    phy = D._as_augmented_phy(c.phy)
    sp = D._phylo_species_index(phy, c.dat.species)
    prob, Q = D.make_coevo_problem(phy, c.Y, X; species = sp)
    β0 = hcat(X \ y1, X \ y2)
    r1 = y1 .- X * β0[:, 1]; r2 = y2 .- X * β0[:, 2]
    ρ0 = clamp(cor(r1, r2), -0.5, 0.5)
    σ0 = [std(r1) + eps(), std(r2) + eps()]
    from(Λ) = REML ?
        D.fit_coevolution_q2_reml(prob, Q; β0, Λ0 = Λ, σ0, rho0 = ρ0, g_tol = 1e-8, iterations = 300) :
        D.fit_coevolution_q2_residual(prob, Q; β0, Λ0 = Λ, σ0, rho0 = ρ0, g_tol = 1e-8,
                                      iterations = 300, check_status = false)
    NV[] = 0; NG[] = 0
    t_opt, o = timed() do
        a = from(Matrix(Symmetric([0.25 0.02; 0.02 0.25])))
        s = a.Λ[1, 2] < 0 ? -1.0 : 1.0
        Lr = [0.5 0.0; 0.5s 0.005]
        b = from(Matrix(Symmetric(Lr * Lr')))
        best = isfinite(b.loglik) && b.loglik > a.loglik && (b.converged || !a.converged) ? b : a
        (; best, it = a.iterations + b.iterations)
    end
    nf, ng = NV[], NG[]    # non-zero only once the counting hook is installed
    θ̂ = D._q2_structured_theta(o.best, size(X, 2), METHOD)
    t_se, V = timed() do
        D._vcov_from_fd_hessian(D._finite_hessian(ref.nll, ref.theta; h = D._fd_hessian_step(2length(y1)));
                                context = "bench q2")
    end
    return (; t_opt, t_se, θ̂, V, it = o.it, nf, ng)
end

# Counting hook for q2, installed only after all timings of the cell are done.
const INGRAD = REML ? :_fd_central_zero_filled! : Symbol("g!")
function count_q2_call()
    any(fr -> fr.func === INGRAD, stacktrace()) ? (NG[] += 1) : (NV[] += 1)
end
function install_q2_hook()
    w0 = Base.get_world_counter()
    if REML
        @eval D function _q2_reml_ll(prob::CoevoProblem, Q_cond::SparseMatrixCSC, Λ::AbstractMatrix,
                                     D_::AbstractMatrix, chΛ::Cholesky, β0::AbstractMatrix)
            $count_q2_call()
            return Base.invoke_in_world($w0, _q2_reml_ll, prob, Q_cond, Λ, D_, chΛ, β0)
        end
    else
        @eval D function coevo_marginal_cov(prob::CoevoProblem, Q_cond::SparseMatrixCSC,
                                            β::AbstractMatrix, chΛ::Cholesky, D_::AbstractMatrix)
            $count_q2_call()
            return Base.invoke_in_world($w0, coevo_marginal_cov, prob, Q_cond, β, chΛ, D_)
        end
    end
end

const MAKE = (phylo = make_phylo, relmat = make_relmat, ranef = make_ranef, q2 = make_q2)

function replica(route, c, ref)
    route === :phylo && return replica_phylo(c)
    route === :relmat && return replica_relmat(c)
    route === :ranef && return replica_ranef(c)
    return replica_q2(c, ref)
end

function one_repeat(route, c)
    GC.gc()
    measured = measure_fit(c.fit, ALGORITHM)
    fit = measured.fit
    if ALGORITHM === :lbfgs
        measured.engine === :lbfgs || error("L-BFGS requested, got $(measured.engine)")
        r = replica(route, c, fit)
        dθ = maxdiff(r.θ̂, fit.theta); dV = maxdiff(r.V, fit.vcov)
        match = dθ <= 1e-8 * scaleof(fit.theta) && dV <= 1e-6 * scaleof(fit.vcov)
        na = route === :q2    # q2 counts come from the separate counting run
        return (; measured..., t_opt = r.t_opt, t_se = r.t_se, it = match ? r.it : "NA",
                nf = na || !match ? "NA" : r.nf, ng = na || !match ? "NA" : r.ng,
                dθ, dV, match)
    end
    return (; measured..., t_opt = NaN, t_se = NaN, it = "NA", nf = "NA", ng = "NA",
            dθ = NaN, dV = NaN, match = missing)
end

say(a...) = (println(a...); flush(stdout))

function run_cell(route::Symbol, size_::Int, pmean::Int, pending_counts)
    METHOD in (:ML, :REML) || error("method must be ML or REML")
    pmean in (2, 10) || (route === :q2 && pmean == 4) || error("unsupported pmean")
    pm = route === :q2 && pmean == 2 ? 4 : pmean    # q2: two coefficients per response at least
    mkpath(OUTDIR)
    tag = "$(SOLVER)_$(METHOD)_$(route)_$(size_)_p$(pm)"
    cellfile = joinpath(OUTDIR, "cell_$tag.csv")
    rows = Vector{Vector{Any}}()
    writerows() = open(cellfile, "w") do io
        println(io, HEADER)
        foreach(r -> println(io, join(r, ",")), rows)
    end
    writerows()
    open(joinpath(OUTDIR, "raw_$tag.csv"), "w") do raw
        println(raw, "route,method,n_groups,p_fixed,seed,repeat,optimiser_seconds,se_seconds,total_seconds,theta_diff,vcov_diff,match,converged,finished")
        flush(raw)
        w, _ = timed(() -> one_repeat(route, MAKE[route](first(SIZES[route]), 99, pm)))
        say("warm-up $tag: $(round(w, digits = 1)) s")
        for seed in SEEDS
            c = MAKE[route](size_, seed, pm)
            rs = map(1:NREP) do k
                r = one_repeat(route, c)
                println(raw, join((route, METHOD, size_, pm, seed, k, r.t_opt, r.t_se, r.total,
                                   r.dθ, r.dV, r.match, r.fit.converged, r.engine), ","))
                flush(raw)
                say(@sprintf("%s seed %d rep %d: opt %.4f se %.4f total %.4f", tag, seed, k,
                             r.t_opt, r.t_se, r.total))
                r
            end
            best = argmin([x.total for x in rs])
            r = rs[best]
            match = all(x -> x.match === true, rs)
            expected = route === :q2 ? :aireml : :decomposed
            fallback = REML && ALGORITHM === :auto && route in (:relmat, :q2) ?
                       r.engine !== expected : "NA"
            say(@sprintf("CHECK %s seed %d: match %s max|dtheta| %.3g max|dV| %.3g converged %s", tag,
                         seed, r.match, r.dθ, r.dV, r.fit.converged))
            ll = REML ? reml_loglik(r.fit) : loglikelihood(r.fit)    # ML for method = ML
            push!(rows, Any[route, c.q, size_, c.n, c.p_fixed, SOLVER, METHOD, seed, r.it, r.nf, r.ng,
                            match ? @sprintf("%.6f", r.t_opt) : "NA",
                            match ? @sprintf("%.6f", r.t_se) : "NA",
                            @sprintf("%.6f", r.total),
                            @sprintf("%.15g", ll), r.fit.converged, fallback,
                            GIT_SHA, VERSION, BLAS.get_num_threads(), gethostname(), r.engine, best])
            writerows()
        end
    end
    if route === :q2 && SOLVER == "lbfgs"
        # Install the counting hook only after *all* timed cells. Otherwise a
        # second size includes a stack walk on every likelihood evaluation.
        push!(pending_counts, function ()
            for (k, seed) in enumerate(SEEDS)
                c = MAKE[route](size_, seed, pm)
                ref = c.fit()
                r = Base.invokelatest(replica_q2, c, ref)    # nf/ng: replica search only
                npar = REML ? 6 : 2 * (pm ÷ 2) + 6
                ok = maxdiff(r.θ̂, ref.theta) <= 1e-8 * scaleof(ref.theta)
                if ok && r.ng > 0 && r.ng % (2npar) == 0
                    rows[k][10] = r.nf
                    rows[k][11] = r.ng ÷ (2npar)
                else
                    say("WARN $tag: cannot validate counts for seed $seed")
                end
                say("COUNT $tag seed $seed: values $(r.nf) gradients $(r.ng / (2npar)) theta match $ok")
            end
            writerows()
        end)
    end
    say("DONE $tag")
end

# Balanced data set shared with the GLLVM team: y ~ x + (1 | g), 50 groups x 10 rows.
function write_shared()
    mkpath(OUTDIR)
    rng = MersenneTwister(2065)
    g = repeat(1:50, inner = 10)
    x = randn(rng, length(g))
    u = 0.7 .* randn(rng, 50)
    y = 0.3 .+ 0.5 .* x .+ u[g] .+ 0.5 .* randn(rng, length(g))
    open(joinpath(OUTDIR, "shared_ranef.csv"), "w") do io
        println(io, "y,x,g")
        foreach(i -> println(io, y[i], ",", x[i], ",", g[i]), eachindex(y))
    end
    fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian();
              data = (; y, x, g), method = :REML)
    se = sqrt.(diag(fit.vcov))
    θ = fit.theta
    open(joinpath(OUTDIR, "shared_ranef_estimates.toml"), "w") do io
        println(io, """
        model = "y ~ x + (1 | g), sigma ~ 1, Gaussian, method = REML"
        data = "shared_ranef.csv"
        n_groups = 50
        n_obs = 500
        git_sha = "$GIT_SHA"
        julia_version = "$VERSION"
        converged = $(fit.converged)
        reml_loglik = $(reml_loglik(fit))

        [estimate]
        mu_intercept = $(θ[1])
        mu_x = $(θ[2])
        log_sigma = $(θ[3])
        log_sd_g = $(θ[4])
        sigma = $(exp(θ[3]))
        sd_g = $(exp(θ[4]))

        [se]
        mu_intercept = $(se[1])
        mu_x = $(se[2])
        log_sigma = $(se[3])
        log_sd_g = $(se[4])""")
    end
    say("shared: theta $θ se $se converged $(fit.converged)")
end

function main()
    BLAS.set_num_threads(1)
    ROUTE = opt("route", "")
    pending_counts = Function[]
    if "--shared" in ARGS
        write_shared()
    elseif !isempty(ROUTE)
        run_cell(Symbol(ROUTE), parse(Int, opt("size", string(first(SIZES[Symbol(ROUTE)])))),
                 parse(Int, opt("pmean", "2")), pending_counts)
    else
        for route in keys(SIZES)
            for s in ("--smoke" in ARGS ? SIZES[route][1:1] : SIZES[route])
                run_cell(route, s, 2, pending_counts)
            end
            "--smoke" in ARGS || run_cell(route, SIZES[route][2], 10, pending_counts)
        end
    end
    if !isempty(pending_counts)
        install_q2_hook()
        foreach(Base.invokelatest, pending_counts)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
