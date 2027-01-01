# #2045: Gaussian REML with an ordinary `(1 | h)` mean intercept and ONE structured mean
# intercept (phylo / relmat / animal) in the same fit: crossed (`(1 | h) + phylo(1 | g)`) and on the
# structured term's own grouping (`(1 | g) + phylo(1 | g)`, the ordinary SD labelled `g_iid`).
# The route is `_fit_structured_ranef_gaussian(; reml = true)`: the dense marginal
# V = σ²I + Σ_k σ_k² Z_k K_k Z_kᵀ that the ML route fits, plus the exact restriction
# ½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π). These are in-process relationships (D-277): the restricted
# log-likelihood is checked against an independent dense reference written here from the model
# definition, not from the fitter.
using DRModels
using StableRNGs
using Test, Random, LinearAlgebra

# Restricted log-likelihood from the model definition: ℓ_R = ℓ_ML(β̂_GLS) − ½ logdet(X′V⁻¹X) + ½ p log 2π.
# `comps` is a vector of `(σ_k, gidx_k, K_k)`; `X` is the mean design.
function _r2045_dense_reml(y, X, σe, comps)
    n, p = size(X)
    V = Matrix(σe^2 * I, n, n)
    for (σk, gidx, K) in comps
        for i in 1:n, j in 1:n
            V[i, j] += σk^2 * K[gidx[i], gidx[j]]
        end
    end
    ch = cholesky(Symmetric(V))
    XtViX = Symmetric(X' * (ch \ X))
    β = XtViX \ (X' * (ch \ y))
    r = y .- X * β
    ll_ml = -0.5 * (logdet(ch) + dot(r, ch \ r) + n * log(2π))
    ll_reml = ll_ml - 0.5 * logdet(cholesky(XtViX)) + 0.5 * p * log(2π)
    return ll_reml, β
end

# θ pieces of a fitted mixed route: mean coefficients, residual SD, and the labelled component SDs.
function _r2045_pieces(fit)
    θ = coef(fit)
    blk = Dict(fit.blocks)
    nms = Dict(fit.coefnames)
    sds = Dict(Symbol(nm) => exp(θ[i]) for (nm, i) in zip(nms[:resd], blk[:resd]))
    return (; βμ = θ[blk[:mu]], σe = exp(only(θ[blk[:sigma]])), sds, labels = nms[:resd])
end

# The shared assertions: converged REML fit, restricted log-likelihood equal to the dense reference at
# the fitted parameters, GLS mean, distinct positive labelled SDs, and the variance ratios.
function _r2045_check(fit, mlfit, y, X, comps_of, expected_labels, focal, other)
    @test is_converged(fit)
    @test fit.estim_method === :REML
    @test mlfit.estim_method === :ML
    pc = _r2045_pieces(fit)
    @test pc.labels == expected_labels
    # distinct, positive component SDs under distinct labels
    vals = [pc.sds[Symbol(l)] for l in expected_labels]
    @test all(>(0), vals) && pc.σe > 0
    @test length(unique(round.(vals; digits = 6))) == length(vals)
    # restricted log-likelihood = independent dense reference; public loglik is the REML value
    ref, β = _r2045_dense_reml(y, X, pc.σe, comps_of(pc.sds))
    @test reml_loglik(fit) ≈ ref atol = 1e-6
    @test loglik(fit) == reml_loglik(fit)
    @test pc.βμ ≈ β rtol = 1e-4
    # not an ML fit under a REML label: the ML log-likelihood at the REML point sits at or below the ML maximum
    @test ml_loglik(fit) != reml_loglik(fit)
    @test ml_loglik(fit) <= loglik(mlfit) + 1e-6
    # variance ratios: heritability / signal = focal share of ALL components + residual;
    # icc = repeatability = focal-vs-residual
    tot = sum(abs2, vals) + pc.σe^2
    h = heritability(fit; component = focal)
    @test h.estimate ≈ pc.sds[focal]^2 / tot atol = 1e-8
    @test 0 < h.estimate < 1
    ic = icc(fit; component = other)
    @test ic.estimate ≈ pc.sds[other]^2 / (pc.sds[other]^2 + pc.σe^2) atol = 1e-8
    @test repeatability(fit; component = other).estimate == ic.estimate
end

function _r2045_phylo_fixture(seed; ntip = 20, nh = 8, same_group = false, reps = 4)
    rng = StableRNG(seed)
    phy = random_balanced_tree(ntip; branch_length = 0.3)
    C = DRModels._phylo_correlation(phy)
    leaf = Dict(nm => i for (i, nm) in enumerate(phy.leaf_names))
    a = 1.0 .* (cholesky(Symmetric(C)).L * randn(rng, ntip))
    if same_group
        g = repeat(phy.leaf_names, inner = reps)
        n = length(g)
        u = 0.5 .* randn(rng, ntip)
        x = randn(rng, n)
        y = [1.0 + 0.5 * x[i] + a[leaf[g[i]]] + u[leaf[g[i]]] + 0.25 * randn(rng) for i in 1:n]
        return phy, C, (; y, x, g), [leaf[s] for s in g]
    end
    g = repeat(phy.leaf_names, outer = nh)
    h = repeat(["h$k" for k in 1:nh], inner = ntip)
    n = length(g)
    b = 0.5 .* randn(rng, nh)
    hix = Dict("h$k" => k for k in 1:nh)
    x = randn(rng, n)
    y = [1.0 + 0.5 * x[i] + a[leaf[g[i]]] + b[hix[h[i]]] + 0.25 * randn(rng) for i in 1:n]
    return phy, C, (; y, x, g, h), [leaf[s] for s in g]
end

function _r2045_relmat_fixture(seed; G = 20, nh = 8)
    rng = StableRNG(seed)
    M = randn(rng, G, G)
    K = M * M' / G + I
    K = Matrix(Symmetric((K + K') / 2))
    ids = ["g$k" for k in 1:G]
    u = 1.0 .* (cholesky(Symmetric(K)).L * randn(rng, G))
    b = 0.5 .* randn(rng, nh)
    g = repeat(ids, outer = nh)
    h = repeat(["h$k" for k in 1:nh], inner = G)
    n = length(g)
    gx = Dict(id => i for (i, id) in enumerate(ids))
    hx = Dict("h$k" => k for k in 1:nh)
    x = randn(rng, n)
    y = [1.0 + 0.5 * x[i] + u[gx[g[i]]] + b[hx[h[i]]] + 0.25 * randn(rng) for i in 1:n]
    return K, (; y, x, g, h), [gx[s] for s in g], [hx[s] for s in h]
end

const _R2045_S1 = @formula(sigma ~ 1)

@testset "#2045 REML: crossed (1 | h) + phylo(1 | g)" begin
    phy, C, data, gphy = _r2045_phylo_fixture(20452001)
    n = length(data.y); X = hcat(ones(n), data.x)
    hidx, Gh = DRModels._group_index(data.h)
    f = bf(@formula(y ~ x + (1 | h) + phylo(1 | g)), _R2045_S1)
    fit = drm(f, Gaussian(); data = data, tree = phy, method = :REML)
    mlfit = drm(f, Gaussian(); data = data, tree = phy)
    comps_of = sds -> [(sds[:h], hidx, Matrix(1.0I, Gh, Gh)), (sds[:g], gphy, C)]
    _r2045_check(fit, mlfit, data.y, X, comps_of, ["h", "g"], :g, :h)
    @test dof(fit) == dof(mlfit) == 5
    # the ML route is untouched: still an ML fit, with no restricted log-likelihood
    @test is_converged(mlfit) && isnan(reml_loglik(mlfit))
end

@testset "#2045 REML: crossed (1 | h) + relmat(1 | g)" begin
    K, data, gix, _ = _r2045_relmat_fixture(20452002)
    n = length(data.y); X = hcat(ones(n), data.x)
    hidx, Gh = DRModels._group_index(data.h)
    f = bf(@formula(y ~ x + (1 | h) + relmat(1 | g)), _R2045_S1)
    fit = drm(f, Gaussian(); data = data, K = K, method = :REML)
    mlfit = drm(f, Gaussian(); data = data, K = K)
    comps_of = sds -> [(sds[:h], hidx, Matrix(1.0I, Gh, Gh)), (sds[:g], gix, K)]
    _r2045_check(fit, mlfit, data.y, X, comps_of, ["h", "g"], :g, :h)
    # K = I makes relmat(1 | g) the ordinary two-bar model, which the crossed-ordinary REML route fits
    nid = length(unique(data.g))
    ident = drm(f, Gaussian(); data = data, K = Matrix(1.0I, nid, nid), method = :REML)
    two_bars = drm(bf(@formula(y ~ x + (1 | h) + (1 | g)), _R2045_S1), Gaussian();
                   data = data, method = :REML)
    @test is_converged(ident) && is_converged(two_bars)
    @test loglik(ident) ≈ loglik(two_bars) atol = 1e-4
end

@testset "#2045 REML: crossed (1 | h) + animal(1 | g)" begin
    A, data, gix, _ = _r2045_relmat_fixture(20452003)
    n = length(data.y); X = hcat(ones(n), data.x)
    hidx, Gh = DRModels._group_index(data.h)
    f = bf(@formula(y ~ x + (1 | h) + animal(1 | g)), _R2045_S1)
    fit = drm(f, Gaussian(); data = data, A = A, method = :REML)
    mlfit = drm(f, Gaussian(); data = data, A = A)
    comps_of = sds -> [(sds[:h], hidx, Matrix(1.0I, Gh, Gh)), (sds[:g], gix, A)]
    _r2045_check(fit, mlfit, data.y, X, comps_of, ["h", "g"], :g, :h)
end

@testset "#2045 REML: same-group (1 | g) + phylo(1 | g) keeps distinct labels" begin
    phy, C, data, gphy = _r2045_phylo_fixture(20452004; same_group = true)
    n = length(data.y); X = hcat(ones(n), data.x)
    giid, Gi = DRModels._group_index(data.g)
    f = bf(@formula(y ~ x + (1 | g) + phylo(1 | g)), _R2045_S1)
    fit = drm(f, Gaussian(); data = data, tree = phy, method = :REML)
    mlfit = drm(f, Gaussian(); data = data, tree = phy)
    comps_of = sds -> [(sds[:g_iid], giid, Matrix(1.0I, Gi, Gi)), (sds[:g], gphy, C)]
    _r2045_check(fit, mlfit, data.y, X, comps_of, ["g_iid", "g"], :g, :g_iid)
    @test dof(fit) == 5
    @test Set(keys(vc(fit))) == Set([:g_iid, :g])
end

@testset "#2045 REML: neighbouring shapes keep their routes and refusals" begin
    phy, _, data, _ = _r2045_phylo_fixture(20452005)
    fit_err(f; kw...) = drm(f, Gaussian(); data = data, tree = phy, method = :REML, kw...)
    # Since #2065 (AI-REML), a random slope or a sigma predictor beside the structured term also fits under REML
    f_slope = fit_err(bf(@formula(y ~ x + phylo(1 | g) + (0 + x | h)), _R2045_S1))
    @test f_slope.estim_method === :REML && is_converged(f_slope) && isfinite(reml_loglik(f_slope))
    f_sig = fit_err(bf(@formula(y ~ x + phylo(1 | g) + (1 | h)), @formula(sigma ~ x)))
    @test f_sig.estim_method === :REML && is_converged(f_sig) && isfinite(reml_loglik(f_sig))
    # a penalised fit and REML still cannot be combined
    @test_throws ArgumentError fit_err(bf(@formula(y ~ x + phylo(1 | g) + (1 | h)), _R2045_S1);
                                       penalty = drm_phylo_penalty())
    # the marker-only REML route is unchanged by the new branch
    only_phylo = fit_err(bf(@formula(y ~ x + phylo(1 | g)), _R2045_S1))
    @test only_phylo.estim_method === :REML
    # ML with ordinary + structured is still ML
    ml = drm(bf(@formula(y ~ x + (1 | h) + phylo(1 | g)), _R2045_S1), Gaussian(); data = data, tree = phy)
    @test ml.estim_method === :ML
end
