# AI-REML for any set of Gaussian random effects on the mean (src/aireml_general.jl, issue 2065).
#   1. The engine against a dense calculation that shares no code with it: objective, score, AI matrix, Hessian.
#   2. Every model that `drm` sends to it: the same answer as the L-BFGS search, which has its own objective.
#   3. Edges, units, and the choice of search.
using Test, DRModels, LinearAlgebra, Random, ForwardDiff

const _GD = DRModels

# V of the model in the parameters (gamma, those of each term) of `_fit_aireml_general`.
function _gen_V(Xs, terms, v, th)
    n, m = size(Xs); V = zeros(eltype(th), n, n); at = m
    for t in terms
        q = size(t.W, 2); C = t.C === nothing ? Matrix(1.0I, t.G, t.G) : t.C; g = t.group
        if q == 1
            a = size(t.Zg, 2); s = exp.(t.Zg * th[at+1:at+a]); at += a
            V += [t.W[i] * t.W[j] * C[g[i], g[j]] * s[g[i]] * s[g[j]] for i in 1:n, j in 1:n]
        else
            L = zeros(eltype(th), q, q)
            for c in 1:q, a in c:q; at += 1; L[a, c] = a == c ? exp(th[at]) : th[at]; end
            V += (t.W * (L * L') * t.W') .* C[g, g]
        end
    end
    return V + Diagonal(v .+ exp.(2 .* (Xs * th[1:m])))
end
function _gen_nll(y, X, Xs, terms, v, th)
    n, K = size(X); F = cholesky(Symmetric(_gen_V(Xs, terms, v, th[K+1:end]))); r = y - X * th[1:K]
    return (logdet(F) + dot(r, F \ r) + logdet(cholesky(Symmetric(X' * (F \ X)))) + (n - K) * log(2pi)) / 2
end

@testset "general AI-REML engine against a dense calculation" begin
    rng = MersenneTwister(3); G = 10; n = 6G; g = repeat(1:G, inner = 6); h = [1:9; rand(rng, 1:9, n - 9)]
    x = randn(rng, n) .+ 2; z = randn(rng, n); o = ones(n); one1 = ones(n, 1); T = _GD._AITerm
    K = [0.6^abs(i - j) for i in 1:G, j in 1:G]; Zg = [ones(G) randn(rng, G)]
    cases = [("(1 | g)", [T(g, G, o)], one1, zeros(n)), ("(1 + x + z | g)", [T(g, G, [o x z])], one1, zeros(n)),
             ("(1 + x | g) + (1 | h), sigma ~ z", [T(g, G, [o x]), T(h, 9, o)], [o z], zeros(n)),
             ("rel(1 + x | g) + (1 | h)", [T(g, G, [o x], K), T(h, 9, o)], one1, zeros(n)),
             ("sd(g) ~ w + rel(0 + x | g)", [T(g, G, o; Zg), T(g, G, x, K)], one1, zeros(n)),
             ("rel, sd(g) ~ w", [T(g, G, o, K; Zg)], one1, zeros(n)),
             ("meta_V + (1 | h) + rel", [T(h, 9, o), T(g, G, o, K)], one1, 0.1 .+ 0.2 .* rand(rng, n))]
    for (name, terms, Xs, v) in cases
        X = [o z]; m = size(Xs, 2); np = sum(length, _GD._aireml_general(o, X, Xs, terms, v, 0.0).par)
        truth = [fill(-0.3, m); fill(-0.4, np)]
        y = X * [1, 0.5] + cholesky(Symmetric(_gen_V(Xs, terms, v, truth))).L * randn(rng, n)
        f = _GD._fit_aireml_general(y, X, Xs, terms; v)
        @testset "$name" begin
            obj(t) = _gen_nll(y, X, Xs, terms, v, t)
            @test f.converged
            @test f.nll ≈ obj(f.theta) atol = 1e-8
            H = ForwardDiff.hessian(obj, f.theta); s = 1 ./ sqrt.(abs.(diag(H)))
            @test maximum(abs, s .* ForwardDiff.gradient(obj, f.theta)) < 1e-5
            @test maximum(abs, s .* (f.H - H) .* s') < 1e-5
            # score and AI matrix away from the optimum; the engine puts gamma last
            p = _GD._aireml_general(y, X, Xs, terms, v, 0.0); phi = randn(rng, np + m) ./ 3
            ord = [np .+ (1:m); 1:np]; Vt(t) = _gen_V(Xs, terms, v, t)
            st = _GD._aireml_try(p, phi); score, A, _ = _GD._aireml_derivatives(p, st)
            V = Vt(phi[ord]); Vi = inv(V); P = Vi - Vi * X * ((X' * Vi * X) \ (X' * Vi))
            dV = reshape(ForwardDiff.jacobian(Vt, phi[ord]), n, n, :)
            ds = [(tr(P * dV[:, :, j]) - y' * P * dV[:, :, j] * P * y) / 2 for j in 1:np+m]
            AI = [(y' * P * dV[:, :, i] * P * dV[:, :, j] * P * y) / 2 for i in 1:np+m, j in 1:np+m]
            @test score[ord] ≈ ds rtol = 1e-7
            @test A[ord, ord] ≈ AI rtol = 1e-7
        end
    end
end

_gen_fit(e, f; kw...) = _GD._with_reml_engine(() -> drm(f, Gaussian(); method = :REML, kw...), e)

@testset "Gaussian models on the general engine" begin
    rng = MersenneTwister(11); G = 16; n = 5G; g = repeat(1:G, inner = 5); h = [1:8; rand(rng, 1:8, n - 8)]
    x = randn(rng, n); w = randn(rng, G)[g]; K = [0.5^abs(i - j) for i in 1:G, j in 1:G]
    tree = random_balanced_tree(G; branch_length = 1 / log2(G)); L = cholesky(K).L
    LP = cholesky(Symmetric(Matrix(sigma_phy_dense(tree; σ²_phy = 1.0)))).L
    u(c = I) = c * randn(rng, G); e() = 0.6 .* randn(rng, n); eta = 1 .+ 0.5x; c = 0.7randn(rng, 8)[h]
    a = 0.8u()[g]; b = 0.6u()[g] .* x; r = 0.9u(L)[g]; q = 1.2u(LP)[g]
    k = [1:G; rand(rng, 1:G, n - G)]
    d = (; x, w, g, h, k, v = fill(0.05, n), yi = eta + a + b + c + e(), yk = eta + r + 0.6u(L)[g] .* x + c + e(),
         yp = eta + q + 0.8u(LP)[g] .* x + c + e(), y2 = eta + 0.5a + 0.5u()[g] + e())
    s1 = @formula(sigma ~ 1); sx = @formula(sigma ~ x)
    models = [
        ("(1 | g)", bf(@formula(yi ~ x + (1 | g)), sx), (;)),
        ("(0 + x | g)", bf(@formula(yi ~ x + (0 + x | g)), s1), (;)),
        ("(1 + x | g)", bf(@formula(yi ~ x + (1 + x | g)), sx), (;)),
        ("(1 + x + w | h)", bf(@formula(yi ~ x + (1 + x + w | h)), s1), (;)),
        ("(1 | g) + (0 + x | g) + (1 | h)", bf(@formula(yi ~ x + (1 | g) + (0 + x | g) + (1 | h)), sx), (;)),
        ("(1 + x | g) + (1 | h)", bf(@formula(yi ~ x + (1 + x | g) + (1 | h)), sx), (;)),
        ("(1 + x | g) + (0 + x | h)", bf(@formula(yi ~ x + (1 + x | g) + (0 + x | h)), s1), (;)),
        ("meta_V + (1 | g)", bf(@formula(yi ~ x + (1 | g) + meta_V(v)), s1), (;)),
        ("meta_V + relmat(1 | g)", bf(@formula(yk ~ x + relmat(1 | g) + meta_V(v)), sx), (; K)),
        ("relmat(1 | g), sigma ~ x", bf(@formula(yk ~ x + relmat(1 | g)), sx), (; K)),
        ("animal(1 | g), sigma ~ x", bf(@formula(yk ~ x + animal(1 | g)), sx), (; A = K)),
        ("relmat(1 + x | g)", bf(@formula(yk ~ x + relmat(1 + x | g)), s1), (; K)),
        ("relmat(1 | g) + (1 | h)", bf(@formula(yk ~ x + relmat(1 | g) + (1 | h)), sx), (; K)),
        ("phylo(1 | g)", bf(@formula(yp ~ x + phylo(1 | g)), s1), (; tree)),
        ("phylo(1 | g), sigma ~ x", bf(@formula(yp ~ x + phylo(1 | g)), sx), (; tree)),
        ("phylo(1 + x | g)", bf(@formula(yp ~ x + phylo(1 + x | g)), s1), (; tree)),
        ("phylo(1 | g) + (1 | h)", bf(@formula(yp ~ x + phylo(1 | g) + (1 | h)), s1), (; tree)),
        ("phylo(1 | g) + relmat(1 | k)", bf(@formula(yp ~ x + phylo(1 | g) + relmat(1 | k)), s1), (; tree, K)),
        ("sd(g) ~ w", bf(@formula(yi ~ x + (1 | g)), sx, @formula(sd(g) ~ w)), (;)),
        ("sd(g, phylogenetic) ~ w", bf(@formula(yp ~ x + phylo(1 | g)), s1, @formula(sd(g, phylogenetic) ~ w)), (; tree)),
        ("two responses, (1 | p | g)", bf(mu1 = @formula(yi ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)),
            sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)), (;)),
    ]
    for (name, f, kw) in models
        @testset "$name" begin
            en = _GD._REMLEngine(:fast); new = _gen_fit(en, f; data = d, kw...)
            eo = _GD._REMLEngine(:lbfgs); old = _gen_fit(eo, f; data = d, kw...)
            ef = _GD._REMLEngine(:fast_fail); fail = _gen_fit(ef, f; data = d, kw...)
            @test (en.finished, eo.finished) == (:aireml, :lbfgs)
            @test new.estim_method === :REML && new.converged
            @test loglik(new) ≈ loglik(old) atol = 1e-6
            @test loglik(fail) >= loglik(old) - 1e-6
            @test max.(new.theta, -10) ≈ max.(old.theta, -10) atol = 2e-3     # an SD of zero has no log
            sn, so = sqrt.(abs.(diag(vcov(new)))), sqrt.(abs.(diag(vcov(old))))
            @test all(isfinite, sn) == all(isfinite, so)
            @test all(isfinite, so) ? isapprox(sn, so; rtol = 5e-3) : true
        end
    end
    @testset "algorithm = :lbfgs keeps the old search" begin
        f = models[1][2]; e1 = drm(f, Gaussian(); data = d, method = :REML, algorithm = :lbfgs)
        @test loglik(e1) ≈ loglik(drm(f, Gaussian(); data = d, method = :REML)) atol = 1e-6
        @test e1.theta == _gen_fit(_GD._REMLEngine(:lbfgs), f; data = d).theta
    end
    @testset "still refused: random effects on sigma" begin
        # One sigma intercept with a fixed-effect mean is fitted since #2180
        # (test_2180_reml_sigma_only.jl); a sigma slope is still refused.
        @test_throws r"REML" drm(bf(@formula(yi ~ x), @formula(sigma ~ (0 + x | g))), Gaussian(); data = d, method = :REML)
    end
end

@testset "edges and units" begin
    rng = MersenneTwister(5); G = 8; n = 5G; g = repeat(1:G, inner = 5); x = randn(rng, n); o = ones(n); T = _GD._AITerm
    X = [o x]; one1 = ones(n, 1); e = randn(rng, n)
    y0 = X * [1, 0.5] + e - [sum(e[g .== k]) / 5 for k in 1:G][g]      # level means carry nothing: SD at zero
    f = _GD._fit_aireml_general(y0, X, one1, [T(g, G, o)])
    @test f === nothing || !f.converged || f.nll <= _gen_nll(y0, X, one1, [T(g, G, o)], zeros(n), [f.theta[1:3]; -10.0]) + 1e-8
    @test _GD._fit_aireml_general(y0, X, one1, [T(g, G, zeros(n))]) === nothing     # a covariate that is all zero
    @test _GD._fit_aireml_general(y0, [X X[:, 2]], one1, [T(g, G, o)]) === nothing  # aliased mean columns
    y = X * [1, 0.5] + 0.8randn(rng, G)[g] + 0.5randn(rng, G)[g] .* x + 0.5e
    ref = _GD._fit_aireml_general(y, X, one1, [T(g, G, [o x])])
    for k in (1e-4, 1e4)
        s = _GD._fit_aireml_general(k .* y, X, one1, [T(g, G, [o x])])
        @test s.converged && isapprox(s.theta[3], ref.theta[3] + log(k); atol = 1e-6)
        @test s.nll ≈ ref.nll + (n - 2) * log(k) atol = 1e-6
        s = _GD._fit_aireml_general(y, [o k .* x], one1, [T(g, G, [o k .* x])])
        @test s.converged
        @test s.theta[6] ≈ ref.theta[6] - log(k) atol = 1e-5
    end
end

@testset "standard errors with a covariate whose zero is far from the data" begin
    rng = MersenneTwister(2); G = 30; n = 6G; g = repeat(1:G, inner = 6); h = rand(rng, 1:8, n); x = randn(rng, n)
    y = 1 .+ 0.5x + 0.8randn(rng, G)[g] + 0.5randn(rng, G)[g] .* x + 0.4randn(rng, 8)[h] + 0.4randn(rng, n)
    for shift in (0, 60, 1000), f in (@formula(y ~ x + (1 + x | g)), @formula(y ~ x + (1 + x | g) + (1 | h)))
        e = _GD._REMLEngine(:fast)
        fit = _gen_fit(e, bf(f, @formula(sigma ~ 1)); data = (; y, x = x .+ shift, g, h))
        @test e.finished === :aireml && fit.converged
        H = ForwardDiff.hessian(fit.nll, fit.theta)
        @test sqrt.(abs.(diag(vcov(fit)))) ≈ sqrt.(diag(inv(Symmetric(H)))) rtol = shift == 1000 ? 2e-2 : 1e-3
    end
end

@testset "no fixed effect on the mean, and a tiny residual SD with two responses" begin
    rng = MersenneTwister(1); G = 10; m = 8; g = repeat(1:G, inner = m); n = G * m; x = randn(rng, n)
    d = (; g, y = 0.6randn(rng, G)[g] + randn(rng, n))
    a = drm(bf(@formula(y ~ 0 + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d, method = :REML)
    @test a.converged
    @test loglik(a) ≈ loglik(drm(bf(@formula(y ~ 0 + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)) atol = 1e-6
    # The stored two-response likelihood loses its digits here; the fit must not report the rejection value.
    b = 3randn(rng, G); e1 = randn(rng, n); e2 = 0.99 .* e1 + sqrt(1 - 0.99^2) .* randn(rng, n)
    d2 = (; x, g, y = 1 .+ 0.5x .+ 1e-4 .* e1, y2 = 1 .- 0.5x .+ b[g] .+ 1e-4 .* e2)
    f2 = bf(mu1 = @formula(y ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)), sigma1 = @formula(sigma1 ~ 1),
            sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    @test isfinite(loglik(drm(f2, Gaussian(); data = d2, method = :REML)))
end

@testset "phylo SD at zero: the residual SD keeps its standard error" begin
    rng = MersenneTwister(4); tree = random_balanced_tree(4); bad = 0
    for _ in 1:40
        g = repeat(1:4, inner = 5); y = randn(rng, 20); y .-= [sum(y[g .== k]) / 5 for k in 1:4][g]
        fit = drm(bf(@formula(y ~ 1 + phylo(1 | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, g), tree, method = :REML)
        bad += !isfinite(sqrt(abs(vcov(fit)[2, 2])))
    end
    @test bad == 0
end

@testset "standard errors do not depend on the origin or units of a covariate" begin
    rng = MersenneTwister(2); G = 12; g = repeat(1:G, inner = 5); h = rand(rng, 1:6, 60)
    x, a, b, c = randn(rng, 60), 0.8randn(rng, G), 0.5randn(rng, G), 0.4randn(rng, 6)
    y = 1 .+ 0.5x .+ a[g] .+ b[g] .* x .+ c[h] .+ 0.5randn(rng, 60)
    s1 = @formula(sigma ~ 1); ses(f) = sqrt.(diag(vcov(f)))
    # A correlation near -1 only because x is far from zero is not a flat parameter.
    fit(s) = drm(bf(@formula(y ~ x + (1 + x | g) + (1 | h)), s1), Gaussian(); data = (; g, h, y, x = x .+ s), method = :REML)
    f0 = fit(0.0); s3 = ses(fit(1e3))
    for s in (5e3, 1e4)
        f = fit(s); v = ses(f)
        @test loglik(f) ≈ loglik(f0) atol = 1e-6
        @test v[[2, 3, 5, 7]] ≈ ses(f0)[[2, 3, 5, 7]] rtol = 1e-2       # slope, sigma, slope SD, SD of h
        @test v[[1, 6]] ≈ (s / 1e3) .* s3[[1, 6]] rtol = 1e-2           # intercept and correlation
        @test v[4] ≈ s3[4] rtol = 1e-2
    end
    K = [0.6^abs(i - j) for i in 1:G, j in 1:G]
    rel(x) = ses(drm(bf(@formula(y ~ x + relmat(1 | g)), s1), Gaussian(); data = (; g, y, x), K, method = :REML))
    r0 = rel(x)
    @test rel(1e3 .* x) ≈ r0 ./ [1, 1e3, 1, 1] rtol = 1e-4
    r = rel(x .+ 1e4)
    @test r[2:4] ≈ r0[2:4] rtol = 1e-3
    @test r[1] ≈ 1e4 * r0[2] rtol = 1e-2
end

@testset "phylo REML with a residual SD at zero, and without mean coefficients" begin
    s1 = @formula(sigma ~ 1)
    for G in (8, 16), seed in 1:20
        tree = random_balanced_tree(G; branch_length = 1 / log2(G)); rng = MersenneTwister(seed)
        L = cholesky(Symmetric(Matrix(sigma_phy_dense(tree; σ²_phy = 1.0)))).L; x = randn(rng, G)
        data = (; x, g = collect(1:G), y = 1 .+ 0.5x + L * randn(rng, G) + 0.3randn(rng, G))
        form = bf(@formula(y ~ x + phylo(1 | g)), s1)
        A = drm(form, Gaussian(); data, tree, method = :REML)
        B = drm(form, Gaussian(); data, tree, method = :REML, algorithm = :lbfgs)
        @test loglik(A) >= loglik(B) - 1e-6
    end
    tree = random_balanced_tree(16; branch_length = 0.25); rng = MersenneTwister(4)
    data = (; g = repeat(1:16, inner = 3), y = repeat(randn(rng, 16), inner = 3) .+ 0.5randn(rng, 48))
    form = bf(@formula(y ~ 0 + phylo(1 | g)), s1)
    @test loglik(drm(form, Gaussian(); data, tree, method = :REML)) ≈ loglik(drm(form, Gaussian(); data, tree)) atol = 1e-6
end
