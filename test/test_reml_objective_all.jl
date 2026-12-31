# D-342, #2025: on an exact Gaussian REML fit one objective serves everything, the restricted
# likelihood that was maximised. Every route is checked against a dense calculation that shares no
# code with it:   R(beta, phi) = ML nll(beta, phi) + log|X'V^-1 X| / 2 - p log(2 pi) / 2.
using DRModels, Test, Random, LinearAlgebra, DelimitedFiles
import Distributions, ForwardDiff

function _roa_restricted(V, X, y, b)
    C = cholesky(Symmetric(V)); r = y - X * b
    return (logdet(C) + dot(r, C \ r) + logdet(cholesky(Symmetric(X' * (C \ X)))) + (length(y) - size(X, 2)) * log(2π)) / 2
end
_roa_gls(V, X, y) = (W = inv(Symmetric(V)); (X' * W * X) \ (X' * W * y))

function _roa_cases()
    rng = MersenneTwister(3 + parse(Int, get(ENV, "ROA_SEED", "0")))
    G = 20; m = 6; n = G * m; g = repeat(1:G, inner = m); h = repeat(1:6, outer = n ÷ 6)
    x = randn(rng, n); z = randn(rng, n); zg = randn(rng, G)[g]; u = randn(rng, G, 3); v = randn(rng, 6)
    vi = 0.05 .+ 0.2 .* rand(rng, n)
    y = x .+ u[g, 1] .+ 0.5 .* u[g, 3] .* z .+ 0.7 .* v[h] .+ exp.(0.2 .* z) .* randn(rng, n)
    y2 = 0.5 .* x .+ 0.6 .* u[g, 1] .+ u[g, 2] .+ randn(rng, n)
    K = [0.4^abs(i - j) for i in 1:G, j in 1:G]
    phy = random_balanced_tree(16; branch_length = 0.25); Kp = DRModels.sigma_phy_dense(phy; σ²_phy = 1.0)
    d0 = sqrt.(diag(Kp)); Kp = Kp ./ (d0 * d0'); gp = repeat(1:16, inner = 6); np = length(gp)
    Lp = cholesky(Symmetric(Kp)).L
    yp = x[1:np] .+ (Lp * randn(rng, 16))[gp] .+ (Lp * randn(rng, 16))[gp] .* x[1:np] .+ 0.8 .* randn(rng, np)
    d = (; y, y1 = y, y2, x, z, zg, vi, g = string.("g", lpad.(g, 2, '0')), h = string.("h", h))
    dp = (; y = yp, x = x[1:np], z = z[1:np], zs = randn(rng, 16)[gp], sp = phy.leaf_names[gp])
    X = [ones(n) x]; Zg = Float64.(g .== (1:G)'); Zh = Float64.(h .== (1:6)'); Zp = Float64.(gp .== (1:16)')
    J = Zg * Zg'; Jh = Zh * Zh'; Xp = [ones(np) x[1:np]]; Dg(s) = Diagonal(exp.(2 .* s))
    ex(t) = exp(2t); o1 = @formula(sigma ~ 1); oz = @formula(sigma ~ z); s2(t) = Dg(t[1] .+ t[2] .* z)
    fit(f...; data = d, kw...) = drm(bf(f...), Gaussian(); data, method = :REML, kw...)
    biv(a, b, r) = bf(mu1 = a, mu2 = b, sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = r)
    X2 = kron(Matrix(1.0I, 2, 2), X); Y2 = [y; y2]
    R2(t, r) = (c = DRModels.RHO_GUARD * tanh(r) * exp(t[1] + t[2]); [ex(t[1]) c; c ex(t[2])])
    function Sg(lc); L = [exp(lc[1]) 0; lc[2] exp(lc[3])]; return L * L'; end
    one(name, f, V; X = X, y = y) = (; name, f, V, X, y, k = size(X, 2))
    sdz(t) = Diagonal(exp.(t[1] .+ t[2] .* zg))
    return [
        one("fixed effects, sigma ~ z", () -> fit(@formula(y ~ x), oz), s2),
        one("(1 | g)", () -> fit(@formula(y ~ x + (1 | g)), o1), t -> ex(t[1]) * I + ex(t[2]) * J),
        one("(1 | g), sigma ~ z", () -> fit(@formula(y ~ x + (1 | g)), oz), t -> s2(t) + ex(t[3]) * J),
        one("(1 | g) + (1 | h)", () -> fit(@formula(y ~ x + (1 | g) + (1 | h)), o1), t -> ex(t[1]) * I + ex(t[2]) * J + ex(t[3]) * Jh),
        one("relmat", () -> fit(@formula(y ~ x + relmat(1 | g)), o1; K), t -> ex(t[1]) * I + ex(t[2]) * Zg * K * Zg'),
        one("relmat, L-BFGS search", () -> fit(@formula(y ~ x + relmat(1 | g)), o1; K, algorithm = :lbfgs), t -> ex(t[1]) * I + ex(t[2]) * Zg * K * Zg'),
        one("phylo(1 + x | sp)", () -> fit(@formula(y ~ x + phylo(1 + x | sp)), o1; data = dp, tree = phy),
            t -> (s = Diagonal(dp.x); ex(t[1]) * I + ex(t[2]) * Zp * Kp * Zp' + ex(t[3]) * s * Zp * Kp * Zp' * s); X = Xp, y = yp),
        one("meta_V", () -> fit(@formula(y ~ x + meta_V(vi)), o1), t -> Diagonal(vi) + ex(t[1]) * I),
        one("meta_V + (1 | g)", () -> fit(@formula(y ~ x + (1 | g) + meta_V(vi)), o1), t -> Diagonal(vi) + ex(t[1]) * I + ex(t[2]) * J),
        one("sd(g) ~ zg", () -> fit(@formula(y ~ x + (1 | g)), o1, @formula(sd(g) ~ zg)), t -> ex(t[1]) * I + sdz(t[2:3]) * J * sdz(t[2:3])),
        one("phylo, sd ~ zs, dense", () -> fit(@formula(y ~ x + phylo(1 | sp)), o1, @formula(sd(sp, phylogenetic) ~ zs); data = dp, tree = phy, algorithm = :lbfgs),
            t -> (s = Diagonal(exp.(t[2] .+ t[3] .* dp.zs)); ex(t[1]) * I + s * Zp * Kp * Zp' * s); X = Xp, y = yp),
        one("phylo, sd ~ zs, sparse", () -> fit(@formula(y ~ x + phylo(1 | sp)), o1, @formula(sd(sp, phylogenetic) ~ zs); data = dp, tree = phy, algorithm = :sparse),
            t -> (s = Diagonal(exp.(t[2] .+ t[3] .* dp.zs)); ex(t[1]) * I + s * Zp * Kp * Zp' * s); X = Xp, y = yp),
        one("two responses, fixed effects", () -> drm(biv(@formula(y1 ~ x), @formula(y2 ~ x), @formula(rho12 ~ 1)), Gaussian(); data = d, method = :REML),
            t -> kron(R2(t[1:2], t[3]), Matrix(1.0I, n, n)); X = X2, y = Y2),
        one("two responses, (1 | p | g)", () -> drm(biv(@formula(y1 ~ x + (1 | p | g)), @formula(y2 ~ x + (1 | p | g)), @formula(rho12 ~ 1)), Gaussian(); data = d, method = :REML),
            t -> kron(R2(t[1:2], t[3]), Matrix(1.0I, n, n)) + kron(Sg(t[4:6]), J); X = X2, y = Y2),
    ]
end

# Values captured in a `Core.Box` are shared by every call of a stored objective, so a call must not
# change them: a threaded profile runs several calls at once.
function _roa_boxes(x, seen = Base.IdSet{Any}())
    (x in seen) && return Any[]
    push!(seen, x)
    x isa Core.Box && return Any[x; (isdefined(x, :contents) ? _roa_boxes(x.contents, seen) : Any[])]
    (x isa DRModels._FitObjectiveGradient || startswith(string(nameof(typeof(x))), "#")) || return Any[]
    return reduce(vcat, (_roa_boxes(getfield(x, i), seen) for i in 1:nfields(x) if isdefined(x, i)); init = Any[])
end
_roa_contents(boxes) = [isdefined(b, :contents) && !(b.contents isa Function) ? deepcopy(b.contents) : nothing for b in boxes]

@testset "exact Gaussian REML fits use the restricted objective everywhere" begin
    part, parts = parse.(Int, split(get(ENV, "ROA_PART", "1/1"), "/"))      # to run the cases side by side
    for c in _roa_cases()[part:parts:end]
        @testset "$(c.name)" begin
            f = c.f(); th = copy(f.theta); k = c.k; p = length(th)
            dense(t) = _roa_restricted(c.V(t[k+1:end]), c.X, c.y, t[1:k])
            @test f.estim_method === :REML
            @test f.nll(th) ≈ -f.reml_loglik rtol = 1e-9
            @test abs(f.nll(th) + f.ml_loglik) > 1e-3                              # and not the ML one
            # the same function as the dense one, not only the same value at the estimate
            for s in 1:3
                t = th .+ 0.2 .* randn(MersenneTwister(s), p)
                @test f.nll(t) ≈ dense(t) rtol = 1e-7
            end
            H = ForwardDiff.hessian(dense, th); se = sqrt.(diag(inv(Symmetric(H))))
            @test maximum(abs.(DRModels.gradient(f)) .* se) < 1e-3
            @test DRModels.hessian(f) ≈ H rtol = 1e-3
            @test sqrt.(diag(vcov(f))) ≈ se rtol = 1e-3
            @test convergence_status(f) === :converged && check_drm(f).ok
            boxes = _roa_boxes(f.nll); before = _roa_contents(boxes)
            f.nll(th .+ 0.1)
            @test all(isequal.(_roa_contents(boxes), before))
            # `objective_at` moves the means to their GLS values
            lab = c.name[1:3] == "two" ? "sigma1" : "sigma"; t = copy(th); t[k+1] += 0.3
            t[1:k] = _roa_gls(c.V(t[k+1:end]), c.X, c.y)
            @test DRModels.objective_at(f; at = Dict("fixef:$lab:(Intercept)" => th[k+1] + 0.3)) ≈ dense(t) rtol = 1e-7
            # far outside the usable range: a large value or `Inf`, never an error or NaN
            for far in (-400.0, -40.0, 400.0)
                @test DRModels.objective_at(f; at = Dict("fixef:$lab:(Intercept)" => far)) > dense(t)
            end
        end
    end
end

@testset "REML fits with a phylogenetic effect on sigma (Laplace) do not pass for exact ones" begin
    rng = MersenneTwister(404); phy = random_balanced_tree(16; branch_length = 0.25)
    sp = repeat(1:16, inner = 6); L = cholesky(Symmetric(DRModels.sigma_phy_dense(phy; σ²_phy = 1.0))).L
    d = (; y = 1 .+ exp.(-0.5 .+ (0.7 .* (L * randn(rng, 16)))[sp]) .* randn(rng, 96), species = sp)
    f = drm(bf(@formula(y ~ 1), @formula(sigma ~ phylo(1 | species))), Gaussian(); data = d, tree = phy, method = :REML)
    # the sigma coefficients are integrated out of this criterion: it can not be evaluated at one
    @test_throws "integrated out" DRModels.objective_at(f; at = Dict("fixef:sigma:(Intercept)" => 0.1))
    # calling the stored objective gives the ML value, so its profile is an ML profile, and says so
    @test_logs (:warn, r"ML likelihood") match_mode = :any confint(f; method = :profile, parm = [:mu])
    @test_logs (:warn, r"ML likelihood") match_mode = :any DRModels.profile_curve(f, 1; npoints = 5)
    # a REML score that can not be computed is not replaced by the ML gradient
    w = f.nll
    g = DRModels._withnll(f, DRModels._FitObjectiveGradient(w.objective, (g, t) -> fill!(g, NaN), w.profile_objective), nothing)
    @test DRModels.gradient(g) ≈ DRModels.gradient(f) atol = 1e-3
end

@testset "profile intervals of a REML fit follow the restricted likelihood" begin
    # y ~ x, constant sigma: the restricted likelihood of log sigma is that of RSS / sigma^2 on n - p df
    rng = MersenneTwister(8); n = 15; x = randn(rng, n); y = x .+ randn(rng, n); X = [ones(n) x]
    f = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x), method = :REML)
    rss = sum(abs2, y - X * (X \ y)); half = Distributions.quantile(Distributions.Chisq(1), 0.95) / 2
    dev(l) = (n - 2) * (l - f.theta[3]) + rss / 2 * (exp(-2l) - exp(-2f.theta[3])) - half
    root(a, b) = (for _ in 1:80; c = (a + b) / 2; sign(dev(c)) == sign(dev(a)) ? (a = c) : (b = c); end; a)
    r = only(confint(f; method = :profile, parm = [:sigma]))
    @test [r.lower, r.upper] ≈ [root(f.theta[3] - 3, f.theta[3]), root(f.theta[3], f.theta[3] + 3)] rtol = 1e-4
end

@testset "REML profile intervals match drmTMB 0.9.0" begin
    m, _ = readdlm(joinpath(@__DIR__, "fixtures", "reml_profile", "data.csv"), ',', header = true)
    d = (y = Float64.(m[:, 1]), y2 = Float64.(m[:, 2]), x = Float64.(m[:, 3]), g = string.(m[:, 4]))
    f = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d, method = :REML)
    @test f.loglik ≈ -120.5258927 atol = 1e-6
    ci(f, p) = (r = only(confint(f; method = :profile, parm = [p])); [r.lower, r.upper])
    @test ci(f, :sigma) ≈ [-0.098894637, 0.26414353] atol = 1e-6
    # a dense calculation puts the upper end at 1.167854, so drmTMB's own search leaves about 2e-5
    @test exp.(ci(f, :resd)) ≈ [0.308243542, 1.16783200] atol = 1e-4
    b = drm(bf(mu1 = @formula(y ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)), sigma1 = @formula(sigma1 ~ 1),
               sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)), Gaussian(); data = d, method = :REML)
    @test b.loglik ≈ -236.1080572 atol = 1e-6
    @test ci(b, :sigma1) ≈ [-0.097258135, 0.26702529] atol = 1e-6
    @test ci(b, :sigma2) ≈ [-0.209479814, 0.15272266] atol = 1e-6
end
