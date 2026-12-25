# #1770: the sparse count routes scored the log mean clipped to ±30 but reported the slope
# (and curvature) of the unclipped likelihood. The value is now the likelihood at the
# supplied log mean, so value, slopes and curvature describe one function; the Gaussian
# location-scale leaf had the same mismatch in log sigma. The sparse dispersion routes
# also stored exp(log sigma) where they scored a limited one (D-268).

module Test1770SparseClipSlopes

using DRModels, Test, LinearAlgebra, SparseArrays, Random
import Distributions
const DR = DRModels

# Central difference in 1024-bit arithmetic of a function written from the density.
_fd(f, x) = setprecision(BigFloat, 1024) do
    h = big"1e-30"
    Float64((f(big(x) + h) - f(big(x) - h)) / 2h)
end
_nb2(y, η, logr) = setprecision(BigFloat, 1024) do
    r = exp(big(logr)); μ = exp(big(η))
    -(DR.loggamma(y + r) - DR.loggamma(r) - DR.loggamma(big(y) + 1) +
      y * log(μ) + r * log(r) - (y + r) * log(r + μ))
end

@testset "NB2 sparse kernels: log mean beyond ±30" begin
    ys = [0.0, 1.0, 3.0, 25.0]
    for logr in (-8.0, -0.7, 0.0, 3.1, 8.0), i in eachindex(ys),
        η in (-800.0, -45.0, -30.5, -2.0, 0.4, 30.5, 45.0, 800.0)
        r = exp(logr); y = ys[i]
        lc = [DR.loggamma(yy + r) - DR.loggamma(r) - DR.loggamma(yy + 1) for yy in ys]
        for (kind, size) in ((Val(:nb2_fixed), r), (Val(:nb2_hetero), fill(r, length(ys))))
            aux = (y = ys, size = size, lconst = lc)
            v, d1, d2, d3, nv, nd1, nd2 = DR._laplace_v123_nuisance(kind, aux, i, η)
            @test all(isfinite, (v, d1, d2, d3, nv, nd1, nd2))
            @test v ≈ Float64(_nb2(y, η, logr)) rtol = 1e-11 atol = 1e-10
            @test d1 ≈ _fd(x -> _nb2(y, x, logr), η) rtol = 1e-10 atol = 1e-10
            @test nv ≈ -2 * _fd(x -> _nb2(y, η, x), logr) rtol = 1e-9 atol = 1e-9
            @test DR._laplace_v123(kind, aux, i, η) == (v, d1, d2, d3)
            @test DR._laplace_value(kind, aux, i, η) == v
            @test DR._laplace_d12(kind, aux, i, η) == (d1, d2)
            @test DR._laplace_mean(kind, η) == exp(η)
        end
        aux = (y = ys, size = r, lconst = lc)
        # curvature, third derivative and the mixed terms: differences of the slopes above
        h = 1e-5
        s(e) = DR._laplace_v123_nuisance(Val(:nb2_fixed), aux, i, e)
        _, _, d2, d3, _, nd1, nd2 = s(η)
        @test d2 ≈ (s(η + h)[2] - s(η - h)[2]) / 2h rtol = 1e-6 atol = 1e-6
        @test d3 ≈ (s(η + h)[3] - s(η - h)[3]) / 2h rtol = 1e-6 atol = 1e-6
        @test nd1 ≈ (s(η + h)[5] - s(η - h)[5]) / 2h rtol = 1e-6 atol = 1e-6
        @test nd2 ≈ (s(η + h)[6] - s(η - h)[6]) / 2h rtol = 1e-6 atol = 1e-6
        @test DR._laplace_nuisance_value(Val(:nb2_fixed), aux, i, η) ≈ -0.5 * s(η)[5]
        @test DR._laplace_nuisance_d1(Val(:nb2_fixed), aux, i, η) ≈ -0.5 * nd1
        @test DR._laplace_nuisance_d2(Val(:nb2_fixed), aux, i, η) ≈ -0.5 * nd2
    end
    one_ = (y = [1.0], size = 1.0, lconst = [0.0])            # y = 1, size 1
    @test DR._laplace_value(Val(:nb2_fixed), one_, 1, -45.0) ≈ 45.0 rtol = 1e-12
    @test DR._laplace_value(Val(:nb2_fixed), one_, 1, 35.0) ≈ 35.0 rtol = 1e-12
end

# Laplace negative log-likelihood of independent Poisson groups, written out: one scalar
# mode per group by Newton steps from log(mean) scale.
function _poisson_groups_nll(y, eta0, g, sd)
    total = 0.0
    for k in unique(g)
        idx = findall(==(k), g)
        b = 0.0
        for _ in 1:200
            mu = exp.(eta0[idx] .+ b)
            step = (sum(mu .- y[idx]) + b / sd^2) / (sum(mu) + 1 / sd^2)
            b -= clamp(step, -1.0, 1.0)
        end
        eta = eta0[idx] .+ b
        total += sum(exp.(eta) .- y[idx] .* eta .+ DR.loggamma.(y[idx] .+ 1)) +
                 0.5 * b^2 / sd^2 + log(sd) + 0.5 * log(sum(exp.(eta)) + 1 / sd^2)
    end
    return total
end
_grad_fd(f, θ; h = 1e-5) = [(f(θ .+ h .* (eachindex(θ) .== k)) - f(θ .- h .* (eachindex(θ) .== k))) / 2h
                            for k in eachindex(θ)]

@testset "sparse Poisson routes: log mean beyond ±30" begin
    g = repeat(1:3, inner = 3)
    x = repeat([0.0, 1.0, 2.0], 3)
    X = hcat(ones(9), x)
    lf(y) = [DR._logfactorial(round(Int, yi)) for yi in y]
    Q = sparse(1.0I, 3, 3)
    # Rows at log mean -40 (far below) and, for the large counts, at about 32 (above).
    low = Float64[2, 1, 0, 3, 0, 0, 1, 2, 0]
    high = round.(exp.(32.0 .+ 0.1 .* x))
    @testset "one intercept, start $(θ[1])" for (y, θ) in ((low, [-40.0, 0.5, log(0.6)]),
                                                       (high, [31.9, 0.1, log(0.6)]))
        f(t) = DR._poisson_phylo_laplace_fg(y, X, g, Q, 0.0, lf(y), t; grad = false,
                                            newton_maxiter = 400)[1]
        v, gr, _, ok = DR._poisson_phylo_laplace_fg(y, X, g, Q, 0.0, lf(y), θ; grad = true,
                                                    newton_maxiter = 400)
        @test ok
        # At a count of 1e14 the terms are of size 1e15 each, so rounding alone is of order 1.
        rounding = 4 * eps(sum(abs, y .* (X * θ[1:2])))
        @test v ≈ _poisson_groups_nll(y, X * θ[1:2], g, exp(θ[3])) atol = max(1e-6, rounding)
        y === low && @test gr ≈ _grad_fd(f, θ) rtol = 1e-6
    end
    @testset "two crossed intercepts" begin
        y = Float64[2, 1, 0, 3, 0, 0, 1, 2, 0]
        h_ = repeat(1:3, 3)
        θ = [-40.0, 0.5, log(0.6), log(0.4)]
        fg(t; kw...) = DR._poisson_crossed_laplace_fg(y, X, g, 3, h_, 3, lf(y), t;
                                                      newton_maxiter = 400, kw...)
        v, gr, b, ok = fg(θ; grad = true)
        @test ok
        eta = X * θ[1:2] .+ b[g] .+ b[3 .+ h_]
        Z = [j <= 3 ? Float64(g[i] == j) : Float64(h_[i] == j - 3) for i in 1:9, j in 1:6]
        P = Diagonal(vcat(fill(exp(-2θ[3]), 3), fill(exp(-2θ[4]), 3)))
        ref = sum(exp.(eta) .- y .* eta .+ lf(y)) + 0.5 * dot(b, P * b) + 3θ[3] + 3θ[4] +
              0.5 * logdet(Symmetric(Z' * Diagonal(exp.(eta)) * Z + P))
        @test v ≈ ref rtol = 1e-10
        @test gr ≈ _grad_fd(t -> fg(t; grad = false)[1], θ) rtol = 1e-6
    end
end

@testset "NB2 sparse route: log mean beyond ±30" begin
    y = Float64[2, 1, 0, 3, 0, 0, 1, 2, 0]
    g = repeat(1:3, inner = 3)
    X = hcat(ones(9), repeat([0.0, 1.0, 2.0], 3))
    aux_from, _, _ = DR._nb2_laplace_setup(y, X)
    fg(t; kw...) = DR._phylo_mean_laplace_nuisance_fg(Val(:nb2_fixed), aux_from, 9, X, g,
        sparse(1.0I, 3, 3), 0.0, t; newton_tol = 1e-10, newton_maxiter = 400, kw...)
    θ = [-40.0, 0.5, -0.3, log(0.6)]
    _, gr, _, ok = fg(θ; grad = true)
    @test ok
    @test gr ≈ _grad_fd(t -> fg(t; grad = false)[1], θ) rtol = 1e-6
end

@testset "Gaussian location-scale leaf: log sigma beyond ±30" begin
    kind = Val(:gaussian_mean)
    ref(y, η, ψ) = setprecision(BigFloat, 1024) do
        big(ψ) + (big(y) - η)^2 * exp(-2 * big(ψ)) / 2 + log(2 * big(π)) / 2
    end
    for (y, η) in ((1.0, 0.4), (-2.0, 3.0)), ψ in (-40.0, -31.0, -1.2, 0.0, 2.0, 31.0, 40.0)
        @test DR._ls_nll(kind, y, η, ψ) ≈ Float64(ref(y, η, ψ)) rtol = 1e-12
        gη, gψ = DR._ls_grad(kind, y, η, ψ)
        @test gη ≈ _fd(t -> ref(y, t, ψ), η) rtol = 1e-10
        @test gψ ≈ _fd(t -> ref(y, η, t), ψ) rtol = 1e-10
        hηη, hηψ, hψψ = DR._ls_hess(kind, y, η, ψ)
        e = exp(-2ψ); r = y - η
        @test hηη ≈ e rtol = 1e-12
        @test hηψ ≈ 2r * e rtol = 1e-12
        @test hψψ ≈ 2r^2 * e rtol = 1e-12
    end
end

@testset "stored sigma is the scored one on the sparse NB2 route" begin
    # Counts with less spread than a Poisson: log sigma runs past its limit of -4.
    g = repeat(1:12, inner = 12)
    y = Float64.(4 .+ mod.(1:length(g), 3))
    C = Matrix(1.0I, 12, 12)
    fit = drm(bf(@formula(y ~ 1 + relmat(1 | g)), @formula(sigma ~ 1)), NegBinomial2();
              data = (; y, g), K = C, se = false)
    @test only(coef(fit, :sigma)) < -4.0
    @test all(==(exp(-4.0)), sigma(fit))
end

@testset "stored sigma is the scored one on the sparse NB2 `sd(...)` routes" begin
    # Counts with less spread than a Poisson again. Three fitters: one structured field with an SD
    # formula; an intercept-and-slope block; two fields.
    g = repeat(1:12, inner = 12)
    y = Float64.(4 .+ mod.(1:length(g), 3))
    x = repeat([-1.0, -0.5, 0.5, 1.0], 36)
    z = Float64.(isodd.(g))
    data = (; y, x, z, g)
    C = Matrix(1.0I, 12, 12)
    s1 = @formula(sigma ~ 1)
    sd0(v) = v === :animal ? @formula(sd(g, animal, coef(intercept)) ~ z) :
                             @formula(sd(g, relmat, coef(intercept)) ~ z)
    routes = (
        "animal(1 | g)" => (bf(@formula(y ~ 1 + animal(1 | g)), s1,
                               @formula(sd(g, animal) ~ z)), (; A = C)),
        "relmat(1 | g)" => (bf(@formula(y ~ 1 + relmat(1 | g)), s1,
                               @formula(sd(g, relmat) ~ z)), (; K = C)),
        "animal(1 + x | g)" => (bf(@formula(y ~ x + animal(1 + x | g)), s1, sd0(:animal),
                                   @formula(sd(g, animal, coef(x)) ~ z)), (; A = C)),
        "relmat(1 + x | g)" => (bf(@formula(y ~ x + relmat(1 + x | g)), s1, sd0(:relmat),
                                   @formula(sd(g, relmat, coef(x)) ~ z)), (; K = C)),
        "(1 | g) + (0 + x | g)" => (bf(@formula(y ~ x + (1 | g) + (0 + x | g)), s1,
                                       @formula(sd(g, coef(intercept)) ~ z),
                                       @formula(sd(g, coef(x)) ~ z)), (;)))
    @testset "$name" for (name, (f, kw)) in routes
        fit = drm(f, NegBinomial2(); data, kw..., se = false)
        @test only(coef(fit, :sigma)) < -4.0
        @test all(==(exp(-4.0)), sigma(fit))
        name == "(1 | g) + (0 + x | g)" || continue
        # This route's own simulator reads the coefficient: it must draw at the scored sigma, so
        # moving the coefficient along the flat part to the limit leaves the draws alone.
        sims() = simulate(fit; nsim = 20, rng = MersenneTwister(1770), data)
        before = sims()
        fit.theta[last(fit.blocks[2])] .= -4.0
        @test before == sims()
    end
end

end # module
