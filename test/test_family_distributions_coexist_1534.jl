# Issue #1534: `using DRModels, Distributions` must allow unqualified family/distribution
# names for Poisson, Gamma, Beta, LogNormal, SkewNormal, and Binomial() → drm (default logit).
#
# The `using` stays inside this module. `runtests.jl` includes every shard file
# into Main, and a top-level `using Distributions` makes `Binomial` ambiguous
# with `DRModels.Binomial` for every later file in the process
# (`test_fixed_priors.jl`).

module TestFamilyDistributionsCoexist1534

using DRModels, Distributions, Random, Test

@testset "DRModels + Distributions family constructors (#1534)" begin
  Random.seed!(26)
  n = 80
  x = randn(n)
  y = Float64[rand(Distributions.Poisson(exp(0.2 + 0.5 * xi))) for xi in x]

  @testset "unqualified Poisson/Gamma/Beta/LogNormal resolve and simulate" begin
    @test rand(Poisson(2.0)) isa Integer
    @test Poisson() isa Poisson
    @test Gamma() isa Gamma
    @test Beta() isa Beta
    @test LogNormal() isa LogNormal
  end

  @testset "drm fixed-effect Poisson with shared name" begin
    fit = drm(bf(@formula(y ~ x)), Poisson(); data = (; y, x))
    @test fit.family isa Poisson
    @test is_converged(fit)
    @test coef(fit, :mu) isa AbstractVector
  end

  @testset "SkewNormal is the shared family marker too" begin
    @test SkewNormal() isa SkewNormal
    @test SkewNormal === Distributions.SkewNormal
    Random.seed!(27)
    ys = 0.3 .+ 0.5 .* x .+ rand(SkewNormal(0, 1, 3), n)
    fit = drm(bf(@formula(ys ~ x)), SkewNormal(); data = (; ys, x))
    @test fit.family isa SkewNormal
    @test is_converged(fit)
    @test_throws "carries its own parameter values" drm(bf(@formula(ys ~ x)), SkewNormal(0, 1, 3); data = (; ys, x))
  end

  @testset "Binomial: Distributions.Binomial() for drm (logit)" begin
    yb = rand(Distributions.Binomial(1, 0.4), n)
    fit = drm(bf(@formula(yb ~ x)), Distributions.Binomial(); data = (; yb, x))
    @test fit.family isa DRModels.Binomial
    @test fit.family.link === :logit
  end

  @testset "Binomial probit via DRModels.Binomial when Distributions is loaded" begin
    yb = rand(Distributions.Binomial(1, 0.4), n)
    fit = drm(bf(@formula(yb ~ x)), DRModels.Binomial(link = :probit); data = (; yb, x))
    @test fit.family.link === :probit
  end

  @testset "a family object with its own parameters is refused" begin
    d = (; y, x)
    f = bf(@formula(y ~ x))
    for fam in (Poisson(3.0), Gamma(2, 5), Beta(2, 2), LogNormal(1, 1), Distributions.Binomial(10, 0.3))
      err = try drm(f, fam; data = d); nothing catch e; e end
      @test err isa ArgumentError
      @test occursin("carries its own parameter values", sprint(showerror, err))
    end
    f2 = bf(mu1 = @formula(y ~ x), mu2 = @formula(x ~ 1))
    @test_throws "carries its own parameter values" drm(f2, (Poisson(3.0), Gaussian()); data = d)
    @test_throws "carries its own parameter values" drm(f2, LogNormal(1, 1); data = d)
    # values equal to the defaults are the plain marker
    @test coef(drm(f, Poisson(1); data = d), :mu) == coef(drm(f, Poisson(); data = d), :mu)
  end

  @testset "Distributions.Binomial() passes `link`, `se` and `control` on" begin
    yb = rand(Distributions.Binomial(1, 0.4), n)
    d = (; yb, x)
    f = bf(@formula(yb ~ x))
    a = drm(f, Distributions.Binomial(); data = d, link = :probit, control = DRMControl(se = false))
    b = drm(f, DRModels.Binomial(link = :probit); data = d, control = DRMControl(se = false))
    @test a.family === b.family
    @test coef(a, :mu) == coef(b, :mu)
    @test all(isnan, a.vcov)
  end

  @testset "bivariate LogNormal keeps its own fitted and simulate methods" begin
    e1 = randn(n); e2 = 0.5 .* e1 .+ randn(n)
    d = (; y1 = exp.(0.2 .+ 0.3 .* x .+ 0.4 .* e1), y2 = exp.(0.1 .- 0.2 .* x .+ 0.5 .* e2), x)
    fit = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x)), LogNormal(); data = d)
    @test fit.family isa LogNormal
    @test fitted(fit)[:mu1] ≈ exp.(fit.means[:mu1] .+ fit.scales[:sigma1] .^ 2 ./ 2)
    s = simulate(fit; rng = Random.Xoshiro(1))
    @test all(>(0), s[:mu1]) && all(>(0), s[:mu2])
  end
end

end # module TestFamilyDistributionsCoexist1534
