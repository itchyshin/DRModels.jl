# Visualization data providers: parameter_surface (2-D profile deviance grid)
# and corpairs_data (between-response correlation summary). Backend-free — we
# test the numbers a plot would consume, mirroring drmTMB's plot_* helpers.
using DRModels
using Test, Random

@testset "visualization data providers" begin
    @testset "profile_curve — 1-D profile diagnostic data" begin
        Random.seed!(20260604)
        n = 300
        x = randn(n)
        y = 0.2 .+ 0.8 .* x .+ 0.6 .* randn(n)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data=(; y, x))
        curve = profile_curve(fit, 2; npoints=21, span=2.5)
        @test length(curve.x) == 21
        @test length(curve.deviance) == 21
        @test curve.param === :mu
        @test curve.coef == "x"
        @test curve.estimate in curve.x
        @test curve.cutoff > 0
        @test all(curve.deviance .>= -1e-8)
        @test minimum(curve.deviance) ≤ 1e-8
        @test curve.deviance[1] > 1.0 && curve.deviance[end] > 1.0
    end

    @testset "parameter_surface — 2-D profile deviance grid" begin
        Random.seed!(20260601)
        n = 300
        x = randn(n)
        y = 1.0 .+ 0.6 .* x .+ 0.5 .* randn(n)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data=(; y, x))
        # profile the two mean coefficients (intercept = 1, slope = 2) over the σ nuisance
        surf = parameter_surface(fit, 1, 2; npoints=11, span=2.5)
        @test length(surf.x) == 11 && length(surf.y) == 11
        @test size(surf.z) == (11, 11)
        @test all(surf.z .>= -1e-6)            # profile deviance is non-negative
        @test minimum(surf.z) < 0.3            # ~0 near the MLE (grid straddles θ̂)
        # the estimate sits inside the grid span
        @test surf.x[1] < coef(fit)[1] < surf.x[end]
        @test surf.y[1] < coef(fit)[2] < surf.y[end]
        # corners (≈ span·se away in both) should be well above the χ²₂ 95% level
        @test surf.z[1, 1] > 1.0 && surf.z[end, end] > 1.0
    end

    @testset "parameter_surface — bad indices error" begin
        Random.seed!(20260602)
        n = 100
        x = randn(n)
        y = 0.5 .+ x .+ randn(n)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data=(; y, x))
        @test_throws ArgumentError parameter_surface(fit, 1, 1)     # not distinct
        @test_throws ArgumentError parameter_surface(fit, 1, 99)    # out of range
        @test_throws ArgumentError profile_curve(fit, 99)
    end

    @testset "corpairs_data — bivariate constant vs univariate empty" begin
        Random.seed!(20260603)
        n = 500
        x = randn(n)
        z1 = randn(n)
        z2 = randn(n)
        ρ = 0.4
        e1 = 0.6 .* z1
        e2 = 0.7 .* (ρ .* z1 .+ sqrt(1 - ρ^2) .* z2)
        y = 0.3 .+ 0.5 .* x .+ e1
        y2 = -0.1 .+ 0.2 .* x .+ e2
        bfit = drm(
            bf(;
                mu1=@formula(y ~ x),
                mu2=@formula(y2 ~ x),
                sigma1=@formula(sigma1 ~ 1),
                sigma2=@formula(sigma2 ~ 1),
                rho12=@formula(rho12 ~ 1)
            ),
            Gaussian();
            data=(; y, y2, x),
        )
        cd = corpairs_data(bfit)
        @test cd.constant
        @test length(cd.rho) == n
        @test cd.rho[1] ≈ ρ atol = 0.12

        ufit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data=(; y, x))
        @test isempty(corpairs_data(ufit).rho)
    end
end

# worm_data / qq_data / centile_data vs drmTMB 0.9.0 (lane plots-1204n; Refs #1689).
# Fixtures: test/fixtures/adequacy_plots (README). Gaussian quantile residuals are
# deterministic, so every realization is compared. atol = 1e-3 is the existing
# Julia-vs-drmTMB fit-parity tolerance (test_parity_*.jl); grid x values and the
# ppoints/qnorm abscissa are exact up to floating point.
using DelimitedFiles: readdlm
@testset "worm/qq/centile data vs drmTMB (#1689)" begin
    dir = joinpath(@__DIR__, "fixtures", "adequacy_plots")
    readcsv(f) = (r = readdlm(joinpath(dir, f), ','; header=true);
                  Dict(Symbol(strip(h, '"')) => Float64.(r[1][:, j]) for (j, h) in enumerate(r[2])))
    d1 = readcsv("data.csv")
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data=(; y=d1[:y], x=d1[:x]))
    @test coef(fit, :mu) ≈ [0.5532539860, 0.7345589598] atol = 1e-3

    rq = readcsv("qq_data.csv")
    w = worm_data(fit; seed=1, nsim=3)
    q = qq_data(fit; seed=1, nsim=3)
    @test w.kind === :worm && q.kind === :qq
    @test w.sim == Int.(rq[:sim]) && w.rank == Int.(rq[:rank])
    @test w.theoretical ≈ rq[:theoretical]
    @test w.sample ≈ rq[:sample] atol = 1e-3
    @test w.deviation ≈ rq[:deviation] atol = 1e-3
    @test q.sample == w.sample && q.deviation == w.deviation
    @test DRModels._ppoints(5) ≈ ((1:5) .- 3 / 8) ./ (5 + 1 - 3 / 4)   # m <= 10 branch
    @test_throws ArgumentError worm_data(fit; response=1)
    @test_throws ArgumentError qq_data(fit; nsim=0)

    rc = readcsv("centile_data.csv")
    c = centile_data(fit, (; y=d1[:y], x=d1[:x]); covariate=:x)
    @test c.kind === :centile && c.covariate === :x && isempty(keys(c.reference))
    @test c.x ≈ rc[:x]          # 60 unique x <= n = 100: the sorted unique values
    @test c.prob == rc[:prob]
    @test c.value ≈ rc[:value] atol = 1e-3
    @test_throws ArgumentError centile_data(fit, (; y=d1[:y], x=d1[:x]); covariate=:nope)
    @test_throws ArgumentError centile_data(fit, (; y=d1[:y], x=d1[:x]); covariate=:x, prob=[0.0, 0.5])

    d2 = readcsv("data2.csv")
    data2 = (; y=d2[:y], x=d2[:x], z=d2[:z])
    fit2 = drm(bf(@formula(y ~ x + z), @formula(sigma ~ x)), Gaussian(); data=data2)
    @test vcat(coef(fit2, :mu), coef(fit2, :sigma)) ≈
          [0.9688436969, 0.4476987918, -0.1211589261, -0.2894610089, 0.3519553618] atol = 1e-3
    rc2 = readcsv("centile_data2.csv")
    c2 = centile_data(fit2, data2; covariate="x", n=25)
    @test c2.x ≈ rc2[:x]        # 80 unique x > n = 25: an equally spaced range
    @test c2.reference.z ≈ rc2[:z][1]
    @test c2.prob == rc2[:prob]
    @test c2.value ≈ rc2[:value] atol = 1e-3
    rq2 = readcsv("qq_data2.csv")
    w2 = worm_data(fit2)
    @test w2.theoretical ≈ rq2[:theoretical]
    @test w2.deviation ≈ rq2[:deviation] atol = 1e-3

    # 11 Dec audit: a one-point grid over a covariate with more than one value threw
    # (`range(a, b; length = 1)`). drmTMB uses seq(min, max, length.out = 1), the lower endpoint.
    c1 = centile_data(fit2, data2; covariate=:x, n=1, prob=[0.5])
    @test c1.x == [minimum(data2.x)]
    @test length(c1.value) == 1 && isfinite(c1.value[1])
    @test DRModels._centile_focal_values([3.0, 1.0, 2.0], 1) == [1.0]
    @test DRModels._centile_focal_values([2.0, 2.0], 1) == [2.0]            # one unique value: as before
    @test DRModels._centile_focal_values([3.0, 1.0, 2.0], 2) == [1.0, 3.0]  # n >= 2: as before
    # drmTMB's predict(type = "quantile") refuses an empty `prob`.
    @test_throws ArgumentError centile_data(fit2, data2; covariate=:x, prob=Float64[])

    # The known sampling variance is not part of `sigma`, so meta_V centiles would be too narrow.
    dm = merge(data2, (; v=fill(0.5, 80)))
    fm = drm(bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data=dm)
    err = try centile_data(fm, dm; covariate=:x); nothing catch e; e end
    @test err isa ArgumentError && occursin("meta_V", err.msg)
    # Families other than Gaussian and Student are refused by name.
    dp = (; y=round.(Int, exp.(clamp.(data2.x, -1, 1))), x=data2.x)
    @test_throws ArgumentError centile_data(drm(bf(@formula(y ~ x)), Poisson(); data=dp), dp; covariate=:x)
    # Student centiles: mu + sigma * t_nu quantile.
    ft = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data=data2)
    ct = centile_data(ft, data2; covariate=:x, prob=[0.5, 0.9], n=3)
    pt = predict_parameters(ft, (; x=ct.x[1:3]))
    @test ct.value[1:3] ≈ pt[:mu]
    @test ct.value[4:6] ≈ pt[:mu] .+ pt[:sigma] .* DRModels.Distributions.quantile.(
        DRModels.Distributions.TDist.(pt[:nu]), 0.9)
end

# What the Makie extension draws from the tables above, checked without Makie.
@testset "worm/qq envelope and centile curves" begin
    # Realization 1 has two finite residuals, realization 2 has three. drmTMB's rule: x from the
    # first realization that has the rank, min and max over those that have it.
    d = (; sim=[1, 1, 2, 2, 2], rank=[1, 2, 1, 2, 3],
         theoretical=[-0.6, 0.6, -0.9, 0.0, 0.9], sample=[-1.0, 0.4, -0.5, 0.1, 1.2])
    e = DRModels._adequacy_envelope(d, d.sample)
    @test e.x == [-0.6, 0.6, 0.9]
    @test e.lo == [-1.0, 0.1, 1.2]
    @test e.hi == [-0.5, 0.4, 1.2]
    c = (; x=repeat([1.0, 2.0], 3), prob=repeat([0.9, 0.5, 0.5]; inner=2),
         value=[5.0, 6.0, 3.0, 4.0, 3.0, 4.0])
    @test DRModels._centile_curves(c) ==
          [(; prob=0.5, x=[1.0, 2.0], value=[3.0, 4.0]), (; prob=0.9, x=[1.0, 2.0], value=[5.0, 6.0])]
end
