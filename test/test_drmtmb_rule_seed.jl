using DRModels, Random, Test

# Totoro, R 4.6.1, pkgload::load_all on drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b.
# Same rows and formulas below, with the first missing row dropped by drmTMB.
# residuals(fit, type="quantile", seed=42, nsim=2) and simulate(fit, seed=42, nsim=2).
@testset "drmTMB residual and simulation streams" begin
    y = Union{Missing,Int}[missing, 0, 1, 3, 2, 4, 2, 0, 4]
    k = Union{Missing,Int}[missing, 1, 0, 4, 6, 2, 7, 8, 4]
    z = Union{Missing,Float64}[missing, 1, 2, 2, 3, 1, 4, 3, 4]
    data = (; y, k, f=8 .- k, z)
    p = drm(bf(@formula(y ~ 1)), Poisson(); data)
    b = drm(bf(@formula(cbind(k, f) ~ 1)), Binomial(); data)
    opts = (; rule=:drmtmb, seed=42, nsim=2)
    qr(fit; kwargs...) = residuals(fit; type=:quantile, opts..., kwargs...)

    @testset "Discrete residuals start each column at the next seed" begin
        for (fit, expected) in (
            (p, [-1.15617136494291 -1.50905227596979
                 -0.28199410254568 -0.30061815734983
                  0.60770808320221  0.48760027389751
                  0.33392938956251  0.24542532054643
                  1.37235806816674  1.20246397656055
                  0.11684824528698  0.13321620071942
                 -1.28334059467480 -1.32910710056197
                  1.12296375195048  1.29790520106399]),
            (b, [-1.84534149623614 -2.07348296229642
                 -2.68188319353908 -2.69139638841010
                 -0.14711017586776 -0.30797295865644
                  1.60998064474940  1.49560508395378
                 -1.25165848875707 -1.47993890102875
                  2.07626981745641  2.09273339603478
                  3.08174596589843  3.02249239134768
                 -0.25307753890668  0.00459470276336]))
            r = qr(fit)
            @test size(r) == (nobs(fit), 2) == (8, 2)
            @test r ≈ expected atol=1e-7 rtol=0
            @test r[:, 1] == qr(fit; nsim=1)
            @test r[:, 2] == qr(fit; nsim=1, seed=43)
            @test qr(fit; seed=42.9) == r
            @test qr(fit; seed=-7) == qr(fit; seed=-7)
        end
        @test qr(p; seed=-7)[1, 1] ≈ -1.70404571232327 atol=1e-7
        @test residuals(b; type=:pearson, rule=:drmtmb)[1] ≈ -2.12132034355964 atol=1e-7
        @test residuals(p; rule=:drmtmb) == residuals(p)
    end

    @testset "Zero weights hide the result without shifting the next draw" begin
        weighted = drm(bf(@formula(y ~ 1)), Poisson(); data=(; y=Int.(y[2:end])),
                       weights=[1,1,1,0,1,1,1,1])
        @test isequal(simulate(weighted; opts...).sim_1, [4,4,1,missing,2,2,3,0])
        @test all(ismissing, qr(weighted)[4, :])
        @test qr(weighted)[5, 2] ≈ 1.20246397656055 atol=1e-7
        @test ismissing(residuals(weighted; type=:pearson, rule=:drmtmb)[4])
    end

    @testset "Replicates continue on the same stream" begin
        @test simulate(p; opts...) == (sim_1=[4,4,1,3,2,2,3,0], sim_2=[2,3,2,3,4,1,2,4])
        @test simulate(b; opts...) == (sim_1=[6,6,3,5,5,4,5,2], sim_2=[5,5,4,5,6,3,4,6])
        # Exercise both large-count generators as well as the inversion paths.
        large = (; y=Int.(y[2:end]) .+ 40, k=Int.(k[2:end]) .+ 60, f=68 .- Int.(k[2:end]))
        pl = drm(bf(@formula(y ~ 1)), Poisson(); data=large)
        bl = drm(bf(@formula(cbind(k, f) ~ 1)), Binomial(); data=large)
        @test simulate(pl; opts...).sim_1 == [50,38,42,34,41,51,41,55]
        @test simulate(bl; opts...).sim_1 == [61,67,66,64,68,60,63,65]
        gauss = drm(bf(@formula(z ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
        gamma = drm(bf(@formula(z ~ 1), @formula(sigma ~ 1)), Gamma(); data)
        gaussian_draws = simulate(gauss; opts...)
        @test gaussian_draws.sim_1 ≈
            [4.03277814109232, 1.86864825098642, 2.90598990616072, 3.20756190256374,
             2.95198572585195, 2.38134918396851, 4.18993296790035, 2.39416797771035] atol=1e-7 rtol=0
        @test gaussian_draws.sim_2[1] ≈ 4.75666631584073 atol=1e-7 rtol=0
        @test simulate(gamma; opts...).sim_2 ≈
            [1.14451595369283, 0.91000100503356, 3.95584381798778, 3.45963916949775,
             3.32376218041148, 2.78944023407155, 3.44198353348717, 1.37773871738324] atol=1e-6 rtol=0
        @test qr(gamma)[1, 1] ≈ -1.47065823881724 atol=1e-6
        @test qr(gauss)[1, 1] ≈ -1.34164078648339 atol=1e-7 rtol=0
        @test qr(gauss)[:, 1] == qr(gauss)[:, 2]
        lognormal = drm(bf(@formula(z ~ 1), @formula(sigma ~ 1)), LogNormal(); data)
        nb = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), NegBinomial2(); data=(; y=3 .* y))
        @test simulate(lognormal; opts...).sim_1[1] ≈ 4.51890926362037 atol=1e-6
        @test qr(lognormal)[1, 1] ≈ -1.5260720952255 atol=1e-6
        @test simulate(nb; opts...).sim_1 == [9,1,5,4,1,1,13,14]
        @test qr(nb)[1, 1] ≈ -1.19250408557166 atol=1e-6
        for fit in (p, b, gauss, gamma, lognormal, nb)
            draws = simulate(fit; opts...)
            @test draws == simulate(fit; opts...)
            @test draws != simulate(fit; opts..., seed=43)
            @test simulate(fit; opts..., nsim=1) == (; sim_1=draws.sim_1)
        end
    end

    @testset "Grouped Gamma draws group effects before responses" begin
        g = repeat(1:6; inner=6)
        d = (; g=string.(g), y=repeat([1,2,1,4,5,3], 6) .* g)
        form = bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1))
        group = drm(form, Gamma(); data=d, marginal=:Laplace)
        draws = simulate(group; opts...)
        @test draws.sim_1[1:6:end] ≈ [32.632182970603, 10.5089068879528, 6.33706174651765,
            1.25703452885071, 4.57110449300766, 6.94836823351974] rtol=1e-5
        @test draws.sim_2[end] ≈ 3.82179948925454 rtol=1e-5
        @test qr(group)[1, 1] ≈ -1.35668165115289 atol=1e-5
        # Only the dropped row mentions group 0. It must not consume a normal.
        extra = (; g=["0"; d.g], y=[missing; d.y])
        dropped = drm(form, Gamma(); data=extra, marginal=:Laplace)
        @test simulate(dropped; opts...) == draws
        @test qr(dropped) == qr(group)
        @test simulate(group; opts...) == draws
    end

    @testset "Option checks and native defaults" begin
        for bad in (:other, "drmtmb", missing)
            @test_throws ArgumentError residuals(p; rule=bad)
            @test_throws ArgumentError simulate(p; rule=bad)
        end
        for bad in (true, "42", NaN, Inf, -Inf, 2^31, -2^31)
            @test_throws ArgumentError qr(p; seed=bad)
            @test_throws ArgumentError simulate(p; opts..., seed=bad)
        end
        for n in (false, true, 0, -1, 1.5)
            @test_throws ArgumentError qr(p; nsim=n)
            @test_throws ArgumentError simulate(p; opts..., nsim=n)
        end
        @test_throws ArgumentError qr(p; seed=typemax(Int32)-1)
        @test_throws ArgumentError qr(p; rng=MersenneTwister(1))
        @test_throws ArgumentError residuals(p; rule=:drmtmb, seed=42)
        @test_throws ArgumentError residuals(p; rule=:drmtmb, type=:unknown)
        @test_throws ArgumentError simulate(p; opts..., rng=MersenneTwister(1))
        @test_throws ArgumentError simulate(p; opts..., newdata=data)
        @test size(qr(p; seed=nothing)) == (8, 2)
        @test length(simulate(p; rule=:drmtmb).sim_1) == 8
        @test_throws ArgumentError simulate(p; seed=42)
        @test_throws ArgumentError residuals(p; type=:quantile, seed=42)
        @test residuals(p; rule=:native) == residuals(p)
        @test simulate(p; rule=:native, rng=MersenneTwister(2)) == simulate(p; rng=MersenneTwister(2))
        before = copy(Random.default_rng())
        qr(p)
        simulate(p; opts...)
        @test copy(Random.default_rng()) == before
    end
end
