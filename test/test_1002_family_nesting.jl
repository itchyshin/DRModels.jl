# #1002: `lrtest`, `anova` and `lrt_boundary` returned a p-value for two fits from
# different, non-nested families (a Gaussian fit against a LogNormal fit on the same rows).
# They now refuse such a pair and keep every pair where the reduced family is a special
# case of the full one.
using DRModels
using Test, Random, Logging
import Distributions

@testset "#1002 lrtest / lrt_boundary and the family of the two fits" begin
    quiet(f) = with_logger(f, NullLogger())
    rng = MersenneTwister(1002)
    n = 150
    x = randn(rng, n)
    verbs = ((r, f) -> lrtest(r, f), (r, f) -> DRModels.anova(r, f),
             (r, f) -> lrt_boundary(f, r))

    function refused(r, f)
        for verb in verbs
            err = try
                quiet(() -> verb(r, f)); nothing
            catch e
                e
            end
            @test err isa ArgumentError
            err isa ArgumentError || continue
            msg = sprint(showerror, err)
            @test occursin("different families", msg)
            @test occursin("not nested", msg)
        end
    end
    function accepted(r, f)
        for verb in verbs
            t = quiet(() -> verb(r, f))
            @test isfinite(t.statistic)
            @test 0 <= t.pvalue <= 1
            # a nested full model cannot fit worse, up to optimiser tolerance
            @test t.statistic > -1e-2
        end
    end

    # positive continuous data
    yp = exp.(0.2 .+ 0.3 .* x .+ 0.3 .* randn(rng, n))
    dp = (; y = yp, x)
    gauss = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = dp))
    lognorm = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ x)), LogNormal(); data = dp))
    gamma0 = quiet(() -> drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gamma(); data = dp))
    gamma1 = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gamma(); data = dp))
    tweedie = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)),
                              Tweedie(); data = dp))

    @testset "non-nested families are refused" begin
        refused(gauss, lognorm)          # the pair in the issue
        refused(gamma0, lognorm)
        refused(gauss, tweedie)
        err = try lrtest(gauss, lognorm); nothing catch e; e end
        msg = sprint(showerror, err)
        @test occursin("Gaussian", msg) && occursin("LogNormal", msg)
        @test occursin("aic", msg)
    end

    @testset "the same family is not affected" begin
        accepted(gamma0, gamma1)
    end

    @testset "nested families are kept" begin
        accepted(gamma1, tweedie)                                   # Gamma in Tweedie

        yg = 0.3 .+ 0.5 .* x .+ 0.8 .* randn(rng, n)
        dg = (; y = yg, x)
        g = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = dg))
        st = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)),
                             Student(); data = dg))
        sn = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)),
                             SkewNormal(); data = dg))
        accepted(g, st)                                             # Gaussian in Student
        accepted(g, sn)                                             # Gaussian in SkewNormal

        yc = Float64.(rand.(rng, Distributions.Poisson.(exp.(0.4 .+ 0.3 .* x))))
        dc = (; y = yc, x)
        po = quiet(() -> drm(bf(@formula(y ~ x)), Poisson(); data = dc))
        nb = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), NegBinomial2(); data = dc))
        accepted(po, nb)                                            # Poisson in NegBinomial2
        keep = yc .> 0
        dt = (; y = yc[keep], x = x[keep])
        tp = quiet(() -> drm(bf(@formula(y ~ x)), TruncatedPoisson(); data = dt))
        tnb = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)),
                              TruncatedNegBinomial2(); data = dt))
        accepted(tp, tnb)                           # TruncatedPoisson in TruncatedNegBinomial2
        # A truncated and an untruncated count model are not nested.
        po_t = quiet(() -> drm(bf(@formula(y ~ 1)), Poisson(); data = dt))
        refused(po_t, tp)

        p = 1 ./ (1 .+ exp.(-(0.2 .+ 0.6 .* x)))
        s = Float64.(rand.(rng, Distributions.Binomial.(12, p)))
        fl = 12 .- s
        db = (; s, fl, x)
        bi = quiet(() -> drm(bf(@formula(cbind(s, fl) ~ x)), DRModels.Binomial(); data = db))
        bb = quiet(() -> drm(bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1)),
                             BetaBinomial(); data = db))
        accepted(bi, bb)                                            # Binomial in BetaBinomial
        # BetaBinomial has the logit link only.
        bip = quiet(() -> drm(bf(@formula(cbind(s, fl) ~ x)), DRModels.Binomial(:probit); data = db))
        refused(bip, bb)
        msg = try quiet(() -> lrtest(bip, bb)); "" catch e; sprint(showerror, e) end
        @test occursin("BetaBinomial (the full fit) uses the logit link", msg)
        @test occursin("reduced Binomial fit uses the probit link", msg)
        @test occursin("Refit the Binomial with the logit link", msg)
        @test !occursin("special case", msg)

        mu = 1 ./ (1 .+ exp.(-(0.1 .+ 0.5 .* x)))
        yb = clamp.(rand.(rng, Distributions.Beta.(mu .* 8, (1 .- mu) .* 8)), 1e-4, 1 - 1e-4)
        dbt = (; y = yb, x)
        be = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Beta(); data = dbt))
        zob = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(zoi ~ 1),
                                 @formula(coi ~ 1)), ZeroOneBeta(); data = dbt))
        accepted(be, zob)                                           # Beta in ZeroOneBeta
    end

    @testset "direction" begin
        N = DRModels._family_nested
        @test N(Gaussian(), Student()) && !N(Student(), Gaussian())
        @test N(Poisson(), NegBinomial2()) && !N(NegBinomial2(), Poisson())
        @test !N(Gaussian(), LogNormal()) && !N(LogNormal(), Gaussian())
        @test !N(Poisson(), Tweedie()) && !N(Gaussian(), Gamma())
        # A swapped nested pair says which way the nesting runs.
        yg = 0.3 .+ 0.5 .* x .+ 0.8 .* randn(rng, n)
        dg = (; y = yg, x)
        st0 = quiet(() -> drm(bf(@formula(y ~ 1), @formula(sigma ~ 1), @formula(nu ~ 1)),
                              Student(); data = dg))
        g2 = quiet(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = dg))
        err = try quiet(() -> lrtest(st0, g2)); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("other way", sprint(showerror, err))
    end
end
