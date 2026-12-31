# refs #936, #1649: a predictor with a large mean and a small spread (`year`, not centred)
# makes the raw Hessian look singular, because its smallest to largest eigenvalue ratio
# depends on units and origin. The fit is ordinary, so there is nothing to warn about.
using DRModels
using Test, LinearAlgebra, Logging, Random
import Distributions

@testset "an uncentred predictor is not a singular Hessian (#936)" begin
    singular(logs) = [r for r in logs if occursin("numerically singular", string(r.message))]
    function fitted_with_logs(form, fam, data)
        logger = Test.TestLogger(min_level = Logging.Warn)
        fit = with_logger(() -> drm(form, fam; data), logger)
        return fit, singular(logger.logs)
    end
    rng = MersenneTwister(1649)
    n = 240
    g = repeat(1:24, 10)
    year = Float64.(rand(rng, 1990:2020, n))
    eta = 0.6 .+ 0.02 .* (year .- 2005) .+ (0.5 .* randn(rng, 24))[g]
    y = eta .+ 0.7 .* randn(rng, n)
    d = (; g, year, y, centred = year .- 2005, pos = exp.(y),
         count = [rand(rng, Distributions.Poisson(exp(e))) for e in eta],
         bin = [rand(rng) < 1 / (1 + exp(0.6 - e)) ? 1 : 0 for e in eta],
         copy = year .+ 1e-6 .* randn(rng, n),
         big = 1e4 .* year, bigcopy = 1e4 .* year .+ 0.1 .* randn(rng, n))

    @testset "$(nameof(typeof(fam)))" for (fam, raw, centred) in (
            (Gaussian(), bf(@formula(y ~ year)), bf(@formula(y ~ centred))),
            (Gaussian(), bf(@formula(y ~ year + (1 | g))), bf(@formula(y ~ centred + (1 | g)))),
            (Gaussian(), bf(@formula(y ~ year), @formula(sigma ~ year)),
             bf(@formula(y ~ centred), @formula(sigma ~ centred))),
            # The fixed-effect fit that starts this route flagged the slant because of `year`.
            (SkewNormal(), bf(@formula(y ~ year + (1 | g))), bf(@formula(y ~ centred + (1 | g)))),
            (Gamma(), bf(@formula(pos ~ year)), bf(@formula(pos ~ centred))),
            (Poisson(), bf(@formula(count ~ year + (1 | g))), bf(@formula(count ~ centred + (1 | g)))),
            (Binomial(), bf(@formula(bin ~ year)), bf(@formula(bin ~ centred))))
        fit, warned = fitted_with_logs(raw, fam, d)
        @test isempty(warned)
        @test is_converged(fit)
        # The same model as with the centred predictor: same slope and same slope SE.
        ref, _ = fitted_with_logs(centred, fam, d)
        @test stderror(fit)[2] ≈ stderror(ref)[2] rtol = 1e-4
    end

    @testset "a real singular Hessian still warns" begin
        # Two predictors that cannot be told apart, in ordinary and in large units.
        for (form, fam) in ((bf(@formula(y ~ year + copy)), Gaussian()),
                            (bf(@formula(count ~ year + copy)), Poisson()),
                            (bf(@formula(y ~ big + bigcopy)), Gaussian()))
            _, warned = fitted_with_logs(form, fam, d)
            @test length(warned) == 1
        end
        # A variance boundary beside an uncentred predictor: no overdispersion to estimate.
        under = merge(d, (; count = [2 + mod(i, 2) for i in 1:n]))
        fit, warned = fitted_with_logs(bf(@formula(count ~ year)), NegBinomial2(), under)
        @test length(warned) == 1 && isnan(stderror(fit)[3])
    end

    @testset "the guard itself" begin
        X = hcat(ones(n), year)
        H = X' * X
        V = @test_logs DRModels._vcov_from_hessian(H)
        T = [1.0 -2005.0; 0.0 1.0]      # (1, centred) = (1, year) * T
        @test V ≈ T * inv(T' * H * T) * T' rtol = 1e-6
        X3 = hcat(X, year .+ 1e-6 .* randn(rng, n))
        @test_logs (:warn, r"numerically singular") DRModels._vcov_from_hessian(X3' * X3)
        # A saddle is not hidden by the rescaling.
        S = [1.0 1.0; 1.0 0.9]
        @test all(isnan, @test_logs (:warn, r"not positive definite") DRModels._vcov_from_hessian(S))
    end

    # refs #1649, second check. Unit diagonal removes the units of a predictor, not its
    # origin: with sd / mean below about 3.5e-4 the predictor is nearly proportional to the
    # intercept column and the unit-diagonal Hessian is still under the cut. The Hessian of
    # the same model with the predictor centred is judged then.
    @testset "the origin of a predictor" begin
        m = 240
        # `Dates.value(Date(2022, 1, 1)) == 738156`: the days of one year as `Dates.value`.
        sets = (("two adjacent years", Float64.(rand(rng, 2023:2024, m))),
                ("Dates.value over one year", 738156.0 .+ rand(rng, 0:364, m)))
        @testset "$label" for (label, t) in sets
            c = t .- sum(t) / m
            sd = sqrt(sum(abs2, c) / m)
            eta = 0.6 .+ 0.3 .* c ./ sd
            y = eta .+ 0.7 .* randn(rng, m)
            e = (; t, c, y, pos = exp.(y), f = repeat(["a", "b", "c", "d"], 60),
                 count = [rand(rng, Distributions.Poisson(exp(v))) for v in eta],
                 copy = t .+ 1e-6 .* sd .* randn(rng, m))
            @testset "$(nameof(typeof(fam)))" for (fam, raw, centred, twice) in (
                    (Gaussian(), bf(@formula(y ~ t)), bf(@formula(y ~ c)), bf(@formula(y ~ t + copy))),
                    (Poisson(), bf(@formula(count ~ t)), bf(@formula(count ~ c)),
                     bf(@formula(count ~ t + copy))),
                    (Gamma(), bf(@formula(pos ~ t)), bf(@formula(pos ~ c)), bf(@formula(pos ~ t + copy))))
                fit, warned = fitted_with_logs(raw, fam, e)
                @test isempty(warned)
                ref, _ = fitted_with_logs(centred, fam, e)
                @test stderror(fit)[2] ≈ stderror(ref)[2] rtol = 1e-4
                @test all(isfinite, stderror(fit))
                # True collinearity of two predictors that are not centred still warns.
                _, warned = fitted_with_logs(twice, fam, e)
                @test length(warned) == 1
            end
            # Without an intercept there is no centred form of the model. One predictor
            # alone is not singular; beside a copy of itself it is.
            _, warned = fitted_with_logs(bf(@formula(y ~ 0 + t)), Gaussian(), e)
            @test isempty(warned)
            _, warned = fitted_with_logs(bf(@formula(y ~ 0 + t + copy)), Gaussian(), e)
            @test length(warned) == 1
        end

        t = sets[1][2]
        X = hcat(ones(m), t)
        H = X' * X
        # A bare matrix does not say where the origin of a predictor is.
        @test_logs (:warn, r"numerically singular") DRModels._vcov_from_hessian(H)
        @test DRModels._inverse_if_unit_diagonal_regular(H) === nothing
    end

    # refs #1649, third check. The rule: the verdict for a model is the verdict for the same
    # model with every numeric predictor centred. `Xc = X * B` gives the Hessian of the
    # centred model as `B' H B`, whatever the terms and the names of the coefficients are.
    @testset "the same verdict as with centred predictors" begin
        m = 240
        tag(v) = string(v)
        # Coefficients that do not depend on the origin of `t`: those of a term with `t` in
        # it, and every coordinate of a block without `t`. The cutpoints move with the origin.
        has_t(nm) = "t" in split(String(nm), " & ")
        function same_coords(fit)
            out = Int[]
            for ((p, r), (_, nms)) in zip(fit.blocks, fit.coefnames)
                p === :cutpoints && continue
                any(has_t, nms) || (append!(out, r); continue)
                append!(out, r[i] for i in eachindex(nms) if has_t(nms[i]))
            end
            return out
        end
        sets = (("two adjacent years", Float64.(rand(rng, 2023:2024, m))),
                ("Dates.value over one year", 738156.0 .+ rand(rng, 0:364, m)),
                ("years 2022 to 2024", Float64.(rand(rng, 2022:2024, m))))
        @testset "$label" for (label, t) in sets
            c = t .- sum(t) / m
            sd = sqrt(sum(abs2, c) / m)
            x = randn(rng, m)
            g = repeat(1:24, 10)
            f = repeat(["a", "b", "c"], 80)
            fa = repeat(["Bog", "Grass & shrub", "Pine"], 80)
            k = repeat(["u", "v"], inner = 3, outer = 40)
            eta = 0.4 .+ 0.25 .* c ./ sd .+ 0.2 .* x
            y = eta .+ 0.7 .* randn(rng, m)
            u = (0.5 .* randn(rng, 24))[g]
            noise = randn(rng, m)
            ord(v) = [w < -0.2 ? 1 : w < 0.7 ? 2 : 3 for w in v]
            mass = exp.(1 .+ 0.8 .* randn(rng, m))
            base = (; x, g, f, fa, k, y, yg = y .+ u, pos = exp.(y),
                    temp = 20 .+ 4 .* x,
                    mass, lmcopy = log.(mass) .+ 1e-6 .* randn(rng, m),
                    count = [rand(rng, Distributions.Poisson(exp(v))) for v in eta],
                    countg = [rand(rng, Distributions.Poisson(exp(v))) for v in eta .+ u],
                    o = ord(y))
            raw = merge(base, (; t, copy = t .+ 1e-6 .* sd .* noise))
            cen = merge(base, (; t = c, copy = c .+ 1e-6 .* sd .* noise))
            G, P, Ga, O = Gaussian(), Poisson(), Gamma(), CumulativeLogit()
            # (model, family, formula, formula beside a near copy of `t`)
            cases = (
                ("t*x", G, bf(@formula(y ~ t * x)), bf(@formula(y ~ t * x + copy))),
                ("t*x", P, bf(@formula(count ~ t * x)), bf(@formula(count ~ t * x + copy))),
                ("t*x", Ga, bf(@formula(pos ~ t * x)), bf(@formula(pos ~ t * x + copy))),
                ("t*f", G, bf(@formula(y ~ t * f)), bf(@formula(y ~ t * f + copy))),
                ("t*f", P, bf(@formula(count ~ t * f)), bf(@formula(count ~ t * f + copy))),
                ("t*f", Ga, bf(@formula(pos ~ t * f)), bf(@formula(pos ~ t * f + copy))),
                ("t + (1 | g)", G, bf(@formula(yg ~ t + (1 | g))), bf(@formula(yg ~ t + copy + (1 | g)))),
                ("t + (1 | g)", P, bf(@formula(countg ~ t + (1 | g))), bf(@formula(countg ~ t + copy + (1 | g)))),
                ("t*x + (1 | g)", G, bf(@formula(yg ~ t * x + (1 | g))), bf(@formula(yg ~ t * x + copy + (1 | g)))),
                ("sigma ~ t*x", G, bf(@formula(y ~ x), @formula(sigma ~ t * x)),
                 bf(@formula(y ~ x), @formula(sigma ~ t * x + copy))),
                ("sigma ~ t*x", Ga, bf(@formula(pos ~ x), @formula(sigma ~ t * x)),
                 bf(@formula(pos ~ x), @formula(sigma ~ t * x + copy))),
                # No intercept: a factor with all its levels, a level named with ` & `, cell means.
                ("0 + f + t", G, bf(@formula(y ~ 0 + f + t)), bf(@formula(y ~ 0 + f + t + copy))),
                ("0 + f + t", P, bf(@formula(count ~ 0 + f + t)), bf(@formula(count ~ 0 + f + t + copy))),
                ("0 + f + t", Ga, bf(@formula(pos ~ 0 + f + t)), bf(@formula(pos ~ 0 + f + t + copy))),
                ("0 + fa + t", G, bf(@formula(y ~ 0 + fa + t)), bf(@formula(y ~ 0 + fa + t + copy))),
                ("0 + fa + t", P, bf(@formula(count ~ 0 + fa + t)), bf(@formula(count ~ 0 + fa + t + copy))),
                ("0 + fa + t", Ga, bf(@formula(pos ~ 0 + fa + t)), bf(@formula(pos ~ 0 + fa + t + copy))),
                # Cell means with Poisson or Gamma are not here: with `t` not centred the
                # optimiser does not reach the optimum (the Hessian is not finite, or the
                # estimates stay at the start), which is not a matter of this warning.
                ("0 + f & k + t", G, bf(@formula(y ~ 0 + f & k + t)), bf(@formula(y ~ 0 + f & k + t + copy))),
                ("0 + f + f & t", G, bf(@formula(y ~ 0 + f + f & t)), bf(@formula(y ~ 0 + f + f & t + copy))),
                # The first cutpoint of an ordinal model is its intercept.
                ("t", O, bf(@formula(o ~ t)), bf(@formula(o ~ t + copy))),
                ("t + x", O, bf(@formula(o ~ t + x)), bf(@formula(o ~ t + x + copy))),
                ("t + f", O, bf(@formula(o ~ t + f)), bf(@formula(o ~ t + f + copy))),
                ("t*x", O, bf(@formula(o ~ t * x)), bf(@formula(o ~ t * x + copy))),
                # A predictor that has no centred form in the design (`log(mass)`, `x^2`
                # without `x`) stays as it is, and `t` beside it is still centred.
                ("log(mass) + t", G, bf(@formula(y ~ log(mass) + t)), bf(@formula(y ~ log(mass) + t + copy))),
                ("sqrt(mass) + t", G, bf(@formula(y ~ sqrt(mass) + t)), bf(@formula(y ~ sqrt(mass) + t + copy))),
                ("x^2 + t", G, bf(@formula(y ~ x^2 + t)), bf(@formula(y ~ x^2 + t + copy))),
                ("log(mass) + t*f", G, bf(@formula(y ~ log(mass) + t * f)),
                 bf(@formula(y ~ log(mass) + t * f + copy))),
                ("sigma ~ log(mass) + t", G, bf(@formula(y ~ x), @formula(sigma ~ log(mass) + t)),
                 bf(@formula(y ~ x), @formula(sigma ~ log(mass) + t + copy))),
                ("log(mass) + t", O, bf(@formula(o ~ log(mass) + t)), bf(@formula(o ~ log(mass) + t + copy))),
                # With `temp` centred these terms are zero in every row, so `temp` stays as it is.
                ("(temp > 20) + t", G, bf(@formula(y ~ (temp > 20) + t)),
                 bf(@formula(y ~ (temp > 20) + t + copy))),
                ("(temp > 20) + t", O, bf(@formula(o ~ (temp > 20) + t)),
                 bf(@formula(o ~ (temp > 20) + t + copy))),
                ("temp + max(temp - 20, 0) + t", G, bf(@formula(y ~ temp + max(temp - 20, 0) + t)),
                 bf(@formula(y ~ temp + max(temp - 20, 0) + t + copy))),
                # A near copy of `log(mass)` in place of a near copy of `t`.
                ("log(mass) + t, copy of log(mass)", G, bf(@formula(y ~ log(mass) + t)),
                 bf(@formula(y ~ log(mass) + t + lmcopy))))
            # Every case runs with the first predictor; one of each kind with the others.
            everywhere = (("t*x", :Gaussian), ("t*f", :Poisson), ("t*x", :Gamma),
                          ("t + (1 | g)", :Gaussian), ("sigma ~ t*x", :Gaussian),
                          ("0 + f + t", :Poisson), ("0 + fa + t", :Gaussian),
                          ("0 + f & k + t", :Gaussian), ("t", :CumulativeLogit),
                          ("t*x", :CumulativeLogit), ("log(mass) + t", :Gaussian),
                          ("log(mass) + t", :CumulativeLogit))
            chosen = [q for q in cases if label == first(first(sets)) ||
                      (q[1], nameof(typeof(q[2]))) in everywhere]
            @testset "$model, $(nameof(typeof(fam)))" for (model, fam, form, twice) in chosen
                fit, warned = fitted_with_logs(form, fam, raw)
                ref, warned_ref = fitted_with_logs(form, fam, cen)
                @test isempty(warned_ref)
                @test isempty(warned)
                @test all(isfinite, stderror(fit))
                same = same_coords(fit)
                @test !isempty(same)
                @test stderror(fit)[same] ≈ stderror(ref)[same] rtol = 1e-4
                # A near copy of the predictor is reported, centred or not.
                _, warned = fitted_with_logs(twice, fam, raw)
                _, warned_ref = fitted_with_logs(twice, fam, cen)
                @test length(warned) == 1
                @test length(warned_ref) == 1
            end
        end

        # Collinearity that centring does not remove is reported, centred or not: a predictor
        # that is nearly constant within the levels of a factor, with or without an intercept,
        # and an interaction that is nearly a combination of its own margins.
        @testset "collinearity with a factor or with margins" begin
            x = randn(rng, m)
            f = repeat(["a", "b", "c"], 80)
            a = Float64.(repeat([0, 1], 120))
            noise = 1e-6 .* randn(rng, m)
            level = Dict("a" => -0.8, "b" => 0.1, "c" => 1.1)
            v = exp.(0.3 .* x)
            y = 0.3 .+ 0.3 .* x .+ 0.7 .* randn(rng, m)
            ord(w) = [q < -0.2 ? 1 : q < 0.7 ? 2 : 3 for q in w]
            raw = (; x, f, a, y, pos = exp.(y), o = ord(y),
                   count = [rand(rng, Distributions.Poisson(exp(0.3 + 0.3 * q))) for q in x],
                   e = 100 .+ 20 .* ([level[q] for q in f] .+ noise),   # nearly constant within `f`
                   xa = ifelse.(a .== 1, 2 .+ noise, x),                # nearly constant where a == 1
                   xf = ifelse.(f .== "b", 2 .+ noise, x),
                   v, dn = (1 .+ noise) ./ v)                           # v * dn is nearly 1
            centre(w) = w .- sum(w) / length(w)
            cen = merge(raw, (; e = centre(raw.e), xa = centre(raw.xa), xf = centre(raw.xf),
                              v = centre(v), dn = centre(raw.dn)))
            G, P, Ga, O = Gaussian(), Poisson(), Gamma(), CumulativeLogit()
            cases = (
                ("f + e", G, bf(@formula(y ~ f + e))), ("0 + f + e", G, bf(@formula(y ~ 0 + f + e))),
                ("f + e", P, bf(@formula(count ~ f + e))), ("0 + f + e", P, bf(@formula(count ~ 0 + f + e))),
                ("f + e", Ga, bf(@formula(pos ~ f + e))), ("0 + f + e", Ga, bf(@formula(pos ~ 0 + f + e))),
                ("f + e", O, bf(@formula(o ~ f + e))),
                ("a*xa", G, bf(@formula(y ~ a * xa))), ("a*xa", P, bf(@formula(count ~ a * xa))),
                ("a*xa", Ga, bf(@formula(pos ~ a * xa))), ("a*xa", O, bf(@formula(o ~ a * xa))),
                ("f*xf", G, bf(@formula(y ~ f * xf))), ("f*xf", P, bf(@formula(count ~ f * xf))),
                ("f*xf", Ga, bf(@formula(pos ~ f * xf))), ("f*xf", O, bf(@formula(o ~ f * xf))),
                ("v*dn", G, bf(@formula(y ~ v * dn))), ("v*dn", P, bf(@formula(count ~ v * dn))),
                ("v*dn", Ga, bf(@formula(pos ~ v * dn))), ("v*dn", O, bf(@formula(o ~ v * dn))),
                ("sigma ~ 0 + f + e", G, bf(@formula(y ~ x), @formula(sigma ~ 0 + f + e))))
            @testset "$model, $(nameof(typeof(fam)))" for (model, fam, form) in cases
                _, warned = fitted_with_logs(form, fam, raw)
                _, warned_ref = fitted_with_logs(form, fam, cen)
                @test length(warned) == 1
                @test length(warned_ref) == 1
            end
        end

        # The same steps on bare matrices: `(1, t, x, t & x)`.
        t = sets[1][2]
        tc = t .- sum(t) / m
        x = randn(rng, m)
        X = hcat(ones(m), t, x, t .* x)
        Xc = hcat(ones(m), tc, x, tc .* x)
        B = DRModels._centring_block(X, Xc, false)
        @test X * B ≈ Xc rtol = 1e-8
        H = X' * X
        @test DRModels._inverse_if_unit_diagonal_regular(H) === nothing
        V = DRModels._inverse_if_centred_regular(H, B)
        @test V ≈ B * inv(Xc' * Xc) * B' rtol = 1e-6
        # Without a constant column the centred predictor is not a combination of the columns;
        # with the one the cutpoints supply it is.
        @test DRModels._centring_block(hcat(t), hcat(tc), false) === nothing
        @test DRModels._centring_block(hcat(t, x), hcat(tc, x), true) ≈ [1 0; 0 1; -sum(t)/m 0] rtol = 1e-8
        # A transform that is not a combination of the columns once centred.
        @test DRModels._centring_block(hcat(ones(m), x), hcat(ones(m), x .^ 2), false) === nothing
        # Still singular once centred: a copy of the predictor. A constant column is not centred.
        copy = t .+ 1e-6 .* randn(rng, m)
        X3 = hcat(ones(m), t, copy)
        B3 = DRModels._centring_block(X3, hcat(ones(m), tc, copy .- sum(copy) / m), false)
        @test DRModels._inverse_if_centred_regular(X3' * X3, B3) === nothing
        X1 = hcat(ones(m), fill(2023.0, m))
        # Centring may not lose a column: a constant predictor becomes zero.
        @test DRModels._centring_block(X1, hcat(ones(m), zeros(m)), false) === nothing
        @test DRModels._inverse_if_unit_diagonal_regular(X1' * X1) === nothing
    end
end
