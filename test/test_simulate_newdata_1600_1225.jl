# Unit tests for #1600: positional arguments to `simulate(fit, ...)` and
# disambiguation between `data =` (marginal fresh RE) and `newdata =` (RE = 0).
module TestSimulateNewdata16001225

using DRModels, Random, Test

@testset "#1600 simulate positional arguments and data/newdata disambiguation" begin
    @testset "Gaussian (1 | g) RE repro from #1600" begin
        rng = MersenneTwister(5)
        G, m = 10, 8
        g = repeat(1:G, inner = m)
        x = randn(rng, G * m)
        y = 0.2 .+ 0.6 .* x .+ 0.3 .* randn(rng, G * m)
        data = (; y, x, g)

        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = data)

        # Positional predict works on the same RE fit.
        @test length(predict(fit, (; x = [0.0]))) == 1

        # Positional simulate(fit, data) throws a descriptive ArgumentError naming BOTH
        # `data =` (fresh random effects) and `newdata =` (population-level, re = :zero).
        for call in (() -> simulate(fit, data),
                     () -> simulate(fit, data; nsim = 3),
                     () -> simulate(fit, data; rng = MersenneTwister(1)),
                     () -> simulate(fit, data, 3))
            err = try
                call()
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("simulate(fit; data =", err.msg)
            @test occursin("simulate(fit; newdata =", err.msg)
            @test occursin("re = :zero", err.msg)
        end

        # Positional Integer (R-style nsim) on an RE fit advises nsim = with data = / re = :zero.
        for call in (() -> simulate(fit, 5), () -> simulate(fit, 5, 1))
            err = try
                call()
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("nsim = 5", err.msg)
            @test occursin("data = data", err.msg)
            @test occursin("re = :zero", err.msg)
            @test !occursin("newdata =", err.msg)
        end

        # Keyword forms work with distinct, documented semantics.
        y_nd = simulate(fit; newdata = data, rng = MersenneTwister(1))
        @test y_nd isa AbstractVector && length(y_nd) == G * m
        @test y_nd == simulate(fit; newdata = data, re = :zero, rng = MersenneTwister(1))

        y_marg = simulate(fit; data = data, rng = MersenneTwister(1))
        @test y_marg isa AbstractVector && length(y_marg) == G * m
        Y_marg = simulate(fit; data = data, nsim = 4, rng = MersenneTwister(2))
        @test Y_marg isa AbstractMatrix && size(Y_marg) == (G * m, 4)

        y_zero = simulate(fit; re = :zero, rng = MersenneTwister(1))
        @test y_zero isa AbstractVector && length(y_zero) == G * m

        # Passing both `data` and `newdata` is refused instead of silently ignoring `data`.
        err_both = try
            simulate(fit; data = data, newdata = (; x = [0.0, 1.0]))
            nothing
        catch e
            e
        end
        @test err_both isa ArgumentError
        @test occursin("not both", err_both.msg)
    end

    @testset "Fixed-effect Gaussian fit positional refusals" begin
        rng = MersenneTwister(16001)
        n = 40
        x = randn(rng, n)
        y = 0.5 .+ 0.4 .* x .+ 0.3 .* randn(rng, n)
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
        nd = (; x = [-1.0, 0.0, 1.0])

        for call in (() -> simulate(fit, nd),
                     () -> simulate(fit, nd; nsim = 2),
                     () -> simulate(fit, nd, 2))
            err = try
                call()
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("simulate(fit; newdata =", err.msg)
            @test !occursin("random-effects", err.msg)
        end

        # R-style positional nsim on a fixed-effect fit points to nsim = (not newdata =).
        err_n = try
            simulate(fit, 4)
            nothing
        catch e
            e
        end
        @test err_n isa ArgumentError
        @test occursin("simulate(fit; nsim = 4)", err_n.msg)
        @test !occursin("newdata =", err_n.msg)

        # Bool is an Integer subtype in Julia but is not treated as an nsim count.
        err_b = try
            simulate(fit, true)
            nothing
        catch e
            e
        end
        @test err_b isa ArgumentError
        @test occursin("simulate(fit; newdata =", err_b.msg)

        # Keyword form succeeds; passing both data and newdata is refused.
        @test size(simulate(fit; newdata = nd, nsim = 2, rng = MersenneTwister(2))) == (3, 2)
        @test_throws ArgumentError simulate(fit; data = data, newdata = nd)
    end

    @testset "Temporal fit positional refusal does not advise unsupported newdata" begin
        rng = MersenneTwister(16003)
        S_t, T_t = 12, 6
        ts_t = repeat(1:T_t, outer = S_t)
        sid_t = repeat(string.("s", 1:S_t), inner = T_t)
        xt = randn(rng, S_t * T_t)
        yt = zeros(S_t * T_t)
        for s in 1:S_t
            u = zeros(T_t)
            u[1] = 0.7 * randn(rng)
            for t in 2:T_t
                u[t] = 0.6 * u[t - 1] + 0.7 * randn(rng) * sqrt(1 - 0.36)
            end
            yt[(s - 1) * T_t + 1:s * T_t] .=
                1.0 .+ 0.4 .* xt[(s - 1) * T_t + 1:s * T_t] .+ u .+ 0.3 .* randn(rng, T_t)
        end
        dt = (; id = sid_t, t = Float64.(ts_t), x = xt, y = yt)
        fit_t = drm(bf(@formula(y ~ x + temporal(1 | id, t, ar1)), @formula(sigma ~ 1)),
                    Gaussian(); data = dt)

        err_t = try
            simulate(fit_t, dt)
            nothing
        catch e
            e
        end
        @test err_t isa ArgumentError
        @test occursin("temporal()", err_t.msg)
        @test occursin("simulate(fit)", err_t.msg)
        @test !occursin("simulate(fit; newdata =", err_t.msg)

        err_tn = try
            simulate(fit_t, 3)
            nothing
        catch e
            e
        end
        @test err_tn isa ArgumentError
        @test occursin("simulate(fit; nsim = 3)", err_tn.msg)

        @test length(simulate(fit_t; rng = MersenneTwister(3))) == nobs(fit_t)
        @test_throws ArgumentError simulate(fit_t; newdata = dt)
    end

    @testset "Poisson (1 | g) RE fit positional refusal and keyword forms" begin
        rng = MersenneTwister(16002)
        Gp, mp = 8, 8
        gp = repeat(1:Gp, inner = mp)
        xp = randn(rng, Gp * mp)
        up = 0.4 .* randn(rng, Gp)
        yp = Float64.(round.(Int, exp.(0.5 .+ 0.3 .* xp .+ up[gp])) .+ rand(rng, 0:2, Gp * mp))
        dat_p = (; y = yp, x = xp, g = gp)
        fit_p = drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = dat_p)

        err_p = try
            simulate(fit_p, dat_p)
            nothing
        catch e
            e
        end
        @test err_p isa ArgumentError
        @test occursin("simulate(fit; data =", err_p.msg)
        @test occursin("simulate(fit; newdata =", err_p.msg)

        ys = simulate(fit_p; data = dat_p, rng = MersenneTwister(4))
        @test length(ys) == Gp * mp
        @test all(v -> v >= 0 && v == round(v), ys)

        ynd = simulate(fit_p; newdata = (; x = [0.0, 1.0]), rng = MersenneTwister(4))
        @test length(ynd) == 2
        @test all(v -> v >= 0 && v == round(v), ynd)
    end

    @testset "No method ambiguities introduced on simulate" begin
        sim_ambs = filter(pair -> pair[1].name === :simulate || pair[2].name === :simulate,
                          Test.detect_ambiguities(DRModels))
        @test isempty(sim_ambs)
    end
end

end # module TestSimulateNewdata16001225
