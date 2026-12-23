using DRModels, Test, Logging, Random, StableRNGs

# #1220, #1221: on separated data the Hessian at the stopping point can hold Inf or NaN.
# The BetaBinomial and CumulativeLogit fixed-effect fitters stopped there with an
# ArgumentError from the covariance step, so the user got no fit. They now return the
# fit as Binomial does: Wald standard errors withheld, not converged, separation warning kept.
@testset "#1220 #1221 separated fit with a non-finite Hessian is returned" begin
    n = 40
    x = collect(range(-2, 2, length = n))

    @testset "BetaBinomial, separated cbind data (#1220)" begin
        s = Float64.(x .> 0) .* 10; fl = 10 .- s
        form = bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1))
        f = @test_logs (:warn, r"BetaBinomial fixed-effect fit shows \(quasi-\)complete separation") (:warn, r"Hessian at the optimum is not finite") match_mode = :any drm(
            form, BetaBinomial(); data = (; s, fl, x))
        @test all(isnan, vcov(f))
        @test all(!isfinite, stderror(f))
        @test f.geometry === :betabinomial_separation
        @test convergence_status(f) === :degenerate
        @test !is_converged(f)
        @test !check_drm(f).ok
        # Binomial on the same data: a fit, no finite standard error, not converged.
        fb = with_logger(NullLogger()) do
            drm(bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = (; s, fl, x))
        end
        @test all(!isfinite, stderror(fb))
        @test convergence_status(fb) === convergence_status(f)
        # Estimates and log-likelihood are those of the fit without standard errors.
        f0 = with_logger(NullLogger()) do
            drm(form, BetaBinomial(); data = (; s, fl, x), se = false)
        end
        @test coef(f) == coef(f0)
        @test loglik(f) == loglik(f0)
    end

    @testset "BetaBinomial, separated data where the line search stops (#1220)" begin
        # x in units of 100: the default line search probed a non-finite objective and threw
        # `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`, with or without standard errors.
        x0 = randn(StableRNG(244), 40); c = sort(x0)[20]
        s = Float64.(x0 .> c) .* 12; fl = 12 .- s; xs = 100 .* x0
        form = bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1))
        for se in (true, false)
            f = with_logger(NullLogger()) do
                drm(form, BetaBinomial(); data = (; s, fl, x = xs), se = se)
            end
            @test f.geometry === :betabinomial_separation
            @test all(isfinite, coef(f))
            @test isfinite(loglik(f))
            @test convergence_status(f) in (:not_converged, :degenerate)
            @test !is_converged(f)
            se && @test all(!isfinite, stderror(f))
        end
        fb = with_logger(NullLogger()) do
            drm(bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = (; s, fl, x = xs))
        end
        @test !is_converged(fb)
    end

    @testset "bootstrap drops separated BetaBinomial and CumulativeLogit refits (#1570)" begin
        # The seed fits are ordinary; some simulated responses are separated. Those refits have no
        # finite estimate and are counted as failed, as for Binomial.
        slope(r) = only(q for q in r.summary if q.coef == "x")
        _withgeo(f, g) = DRModels._withgeometry(f, g)
        function both(fit, data)
            run(cc) = with_logger(NullLogger()) do
                bootstrap_result(fit; data, B = 60, rng = MersenneTwister(1), check_converged = cc)
            end
            return run(true), run(false)
        end
        xb = collect(range(-2, 2, length = 12))
        s = [0.0, 0, 0, 12, 0, 2, 13, 4, 20, 20, 20, 20]; fl = 20 .- s
        fit = drm(bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1)), BetaBinomial(); data = (; s, fl, x = xb))
        @test fit.geometry === :ok
        @test convergence_status(fit) === :converged
        kept, all_refits = both(fit, (; s, fl, x = xb))
        @test 0 < kept.failed < 60
        @test kept.used + kept.failed == 60
        @test kept.bootstrap_incomplete
        @test all_refits.used > kept.used
        @test slope(kept).upper <= slope(all_refits).upper

        yo = [1.0, 1, 2, 1, 2, 2, 3, 2, 3, 3]; xo = collect(1.0:10.0)
        fo = drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo, x = xo))
        @test fo.geometry === :ok
        @test convergence_status(fo) === :converged
        kept, all_refits = both(fo, (; y = yo, x = xo))
        @test 0 < kept.failed < 60
        @test kept.used + kept.failed == 60
        @test all_refits.used > kept.used
        @test !DRModels._bootstrap_separation_fit(fo)
        @test DRModels._bootstrap_separation_fit(_withgeo(fo, :ordinal_separation))
        @test DRModels._bootstrap_separation_fit(_withgeo(fit, :betabinomial_separation))
        @test !DRModels._bootstrap_refit_ok(_withgeo(fit, :betabinomial_separation))
        @test DRModels._bootstrap_refit_ok(fit)
    end

    @testset "CumulativeLogit, complete separation (#1221)" begin
        # 5 levels separated by x, 80 rows: the Hessian at the stopping point is not finite
        xk = collect(range(-2, 2, length = 80))
        yo = Float64.(1 .+ (xk .> -1.2) .+ (xk .> -0.4) .+ (xk .> 0.4) .+ (xk .> 1.2))
        f = @test_logs (:warn, r"CumulativeLogit fixed-effect fit shows \(quasi-\)complete separation") (:warn, r"Hessian at the optimum is not finite") match_mode = :any drm(
            bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo, x = xk))
        @test all(isnan, vcov(f))
        @test all(!isfinite, stderror(f))
        @test f.geometry === :ordinal_separation
        @test convergence_status(f) in (:not_converged, :degenerate)
        @test !is_converged(f)
        @test !check_drm(f).ok
        f0 = with_logger(NullLogger()) do
            drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo, x = xk), se = false)
        end
        @test coef(f) == coef(f0)
        @test loglik(f) == loglik(f0)
    end

    @testset "CumulativeLogit, separated data where the line search stops (#1221)" begin
        # Both designs threw `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`, with or without
        # standard errors.
        x0 = randn(StableRNG(9007), 12)
        small = (; y = Float64.(ceil.(Int, sortperm(sortperm(x0)) .* 5 ./ 12)), x = x0 .* 1e-3)
        big = (; y = Float64.(ceil.(Int, (1:65) .* 5 ./ 65)), x = 1900 .+ 10 .* (1:65))
        for data in (small, big), se in (true, false)
            f = with_logger(NullLogger()) do
                drm(bf(@formula(y ~ x)), CumulativeLogit(); data, se)
            end
            @test f.geometry === :ordinal_separation
            @test all(isfinite, coef(f))
            @test isfinite(loglik(f))
            @test convergence_status(f) in (:not_converged, :degenerate)
            @test !is_converged(f)
        end
    end

    @testset "a separated seed fit is named by the bootstrap warning (#1570)" begin
        xk = collect(range(-2, 2, length = 40)); up = xk .> 0
        fo = with_logger(NullLogger()) do
            drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = 1.0 .+ up .+ (xk .> 1), x = xk))
        end
        s = 12.0 .* up; fl = 12 .- s
        fb = with_logger(NullLogger()) do
            drm(bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1)), BetaBinomial(); data = (; s, fl, x = xk))
        end
        for (fit, data) in ((fo, (; y = 1.0 .+ up .+ (xk .> 1), x = xk)), (fb, (; s, fl, x = xk)))
            logs, _ = Test.collect_test_logs() do
                try
                    bootstrap_result(fit; data, B = 2, rng = MersenneTwister(1))
                catch e
                    e isa ErrorException || rethrow()
                end
            end
            @test any(l -> occursin("seed fit has (quasi-)complete separation", string(l.message)) &&
                           occursin(repr(fit.geometry), string(l.message)), logs)
        end
    end

    @testset "ordinary fits keep their covariance" begin
        x2 = collect(range(-1, 1, length = 60))
        pr = 1 ./ (1 .+ exp.(-(0.2 .+ 0.8 .* x2 .+ 0.9 .* sin.(7 .* (1:60)))))
        s2 = round.(Int, 20 .* pr); fl2 = 20 .- s2
        g = drm(bf(@formula(cbind(s2, fl2) ~ x2), @formula(sigma ~ 1)), BetaBinomial();
                data = (; s2, fl2, x2))
        @test all(isfinite, stderror(g))
        @test convergence_status(g) === :converged
        yo2 = Float64.(1 .+ (x .+ 0.9 .* sin.(7 .* (1:n)) .> 0) .+ (x .+ 0.9 .* cos.(5 .* (1:n)) .> 1))
        h = drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo2, x))
        @test all(isfinite, stderror(h))
        @test convergence_status(h) === :converged
    end
end
