using DRModels, Test, Logging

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
