using Test
using DRModels

@testset "Issue #2063: zero-weight rows in fixed-effect MLE existence and separation screens" begin
    @testset "Poisson: zero-weight positive count outside max-x does not hide nonexistence" begin
        x = repeat([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]; inner = 8)
        y = ifelse.(x .== 3.0, 2.0, 0.0)
        y[1] = 1.0
        w0 = ones(length(x))
        w0[1] = 0.0

        for se in (false, true)
            fit0 = drm(
                bf(@formula(y ~ x)),
                Poisson();
                data = (; x, y),
                weights = w0,
                se = se,
            )
            @test fit0.geometry === :count_mle_nonexistent
            @test convergence_status(fit0) === :degenerate
            @test nobs(fit0) == 48

            # Control: when row 1 has weight 1, a finite MLE exists.
            fit1 = drm(
                bf(@formula(y ~ x)),
                Poisson();
                data = (; x, y),
                weights = ones(length(x)),
                se = se,
            )
            @test fit1.geometry === :ok
            @test convergence_status(fit1) === :converged
            @test nobs(fit1) == 48
        end
    end

    @testset "Binomial: zero-weight row does not hide separation" begin
        x = repeat([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]; inner = 8)
        y = Int.(x .> 0)
        y[1] = 1
        w0 = ones(length(x))
        w0[1] = 0.0

        for se in (false, true)
            fit0 = drm(
                bf(@formula(y ~ x)),
                Binomial();
                data = (; x, y),
                weights = w0,
                se = se,
            )
            @test fit0.geometry === :binomial_separation
            @test convergence_status(fit0) === :degenerate
            @test nobs(fit0) == 48

            # Control: weight 1 breaks separation and yields finite MLE.
            fit1 = drm(
                bf(@formula(y ~ x)),
                Binomial();
                data = (; x, y),
                weights = ones(length(x)),
                se = se,
            )
            @test fit1.geometry === :ok
            @test convergence_status(fit1) === :converged
            @test nobs(fit1) == 48
        end
    end

    @testset "NegBinomial2: zero-weight row does not hide count MLE nonexistence" begin
        x = repeat([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]; inner = 8)
        y = ifelse.(x .== 3.0, 2.0, 0.0)
        y[1] = 1.0
        w0 = ones(length(x))
        w0[1] = 0.0

        fit0 = drm(
            bf(@formula(y ~ x)),
            NegBinomial2();
            data = (; x, y),
            weights = w0,
            se = false,
        )
        @test fit0.geometry === :count_mle_nonexistent
        @test convergence_status(fit0) === :degenerate
        @test nobs(fit0) == 48
    end
end
