module TestTruncatedPoissonUnitFreeConverged1050

using DRModels
using Test
using Random
import Distributions

function positive_poisson(rng, λ)
    d = Distributions.Poisson(λ)
    while true
        k = rand(rng, d)
        k > 0 && return Float64(k)
    end
end

function fixture()
    rng = Random.Xoshiro(1050)
    # Balanced within-site predictors and two distinct, nonzero levels of
    # between-site variation keep the SD regression away from its boundary.
    grid = collect(range(-1.0, 1.0; length = 10))
    b = vcat(0.7 .* grid, 1.3 .* grid)
    site = repeat(1:length(b); inner = length(grid))
    x = repeat(grid, length(b))
    z = Float64.(site .> length(grid))
    λ = exp.(1.0 .+ 0.55 .* x .+ b[site])
    y = [positive_poisson(rng, rate) for rate in λ]
    return (; y, x, site, z)
end

function check_rescaling(form, data, scale; se, kwargs...)
    scaled_data = merge(data, (x = data.x .* scale,))
    fit = drm(form, TruncatedPoisson(); data = data, se = se, kwargs...)
    scaled = drm(form, TruncatedPoisson(); data = scaled_data, se = se, kwargs...)

    @test fit.converged
    @test scaled.converged
    @test isfinite(loglik(fit))
    @test loglik(scaled) ≈ loglik(fit) atol = 1e-5

    β = coef(fit, :mu)
    βscaled = coef(scaled, :mu)
    @test βscaled[1] ≈ β[1] atol = 1e-4
    # Compare slopes in the original predictor units.
    @test βscaled[2] * scale ≈ β[2] atol = 1e-4
    return fit, scaled
end

function check_premature_stop(form, data; kwargs...)
    # Optim's absolute gradient tolerance alone must not certify a
    # deliberately premature stop at a nonstationary starting point.
    early = drm(form, TruncatedPoisson(); data = data, se = false,
                g_tol = 1e6, kwargs...)
    @test !early.converged
end

@testset "TruncatedPoisson unit-free convergence (#1050)" begin
    data = fixture()

    @testset "Fixed effects" begin
        form = bf(@formula(y ~ x))
        for se in (true, false)
            @testset "se = $se" begin
                check_rescaling(form, data, 1e4; se = se)
            end
        end
        check_premature_stop(form, data)
    end

    @testset "Random intercept with SD regression" begin
        form = bf(@formula(y ~ x + (1 | site)), @formula(sd(site) ~ z))
        for se in (true, false)
            @testset "se = $se" begin
                fit, scaled = check_rescaling(form, data, 1e-2;
                                              se = se, nAGQ = 3)
                # Changing the fixed predictor's units does not change the
                # random-intercept SD design or its fitted coefficients.
                @test coef(scaled, :sd) ≈ coef(fit, :sd) atol = 1e-4
            end
        end
        check_premature_stop(form, data; nAGQ = 3)
    end
end

end # module TestTruncatedPoissonUnitFreeConverged1050
