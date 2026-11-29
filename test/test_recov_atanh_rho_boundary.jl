# SHINICHI-0938-1129: a labelled q2 fit whose `:recov` correlation coordinate
# (`g:atanh_rho`) ran to rho = +/-1 is `:boundary`, as drmTMB's rho boundary is,
# not `:converged`. `vc`/`corpairs` do not expose this coordinate, so the rule
# reads it directly. Shinichi decision 29 Nov 9:38 AM MT (via decision card).
using DRModels
using Test, Random

@testset "recov atanh_rho boundary" begin
    rng = MersenneTwister(11)
    G, m = 80, 6
    g = String[]; x = Float64[]; y = Float64[]
    for i in 1:G
        u = 0.7 * randn(rng)
        for j in 1:m
            xv = randn(rng)
            push!(g, "g$i"); push!(x, xv)
            # slope shock is the intercept shock times (1 + x): rho = 1 exactly
            push!(y, Float64(rand(rng, DRModels.Distributions.Poisson(exp(0.3 + 0.2 * xv + 0.8 * u * (1 + xv))))))
        end
    end
    fit = drm(bf(@formula(y ~ x + (1 + x | p | g)),
                 @formula(sd(g, coef(intercept)) ~ 1),
                 @formula(sd(g, coef(x)) ~ 1)), Poisson(); data = (; y, x, g))
    rho = DRModels._twin_recov_correlation_values(fit)
    @test length(rho) == 1
    @test abs(only(rho)) > 0.98
    @test convergence_status(fit) === :boundary
end
