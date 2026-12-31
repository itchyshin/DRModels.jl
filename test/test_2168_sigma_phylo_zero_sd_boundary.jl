using DRModels
using Test

# #2168: a sigma-only phylogenetic SD that collapses to zero is a boundary fit with finite
# fixed-effect standard errors, as in drmTMB, not a degenerate fit with every SE NaN.
@testset "sigma phylo SD at zero is :boundary (#2168)" begin
    tree = "(((t1:0.4,t2:0.4):0.3,(t3:0.4,t4:0.4):0.3):0.3,((t5:0.4,t6:0.4):0.3,(t7:0.4,t8:0.4):0.3):0.3);"
    i = 1:224; j = (i .- 1) .% 28 .+ 1; g = "t" .* string.((i .- 1) .÷ 28 .+ 1)
    x = sin.(0.73 .* j); y = 1.2 .+ 0.47 .* x .+ 0.8 .* cos.(0.31 .* j) .+ 0.5 .* sin.(1.13 .* j)
    # drmTMB logLik of the same data (ML, REML), from the issue.
    for (method, ll) in ((:ML, -230.56415865), (:REML, -236.71784105))
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ phylo(1 | g))), Gaussian();
                  data = (; y, x, g), tree, method)
        @test loglikelihood(fit) ≈ ll atol = 1e-6
        @test convergence_status(fit) === :boundary
        @test !is_converged(fit)
        se = [vcov(fit)[k, k] for k in 1:length(fit.theta)]
        @test all(v -> isfinite(v) && v > 0, se[1:3])
        @test isnan(se[4])
        # The boundary marker is bookkeeping: `sigma` stays a vector and R gets only mu and sigma.
        @test sigma(fit) isa Vector{Float64} && length(sigma(fit)) == length(y)
        payload = DRModels.drm_bridge(; formula = "y ~ x; sigma ~ phylo(1 | g)", family = "gaussian",
            data = Dict("y" => y, "x" => x, "g" => g), tree,
            options = Dict("method" => String(method)))
        @test sort(string.(collect(keys(payload["dpars"])))) == ["mu", "sigma"]
    end
end
