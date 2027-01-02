# Refs #2166: a REML fit whose fixed effects are integrated out reports its convergence.
# Refs #2167: `re_sd` and `vc` report the SDs of Gaussian `phylo(1 | g)` fits with a field on `sigma`.
using DRModels
using Test, LinearAlgebra

@testset "integrated REML fits report convergence (#2166)" begin
    i = 1:189
    group = mod.(i .- 1, 9) .+ 1
    x = sin.(0.73 .* i)
    e = 0.25 .* cos.(0.31 .* i) .+ 0.13 .* sin.(1.13 .* i)
    y = 1.2 .+ 0.47 .* x .+ 0.64 .* cos.(group) .+
        exp.(0.6 .* cos.(group) .+ 0.4 .* sin.(group)) .* e
    coupled = bf(@formula(y ~ x + (1 | pair | g)), @formula(sigma ~ 1 + (1 | pair | g)))
    data = (; y, x, g = string.(group))

    tree = "(((t1:0.4,t2:0.4):0.3,(t3:0.4,t4:0.4):0.3):0.3,((t5:0.4,t6:0.4):0.3,(t7:0.4,t8:0.4):0.3):0.3);"
    j = 1:224
    gj = (j .- 1) .÷ 28 .+ 1
    xj = sin.(0.73 .* j)
    u = [0.9, 0.6, 0.2, 0.4, -0.3, -0.5, -0.8, -0.6]
    yj = 1.2 .+ 0.47 .* xj .+ exp.(-0.3 .+ u[gj]) .* (0.8 .* cos.(0.31 .* j) .+ 0.5 .* sin.(1.13 .* j))
    z = [1.0, -1.0, 0.5, -0.5, 1.0, -1.0, 0.5, -0.5][gj]
    structured = bf(@formula(y ~ x), @formula(sigma ~ 1 + phylo(1 | g)),
                    @formula(sd(g, phylogenetic, sigma) ~ z))
    sdata = (; y = yj, x = xj, g = "t" .* string.(gj), z)

    for (label, f, d, kw, nouter) in (("(1 | p | g)", coupled, data, (;), 3),
                                      ("phylo sigma with sd()", structured, sdata, (; tree), 2))
        @testset "$label" begin
            fit = drm(f, Gaussian(); data = d, method = :REML, kw...)
            @test fit.converged
            @test convergence_status(fit) === :converged
            @test is_converged(fit)
            @test all(isfinite, stderror(fit))
            @test all(isfinite, coeftable(fit).cols[2])
            info = convergence_info(fit)
            @test info.pd_hessian === true
            @test info.max_gradient <= 1e-3

            # The gradient the status reads is that of the restricted criterion: zero in the
            # integrated-out coefficients, the slope of the criterion in the others.
            p = length(fit.theta) - nouter
            θ = copy(fit.theta); θ[(p+1):end] .+= 0.1
            restricted = fit.nllgrad
            g = restricted.gradient(θ)
            @test all(iszero, g[1:p])
            for k in (p+1):length(θ)
                δ = zeros(length(θ)); δ[k] = 1e-5
                @test g[k] ≈ (restricted.objective(θ + δ) - restricted.objective(θ - δ)) / 2e-5 rtol = 1e-4
            end
            @test maximum(abs, g) > 1e-2

            # without standard errors the curvature is still checked
            quiet = drm(f, Gaussian(); data = d, method = :REML, control = DRMControl(se = false), kw...)
            @test convergence_status(quiet) === :converged
        end
    end
end

@testset "re_sd and vc on phylo fits with a field on sigma (#2167)" begin
    # tree height 1.7, so the :drmtmb conversion is not the identity
    tree = "(((t1:0.8,t2:0.8):0.5,(t3:0.8,t4:0.8):0.5):0.4,((t5:0.8,t6:0.8):0.5,(t7:0.8,t8:0.8):0.5):0.4);"
    i = 1:224
    group = (i .- 1) .÷ 28 .+ 1
    g = "t" .* string.(group)
    x = sin.(0.73 .* i)
    u = [0.9, 0.6, 0.2, 0.4, -0.3, -0.5, -0.8, -0.6]
    v = [0.7, 0.9, -0.2, -0.4, 0.5, 0.3, -0.9, -0.8]
    y = 1.2 .+ 0.47 .* x .+ v[group] .+
        exp.(-0.3 .+ u[group]) .* (0.8 .* cos.(0.31 .* i) .+ 0.5 .* sin.(1.13 .* i))
    data = (; y, x, g)
    h = sqrt(1.7)

    sigonly = bf(@formula(y ~ x), @formula(sigma ~ phylo(1 | g)))
    both = bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ phylo(1 | g)))
    for method in (:ML, :REML)
        fit = drm(sigonly, Gaussian(); data, tree, method)
        sds = gaussian_locscale_phylo_sds(fit)
        @test re_sd(fit) == Dict(:g_logsigma => sds.sd_sigma)
        @test collect(keys(vc(fit))) == [:g_logsigma]
        @test vc(fit)[:g_logsigma] ≈ fill(sds.sd_sigma^2, 1, 1)
        @test re_sd(fit; scale = :drmtmb, tree)[:g_logsigma] ≈ sds.sd_sigma * h

        fit = drm(both, Gaussian(); data, tree, method)
        sds = gaussian_locscale_phylo_sds(fit)
        @test re_sd(fit) == Dict(:g => sds.sd_mu, :g_logsigma => sds.sd_sigma)
        @test vc(fit)[:g] ≈ fill(sds.sd_mu^2, 1, 1)
        @test vc(fit)[:g_logsigma] ≈ fill(sds.sd_sigma^2, 1, 1)
        @test re_sd(fit; scale = :drmtmb, tree)[:g] ≈ sds.sd_mu * h
        # no draw of the mean field alone for a parametric bootstrap
        @test DRModels._marginal_simulator(fit, data; tree) === nothing
    end
end
