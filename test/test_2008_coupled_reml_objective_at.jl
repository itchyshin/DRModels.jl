# Refs #2008: the coupled mean + sigma random-intercept REML fit keeps its restricted objective.
using DRModels
using Test, LinearAlgebra

@testset "objective_at on a coupled Gaussian REML fit (#2008)" begin
    i = 1:189
    group = mod.(i .- 1, 9) .+ 1
    x = sin.(0.73 .* i)
    e = 0.25 .* cos.(0.31 .* i) .+ 0.13 .* sin.(1.13 .* i)
    y = 1.2 .+ 0.47 .* x .+ 0.64 .* cos.(group) .+
        exp.(0.6 .* cos.(group) .+ 0.4 .* sin.(group)) .* e
    data = (; y, x, g = string.(group))
    f = bf(@formula(y ~ x + (1 | pair | g)), @formula(sigma ~ 1 + (1 | pair | g)))
    fit = drm(f, Gaussian(); data, method = :REML)

    # the fitted value (the empty move is refused, so set one coefficient to its estimate)
    @test objective_at(fit; at = Dict("fixef:resd:g" => coef(fit, :resd)[1])) ≈ -loglik(fit) atol = 1e-8
    # drmTMB 99bb72f65, values quoted in the issue
    @test loglik(fit) ≈ -12.044785904936717 atol = 1e-6
    @test objective_at(fit; at = Dict("fixef:resd:g" => log(0.47))) ≈ 12.046477693208949 atol = 1e-6
    # a moved correlation, against the Laplace value written out here: latent w = (a, b, beta),
    # a mean shifts, b log-SD shifts, (a, b) bivariate normal per group
    α = copy(fit.theta[end-2:end]); α[3] += 0.3
    c, d, ρ = exp(α[1]), exp(α[2]), tanh(α[3])
    function F(w)
        a, b = w[1:9], w[10:18]
        η = w[21] .+ b[group]
        r = y .- w[19] .- w[20] .* x .- a[group]
        quad = sum(abs2, a ./ c) - 2ρ * sum(a .* b) / (c * d) + sum(abs2, b ./ d)
        return sum(η .+ 0.5 .* r .^ 2 .* exp.(-2 .* η)) + 189 / 2 * log(2π) +
               quad / (2 * (1 - ρ^2)) + 9 * log(c * d * sqrt(1 - ρ^2))
    end
    # damped Newton from the fitted effects
    w = vcat(fit.ranef[:g], fit.ranef[:g_logsigma], coef(fit, :mu), coef(fit, :sigma))
    for _ in 1:200
        g = DRModels.ForwardDiff.gradient(F, w)
        maximum(abs, g) < 1e-10 && break
        H = Symmetric(DRModels.ForwardDiff.hessian(F, w))
        δ = (H + (isposdef(H) ? 0.0 : 1 - minimum(eigvals(H))) * I) \ g
        # Near the mode, the drop can be smaller than Float64 summation error.
        # Compare the objective at the two Float64 points in higher precision.
        current = F(BigFloat.(w))
        t = 1.0
        while t > 1e-8 && !(F(BigFloat.(w .- t .* δ)) <= current)
            t /= 2
        end
        t <= 1e-8 && break
        w .-= t .* δ
    end
    @test maximum(abs, DRModels.ForwardDiff.gradient(F, w)) < 1e-8
    H = DRModels.ForwardDiff.hessian(F, w)
    ref = F(w) + 0.5 * logdet(cholesky(Symmetric(H))) - 1.5 * log(2π)
    moved = objective_at(fit; at = Dict("fixef:cor:cor(mu, sigma | g)" => α[3]))
    @test moved ≈ ref atol = 1e-5
    @test moved > -loglik(fit)

    @test_throws "integrated out" objective_at(fit; at = Dict("fixef:sigma:(Intercept)" => 0.1))
    @test_throws "REML fit" objective_at(fit; at = Dict("fixef:mu:x" => 0.1))
    # other post-fit verbs still see no stored objective
    @test fit.nll === nothing
    @test_throws ArgumentError DRModels.gradient(fit)
end
