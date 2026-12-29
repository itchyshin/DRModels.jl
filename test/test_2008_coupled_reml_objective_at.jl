# Refs #2008: the coupled mean + sigma random-intercept REML fit keeps its restricted objective.
using DRModels
using Test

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
    # a moved correlation, against the second parametrisation of the same criterion
    α = copy(fit.theta[end-2:end]); α[3] += 0.3
    Xμ = hcat(ones(189), x); Xσ = ones(189, 1)
    joint = (w, deriv) -> DRModels._gmsc_joint_reml_prior(y, Xμ, Xσ, group, 9, exp(α[1]), exp(α[2]),
                                                          tanh(α[3]), w; deriv = deriv)
    w0 = zeros(21); w0[19:20] .= Xμ \ y; w0[21] = coef(fit, :sigma)[1]
    w, ok = DRModels._gsl_mode(joint, w0)
    @test ok
    F, _, H = joint(w, true)
    ref = F + 0.5 * DRModels.logdet(DRModels.cholesky(DRModels.Symmetric(H))) - 1.5 * log(2π)
    moved = objective_at(fit; at = Dict("fixef:cor:cor(mu, sigma | g)" => α[3]))
    @test moved ≈ ref atol = 1e-5
    @test moved > -loglik(fit)

    @test_throws "integrated out" objective_at(fit; at = Dict("fixef:sigma:(Intercept)" => 0.1))
    @test_throws "REML fit" objective_at(fit; at = Dict("fixef:mu:x" => 0.1))
    # other post-fit verbs still see no stored objective
    @test fit.nll === nothing
    @test_throws ArgumentError DRModels.gradient(fit)
end
