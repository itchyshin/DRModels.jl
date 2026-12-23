# #1660: `fit.nll` of a coupled location-scale fit is a `LocScaleObjective` that
# reads the engine packing [logL11, L21, logL22], while `fit.theta` is in public
# :recov order [logL11, logL22, L21]. Public accessors that evaluate the
# objective at `fit.theta` must permute first.
using DRModels
using Test, Random
import Distributions

@testset "locscale public theta order (#1660)" begin
    Random.seed!(20_260_831)
    G, m = 4, 8
    n = G * m
    species = repeat(1:G, inner=m)
    x = repeat(range(-1.0, 1.0; length=m), G)
    re_mu = 0.16 .* randn(G)
    re_sigma = 0.10 .* randn(G)
    eta = 0.70 .+ 0.55 .* x .+ re_mu[species]
    psi = 1.05 .+ re_sigma[species]
    y = [begin
        shape = exp(psi[i]); mu = exp(eta[i])
        Float64(rand(Distributions.Gamma(shape, mu / shape)))
    end for i in 1:n]
    fit = drm(bf(@formula(y ~ x + (1 | profile_thread | species)),
                 @formula(sigma ~ 1 + (1 | profile_thread | species))),
              Gamma(); data=(; y, x, species), se=false)
    @test fit.nll isa DRModels.LocScaleObjective
    θ = Vector{Float64}(fit.theta)
    perm = DRModels._ls_recov_perm(fit.nll)
    @test fit.nll(θ[perm]) ≈ -loglik(fit) atol = 1e-8
    @test abs(fit.nll(θ) + loglik(fit)) > 1      # the raw call stays engine-order
    wrapped = DRModels._public_order_objective(fit.nll)
    @test wrapped(θ) ≈ -loglik(fit) atol = 1e-8

    @test maximum(abs, gradient(fit)) < 1e-4
    @test maximum(abs, DRModels._ls_objective_gradient(fit.nll, θ[perm])) < 1e-6
    H = hessian(fit)
    @test size(H) == (length(θ), length(θ))
    @test all(isfinite, H)
    @test DRModels._fit_objective_gradient(fit) !== nothing
    @test isfinite(DRModels._relative_objective_gradient(fit))
    @test convergence_status(fit) isa Symbol
    @test DRModels._map_objective_nll(fit) ≈ -loglik(fit) atol = 1e-8
end

@testset "locscale curvature, status and profile_curve in public order (#1660)" begin
    rng = MersenneTwister(1660)
    G, m = 20, 12
    species = repeat(1:G, inner=m)
    x = repeat(range(-1.0, 1.0; length=m), G)
    a = randn(rng, G); b = 0.5 .* a .+ sqrt(0.75) .* randn(rng, G)
    eta = 0.7 .+ 0.55 .* x .+ 0.5 .* a[species]
    psi = 1.05 .+ 0.4 .* b[species]
    y = [(s = exp(psi[i]); mu = exp(eta[i]); Float64(rand(rng, Distributions.Gamma(s, mu / s))))
         for i in eachindex(eta)]
    f = bf(@formula(y ~ x + (1 | p | species)), @formula(sigma ~ 1 + (1 | p | species)))
    fit = drm(f, DRModels.Gamma(); data=(; y, x, species))
    fit0 = drm(f, DRModels.Gamma(); data=(; y, x, species), se=false)

    # the Hessian and the covariance were computed separately; they agree only in one order
    @test inv(hessian(fit)) ≈ vcov(fit) rtol = 1e-2
    # leaving out the standard errors does not change the status
    @test convergence_status(fit) === :converged
    @test DRModels._twin_objective_curvature(fit0).positive_definite
    @test convergence_status(fit0) === :converged

    # `profile_curve` took its reference from the wrong order and stopped with "below_reference"
    for k in eachindex(fit.theta)
        pc = profile_curve(fit, k; npoints=5, span=1.0)
        @test pc.deviance[3] == 0
        @test all(d -> 0.05 < d < 4, pc.deviance[[1, 2, 4, 5]])
    end
end
