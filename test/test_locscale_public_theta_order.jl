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
end
