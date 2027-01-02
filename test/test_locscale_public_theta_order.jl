# #1660 option A: `fit.nll` of a coupled location-scale fit accepts `fit.theta`
# in public :recov order [logL11, logL22, L21]. The engine `LocScaleObjective`
# still reads [logL11, L21, logL22], and callers that need that packing unwrap it.
using DRModels
using Test, Random, LinearAlgebra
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
    engine = DRModels._locscale_engine(fit.nll)
    @test engine isa DRModels.LocScaleObjective
    @test !(fit.nll isa DRModels.LocScaleObjective)
    θ = Vector{Float64}(fit.theta)
    perm = DRModels._ls_recov_perm(engine)
    @test fit.nll(θ) ≈ -loglik(fit) atol = 1e-8
    @test engine(θ[perm]) ≈ -loglik(fit) atol = 1e-8
    @test abs(engine(θ) + loglik(fit)) > 1      # the engine call stays engine-order
    wrapped = DRModels._public_order_objective(fit.nll)
    @test wrapped(θ) ≈ -loglik(fit) atol = 1e-8

    @test maximum(abs, gradient(fit)) < 1e-4
    @test maximum(abs, DRModels._ls_objective_gradient(engine, θ[perm])) < 1e-6
    H = hessian(fit)
    @test size(H) == (length(θ), length(θ))
    @test all(isfinite, H)
    @test DRModels._fit_objective_gradient(fit) !== nothing
    @test isfinite(DRModels._relative_objective_gradient(fit))
    @test convergence_status(fit) === :boundary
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

# The stored value at `fit.theta` must be the same function the finite-difference
# Hessian evaluates around it: pinning it to `-loglik(fit)` (a ~1e-11 offset) put
# errors of order 1 into `hessian(fit)`.
@testset "coupled location-scale hessian agrees with vcov (#1660)" begin
    rng = MersenneTwister(1)
    G, m = 10, 8
    g = repeat(1:G, inner=m)
    x = repeat(collect(range(-1, 1; length=m)), G)
    a = randn(rng, G)
    b = 0.5a .+ sqrt(0.75) .* randn(rng, G)
    eta = 0.7 .+ 0.5 .* x .+ 0.4 .* a[g]
    psi = 1.0 .+ 0.35 .* b[g]
    y = [(s = exp(psi[i]); Float64(rand(rng, Distributions.Gamma(s, exp(eta[i]) / s))))
         for i in eachindex(g)]
    fit = drm(bf(@formula(y ~ x + (1 | p | species)), @formula(sigma ~ x + (1 | p | species))),
              Gamma(); data=(; y, x, species=g))
    se_vcov = sqrt.(diag(vcov(fit)))
    se_hess = sqrt.(diag(inv(hessian(fit))))
    @test maximum(abs.(se_hess .- se_vcov) ./ se_vcov) < 1e-3
end
