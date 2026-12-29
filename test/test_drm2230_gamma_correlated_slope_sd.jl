# Gamma `(1 + x | id)` on the log mean with coefficient-specific SD formulas, and with constant
# SDs under `marginal = :Laplace` (twin of itchyshin/drmTMB#2230). See drm2230_helpers.jl.
include(joinpath(@__DIR__, "drm2230_helpers.jl"))

@testset "Gamma correlated slope SD regression (drmTMB#2230)" begin
    fam = DRModels.Gamma()
    drm2230_parity("gamma", fam)
    drm2230_recovery("gamma", fam)
    drm2230_layout("gamma", fam)
    drm2230_refusals("gamma", fam)

    @testset "observed weight is k y / mu" begin
        y, eta, lsigma = 1.7, 0.3, log(0.4)
        _, _, w, wE = DRModels._cslope_obs(fam, y, eta, (; lsigma = [lsigma]), 1)
        @test w ≈ exp(-2lsigma) * y / exp(eta)
        @test wE ≈ exp(-2lsigma)
    end

    @testset "nested independent model; default route unchanged" begin
        dat = DRM2230.data("gamma", "small")
        block = drm(DRM2230.form("plain"), fam; data = dat, marginal = :Laplace, se = false)
        indep = drm(bf(@formula(y ~ x + (1 | id) + (0 + x | id)), @formula(sigma ~ 1)), fam; data = dat)
        @test block.loglik >= indep.loglik - 1e-6
        # At rho = 0 the block is the independent model.
        at0 = [indep.theta[1:3]; coef(indep, :resd); 0.0]
        @test block.nll(at0) ≈ -indep.loglik atol = 1e-8
        # Without SD formulas `marginal = :LA` stays the quadrature route.
        default = drm(DRM2230.form("plain"), fam; data = dat)
        @test default.marginal === :LA
        @test length(coef(default, :recov)) == 3
    end
end
