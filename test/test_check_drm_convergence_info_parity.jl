using Test, DRModels, Random
import Distributions

# Scorecard contracts: ft_check_drm and ft_convergence_info.
# The Julia counterparts of drmTMB's convergence_info fields are the fit's
# convergence flag, is_converged, convergence_status and check_drm diagnostics.
# control_info reports explicit controls, not optimizer convergence.
@testset "ft_check_drm / ft_convergence_info: cross-family parity" begin
    rng = Random.Xoshiro(20261223)
    ng, per_group = 20, 10
    n = ng * per_group
    x = 2.0 .* rand(rng, n) .- 1.0
    z = 2.0 .* rand(rng, n) .- 1.0
    g = repeat(string.(1:ng); inner = per_group)

    # Generate responses on each family's natural scale. Keep dispersion and
    # random-intercept variation well identified in these interior fits.
    location = 0.5 .+ 0.8 .* x
    scale = exp.(-0.3 .+ 0.6 .* z)
    y_gaussian = location .+ scale .* randn(rng, n)
    mu = exp.(0.9 .+ 0.6 .* x)
    y_poisson = [rand(rng, Distributions.Poisson(m)) for m in mu]
    size_nb = 2.0
    y_nb = [rand(rng, Distributions.NegativeBinomial(size_nb, size_nb / (size_nb + m))) for m in mu]
    y_gamma = [rand(rng, Distributions.Gamma(5.0, m / 5.0)) for m in mu]
    p = 1.0 ./ (1.0 .+ exp.(-location))
    y_beta = [rand(rng, Distributions.Beta(12.0 * q, 12.0 * (1.0 - q))) for q in p]
    intercepts = 0.9 .* randn(rng, ng)
    y_ri = location .+ repeat(intercepts; inner = per_group) .+ 0.5 .* randn(rng, n)

    location_scale = bf(@formula(y ~ x), @formula(sigma ~ z))
    mean_only = bf(@formula(y ~ x))
    random_intercept = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))
    gaussian_data = (; y = y_gaussian, x, z)

    function check_convergence_contract(fit, expected)
        converged = DRModels.is_converged(fit)
        @test converged === expected
        @test fit.converged === converged
        @test (string(DRModels.convergence_status(fit)) == "converged") === expected

        # Exercise the aggregate accessor on versions exposing it directly;
        # the individual convergence accessors above are always required.
        if isdefined(DRModels, :convergence_info)
            info = DRModels.convergence_info(fit)
            @test info.converged === converged
        end

        ck = check_drm(fit)
        @test ck.ok === expected
        @test !isempty(strip(sprint(show, ck)))
        return ck
    end

    cases = (
        ("Gaussian location-scale", location_scale, DRModels.Gaussian(), gaussian_data),
        ("Poisson", mean_only, DRModels.Poisson(), (; y = y_poisson, x)),
        ("NegBinomial2", mean_only, DRModels.NegBinomial2(), (; y = y_nb, x)),
        ("Gamma", mean_only, DRModels.Gamma(), (; y = y_gamma, x)),
        ("Beta", mean_only, DRModels.Beta(), (; y = y_beta, x)),
        ("Gaussian random intercept", random_intercept, DRModels.Gaussian(), (; y = y_ri, x, g)),
    )

    for (label, spec, family, data) in cases
        @testset "$label" begin
            fit = drm(spec, family; data = data)
            ck = check_convergence_contract(fit, true)
            @test isfinite(ck.max_abs_grad)
            @test 0.0 <= ck.max_abs_grad < 1e-3

            # Ordinary fits have no explicit control or weights report.
            @test DRModels.control_info(fit) === nothing
        end
    end

    @testset "Iteration limit flags non-convergence" begin
        # Reuse the heteroscedastic data: unlike a constant-scale Gaussian
        # model, the scale regression requires iterative optimization.
        fit = drm(location_scale, DRModels.Gaussian(); data = gaussian_data, control = DRMControl(maxit = 1))
        check_convergence_contract(fit, false)
    end
end
