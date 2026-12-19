# Issue #1366: Gaussian `(1 | p | g)` in mu and sigma, ML, true correlation near 1.
# At atanh(rho) ~ 8 the prior precision 1 / (1 - rho^2) is ~1e8, so the inner-mode gradient has a
# roundoff floor (~1e-9) above the absolute 1e-9 test of `_gsl_mode`. Newton sat at the exact mode, the
# mode solve reported failure and the outer objective returned the 1e18 sentinel, ending the fit with
# logLik = -1e18 although drmTMB 0.8.1 reaches logLik -440.4357 on the same data (320 rows, 80 groups
# of 4, fixtures/gaussian_musigma_corr_ml_near1/data.csv, copied from the issue reproducer).
# The reference value -440.4357 is the one quoted in the issue for drmTMB 0.8.1; the tolerance is 5e-3
# because the likelihood is flat in atanh(rho) here (drmTMB stops at 10.7, this route at about 8-9).
using DRModels, Test, DelimitedFiles, Logging, LinearAlgebra

@testset "Gaussian (1|p|g) mu+sigma ML, correlation near 1 (#1366)" begin
    raw, hdr = readdlm(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_ml_near1", "data.csv"),
                       ','; header = true)
    d = (; y = Float64.(raw[:, 1]), x1 = Float64.(raw[:, 2]), x2 = Float64.(raw[:, 3]),
         g = String.(raw[:, 4]))
    f = bf(@formula(y ~ x1 + x2 + (1 | p | g)), @formula(sigma ~ 1 + x1 + (1 | p | g)))
    fit = with_logger(NullLogger()) do
        drm(f, Gaussian(); data = d)
    end
    @test fit.loglik > -1e17                       # not the failed-objective sentinel
    @test isapprox(fit.loglik, -440.4357; atol = 5e-3)
    # fixed effects and both log SDs agree with drmTMB to the issue's four digits
    @test isapprox(fit.theta[1:5], [0.5725, 0.4546, -0.3349, -0.2487, 0.385]; atol = 5e-3)
    @test isapprox(fit.theta[6:7], [-0.5249, -1.5076]; atol = 5e-3)
    @test fit.theta[end] > 6                       # correlation at the edge (atanh scale)
end

@testset "_gsl_mode damping seed excludes prior_prec at near-1 correlation" begin
    raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_ml_near1", "data.csv"),
                     ','; header = true)
    y = Float64.(raw[:, 1])
    x1 = Float64.(raw[:, 2])
    x2 = Float64.(raw[:, 3])
    g_raw = String.(raw[:, 4])
    ug = unique(g_raw)
    gmap = Dict(k => i for (i, k) in enumerate(ug))
    gidx = [gmap[s] for s in g_raw]
    G = length(ug)

    # Outer parameter point from the near-1 ML trajectory where atanh(rho) = 8.6606
    # (prior_prec = 1 / (1 - rho^2) ≈ 8.33e6) and H(0) is indefinite (min eigval ≈ -0.474).
    # Without subtracting prior_prec from diag(H) in the damping seed, lam starts at ~8326,
    # overdamping the weak va ≈ vb direction so _gsl_mode from zeros(2G) fails on every Julia/BLAS build.
    θhat = [0.5725054725589895, 0.45461168007661573, -0.33494343559789264,
            -0.24872648813841547, 0.3849628732997767, -0.5248586419122607,
            -1.5075537963342218, 8.66058154767932]
    Xμ = hcat(ones(length(y)), x1, x2)
    Xσ = hcat(ones(length(y)), x1)
    mu0 = Xμ * θhat[1:3]
    eta0 = Xσ * θhat[4:5]
    c = fill(exp(θhat[6]), length(y))
    d = fill(exp(θhat[7]), length(y))
    ρ = tanh(θhat[8])
    sr = 1 / (1 - ρ * ρ)
    joint = (v, deriv) -> DRModels._gsl_joint(
        Gaussian(), y, mu0, eta0, gidx, c, gidx, d, nothing,
        @view(v[1:G]), @view(v[(G + 1):(2G)]), G, G; deriv = deriv, rho = ρ)

    v, ok = DRModels._gsl_mode(joint, zeros(2G); prior_prec = sr)
    @test ok
    F, g, H = joint(v, true)
    C = cholesky(Symmetric(H); check = false)
    @test issuccess(C)
    @test dot(g, C \ g) < 1e-14
    loglik = -(F + 0.5 * logdet(C) + 0.5 * G * log(1 - ρ * ρ))
    @test isapprox(loglik, -440.4357; atol = 5e-3)

    # Cap boundary: if lam * 10 > 1e12, try lam = 1e12 once before failing,
    # and still return ok == false if H + 1e12 * I is not PD.
    # For H = diag(0.0, -8e11), initial lam = 1e-3 * (4e11 + 1) ≈ 4e8; the 10x ladder hits
    # ~4e11 (still indefinite), then tries the 1e12 cap (H + 1e12*I = diag(1e12, 2e11), PD)
    # and steps straight to the exact mode v = [0.0, 0.0].
    joint_cap_ok = function (v, deriv)
        if abs(v[2]) < 1e-12
            return 0.0, [0.0, 0.0], [1.0 0.0; 0.0 1.0]
        end
        Fval = 2e11 * abs(v[2])
        gval = deriv ? [0.0, sign(v[2]) * 2e11] : nothing
        Hval = deriv ? [0.0 0.0; 0.0 -8e11] : nothing
        return Fval, gval, Hval
    end
    vc, okc = DRModels._gsl_mode(joint_cap_ok, [0.0, 1.0])
    @test okc
    @test maximum(abs, vc) < 1e-12

    fail_calls = Ref(0)
    joint_cap_fail = (v, deriv) -> (fail_calls[] += 1; (1.0, (deriv ? [1.0] : nothing), (deriv ? fill(-2e12, 1, 1) : nothing)))
    vf, okf = DRModels._gsl_mode(joint_cap_fail, [1.0])
    @test !okf
    @test vf == [1.0]
    @test fail_calls[] == 1
end
