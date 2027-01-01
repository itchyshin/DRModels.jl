# #2046: Gaussian `spatial(1 | g)` beside an ordinary `(1 | h)` was refused.
# Reference values are drmTMB 99bb72f65 on the crossed table below
# (`spatial(1 | g, coords = coords) + (1 | h)`, `sigma ~ 1`, ML and REML).
using DRModels
using Test, LinearAlgebra, Statistics

function _spo2046_data()
    phy_effect = [-1.8346643600852663, -0.31398088106335004, -0.84687632140059055,
                  -0.94107324955127258, -0.52815383379211189, 0.42371807888044938,
                  1.6061616395128244, -0.062689573456985392]
    i = 1:224
    g = repeat(1:8; inner = 28)
    h = repeat(repeat(1:7; inner = 4), 8)
    x = sin.(i .* 0.73)
    y = 1.2 .+ 0.47 .* x .+ 0.76 .* phy_effect[g] .+ 0.54 .* cos.(h) .+
        0.32 .* cos.(i .* 0.31) .+ 0.18 .* sin.(i .* 1.13)
    return (; y, x, g = string.(g), h = string.(h))
end

@testset "spatial(1 | g) + (1 | h) fits and matches drmTMB (#2046)" begin
    data = _spo2046_data()
    coords = hcat(cos.(1:8), sin.(1:8))
    form = bf(@formula(y ~ x + (1 | h) + spatial(1 | g)), @formula(sigma ~ 1))
    # drmTMB: logLik, mu intercept, mu slope, log sigma
    reference = ((:ML, -56.556958584730637, 0.99834367935049273, 0.47192570554183427, -1.340713670225987),
                 (:REML, -58.174285162343779, 0.99835281319083335, 0.47195681169879428, -1.3383465686594762))
    D = [norm(coords[a, :] - coords[b, :]) for a in 1:8, b in 1:8]
    range = median(D[a, b] for a in 1:8 for b in (a+1):8)
    K = exp.(-D ./ range) + 1e-6I
    for (method, ll, b0, b1, logσ) in reference
        fit = drm(form, Gaussian(); data, coords, method)
        @test is_converged(fit)
        @test estimation_method(fit) === method
        @test dof(fit) == 5
        @test first(n for (p, n) in fit.coefnames if p === :resd) == ["h", "g"]
        @test loglik(fit) ≈ ll atol = 1e-7
        @test coef(fit, :mu) ≈ [b0, b1] atol = 1e-5
        @test only(coef(fit, :sigma)) ≈ logσ atol = 1e-5
        @test only(coef(fit, :range)) ≈ range
        # The same model written with the kernel as a relatedness matrix.
        viaK = drm(bf(@formula(y ~ x + (1 | h) + relmat(1 | g)), @formula(sigma ~ 1)),
                   Gaussian(); data, K, method)
        @test loglik(fit) ≈ loglik(viaK) atol = 1e-8
        @test coef(fit) ≈ coef(viaK) atol = 1e-6
        # Site labels, not row order, pair `coords` with groups.
        order = [6, 3, 8, 2, 5, 7, 1, 4]
        permuted = drm(form, Gaussian(); data, coords = coords[order, :],
                       ids = string.(order), method)
        @test loglik(permuted) ≈ loglik(fit) atol = 1e-8
        @test ranef(permuted)[:g] ≈ ranef(fit)[:g] atol = 1e-6
    end
    @test_throws ArgumentError drm(form, Gaussian(); data)
    @test_throws ArgumentError drm(form, Gaussian(); data, coords = coords[1:7, :])
end
