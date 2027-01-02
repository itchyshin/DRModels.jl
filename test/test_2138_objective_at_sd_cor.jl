# Parity tests for `objective_at` with `sd:`, `cor:`, and `phylo_sd:` public labels
# (Refs #2138; API map rows 56 & 149: `objective_at` / `objective_at.drmTMB`).
#
# Reference values pinned against drmTMB 0.9.0 on Totoro (R 4.6.1, OPENBLAS_NUM_THREADS=1)
# using deterministic data so both engines evaluate the exact same likelihood surface.
using DRModels
using Test

function _objective_at_sd_cor_fixture()
    n = 72
    idx = collect(1:n)
    g = ["g" * lpad(string(mod1(i, 9)), 2, '0') for i in idx]
    h = ["h" * lpad(string(mod1(i, 6)), 2, '0') for i in idx]
    x = [-1.2 + 2.4 * (i - 1) / (n - 1) for i in idx]
    ug = [0.55 * sin(mod1(i, 9) * 0.9) for i in idx]
    ug_s = [0.35 * cos(mod1(i, 9) * 0.9 + 0.4) for i in idx]
    uh = [0.30 * cos(mod1(i, 6) * 1.1) for i in idx]
    eps = [0.35 * sin(i * 1.9) + 0.20 * cos(i * 3.1) for i in idx]
    y = [0.5 + 0.7 * x[i] + ug[i] + ug_s[i] * x[i] + uh[i] + eps[i] for i in idx]
    y_het = [0.5 + 0.7 * x[i] + ug[i] + eps[i] * exp(0.35 * cos(mod1(i, 9) * 0.9)) for i in idx]
    cnt = [max(0, round(Int, exp(0.6 + 0.4 * x[i] + 0.5 * ug[i] + 0.3 * sin(i * 1.3)))) for i in idx]
    g_levels = sort(unique(g))
    coords = Dict(g_levels[k] => [cos(k * 0.8), sin(k * 1.1)] for k in eachindex(g_levels))
    return (; data = (; y, y_het, cnt, x, g, h), coords)
end

@testset "objective_at supports drmTMB sd:, cor:, and phylo_sd: labels (#2138)" begin
    fx = _objective_at_sd_cor_fixture()
    d = fx.data

    @testset "Gaussian ML (1 | g): sd:mu:(1 | g)" begin
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
        sd_hat = re_sd(fit)[:g]
        @test sd_hat ≈ 0.368268414231677 atol = 1e-5
        θ0 = copy(fit.theta)
        @test objective_at(fit, Dict("sd:mu:(1 | g)" => sd_hat)) ≈ 44.602709240477807 atol = 1e-6
        @test objective_at(fit; at = Dict("sd:mu:(1 | g)" => 0.7)) ≈ 46.824337433721176 atol = 1e-6
        @test fit.theta == θ0
    end

    @testset "Gaussian REML (1 | g): sd:mu:(1 | g) with GLS mean recomputed" begin
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian();
                  data = d, method = :REML)
        sd_hat = re_sd(fit)[:g]
        @test sd_hat ≈ 0.393365743081660 atol = 1e-5
        @test objective_at(fit, Dict("sd:mu:(1 | g)" => sd_hat)) ≈ 47.469808898577313 atol = 1e-6
        @test objective_at(fit, Dict("sd:mu:(1 | g)" => 0.7)) ≈ 49.126685528860548 atol = 1e-6
        @test_throws ArgumentError objective_at(fit, Dict("fixef:mu:x" => 0.5))
    end

    @testset "Gaussian crossed (1 | g) + (1 | h)" begin
        fit = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)), Gaussian(); data = d)
        sds = re_sd(fit)
        @test objective_at(fit, Dict("sd:mu:(1 | g)" => sds[:g], "sd:mu:(1 | h)" => sds[:h])) ≈ 40.666177722029573 atol = 1e-6
        @test objective_at(fit, Dict("sd:mu:(1 | g)" => 0.8, "sd:mu:(1 | h)" => 0.4)) ≈ 44.153416468991885 atol = 1e-6
    end

    @testset "Gaussian correlated random slope (1 + x | g): sd: and cor:" begin
        fit = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
        @test objective_at(fit, Dict("sd:mu:(1 + x | g):(Intercept)" => 0.6)) ≈ 45.705867351275998 atol = 1e-5
        @test objective_at(fit, Dict("sd:mu:(1 + x | g):x" => 0.5)) ≈ 56.317751709041360 atol = 1e-5
        @test objective_at(fit, Dict("cor:mu:cor((Intercept),x | g)" => 0.25)) ≈ 44.794900592396857 atol = 1e-5
        # Combined SD + cor updates are order-independent
        at_a = [
            "sd:mu:(1 + x | g):(Intercept)" => 0.6,
            "sd:mu:(1 + x | g):x" => 0.5,
            "cor:mu:cor((Intercept),x | g)" => 0.25,
        ]
        at_b = reverse(at_a)
        @test objective_at(fit, at_a) ≈ 51.398646107562769 atol = 1e-5
        @test objective_at(fit, at_b) ≈ objective_at(fit, at_a) atol = 1e-12
    end

    @testset "Poisson (1 | g): sd:mu:(1 | g)" begin
        # Compare against drmTMB under matching Laplace marginal, plus verify default GHQ anchor
        fit_lap = drm(bf(@formula(cnt ~ x + (1 | g))), Poisson(); data = d, marginal = :Laplace)
        sd_lap = re_sd(fit_lap)[:g]
        @test objective_at(fit_lap, Dict("sd:mu:(1 | g)" => sd_lap)) ≈ 100.174010847014756 atol = 1e-5
        @test objective_at(fit_lap, Dict("sd:mu:(1 | g)" => 0.5)) ≈ 105.121189204021846 atol = 1e-5
        fit_ghq = drm(bf(@formula(cnt ~ x + (1 | g))), Poisson(); data = d)
        sd_ghq = re_sd(fit_ghq)[:g]
        @test objective_at(fit_ghq, Dict("sd:mu:(1 | g)" => sd_ghq)) ≈ -loglikelihood(fit_ghq) atol = 1e-6
        @test objective_at(fit_ghq, Dict("sd:mu:(1 | g)" => 0.5)) > -loglikelihood(fit_ghq) + 1.0
    end

    @testset "Gaussian structured spatial(1 | g): phylo_sd:mu" begin
        d_het = (; y = d.y_het, x = d.x, g = d.g)
        fit = drm(bf(@formula(y ~ x + spatial(1 | g)), @formula(sigma ~ 1)), Gaussian();
                  data = d_het, coords = fx.coords)
        sd_hat = re_sd(fit)[:g]
        @test objective_at(fit, Dict("phylo_sd:mu" => sd_hat)) ≈ 31.796757348434021 atol = 1e-5
        @test objective_at(fit, Dict("phylo_sd:mu" => 0.6)) ≈ 31.805702834055232 atol = 1e-5
    end

    @testset "Gaussian sigma random intercept: sd:sigma:(1 | g)" begin
        d_het = (; y = d.y_het, x = d.x, g = d.g)
        fit_lap = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian();
                      data = d_het, marginal = :Laplace)
        sd_lap = re_sd(fit_lap)[:g_logsigma]
        @test objective_at(fit_lap, Dict("sd:sigma:(1 | g)" => sd_lap)) ≈ 51.235411358571639 atol = 1e-5
        @test objective_at(fit_lap, Dict("sd:sigma:(1 | g)" => 0.4)) ≈ 52.353121939866092 atol = 1e-5
        fit_ghq = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data = d_het)
        sd_ghq = re_sd(fit_ghq)[:g_logsigma]
        @test objective_at(fit_ghq, Dict("sd:sigma:(1 | g)" => sd_ghq)) ≈ -loglikelihood(fit_ghq) atol = 1e-6
        @test objective_at(fit_ghq, Dict("sd:sigma:(1 | g)" => 0.4)) > -loglikelihood(fit_ghq)
    end

    @testset "Coupled location-scale (1 | p | g): sd:mu and sd:sigma" begin
        d_het = (; y = d.y_het, x = d.x, g = d.g)
        fit = drm(bf(@formula(y ~ x + (1 | p | g)), @formula(sigma ~ 1 + (1 | p | g))),
                  Gaussian(); data = d_het)
        @test objective_at(fit, Dict("sd:mu:(1 | p | g)" => 0.35)) ≈ 29.956270739412549 atol = 1e-5
        @test objective_at(fit, Dict("sd:sigma:(1 | p | g)" => 0.35)) ≈ 37.353697638509942 atol = 1e-5
    end

    @testset "Same-group independent slope (1 | g) + (0 + x | g): distinct sd targets" begin
        fit_ind = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1)),
                      Gaussian(); data = d)
        sd_int = re_sd(fit_ind)[:g]
        sd_slp = re_sd(fit_ind)[Symbol("g:x")]
        @test objective_at(fit_ind, Dict("sd:mu:(1 | g)" => sd_int,
                                         "sd:mu:(0 + x | g)" => sd_slp)) ≈ -loglikelihood(fit_ind) atol = 1e-6
        o_int = objective_at(fit_ind, Dict("sd:mu:(1 | g)" => 0.9))
        o_slp = objective_at(fit_ind, Dict("sd:mu:(0 + x | g)" => 0.9))
        @test abs(o_int - o_slp) > 1.0
        # Manual theta verification: sd:mu:(0 + x | g) must move ONLY the g:x coordinate.
        θ_slp = copy(fit_ind.theta)
        r_resd = only(r for (p, r) in fit_ind.blocks if p === :resd)
        nms_resd = only(n for (p, n) in fit_ind.coefnames if p === :resd)
        θ_slp[first(r_resd) + findfirst(==("g:x"), nms_resd) - 1] = log(0.9)
        @test o_slp ≈ fit_ind.nll(θ_slp) atol = 1e-12
    end

    @testset "Single-term independent slope (0 + x | g): bare group :resd name" begin
        fit_slp = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1)),
                      Gaussian(); data = d)
        @test objective_at(fit_slp, Dict("sd:mu:(0 + x | g)" => 0.5)) ≈ 62.649039484546 atol = 1e-6
        θ_chk = copy(fit_slp.theta)
        r_s = only(r for (p, r) in fit_slp.blocks if p === :resd)
        θ_chk[first(r_s)] = log(0.5)
        @test objective_at(fit_slp, Dict("sd:mu:(0 + x | g)" => 0.5)) ≈ fit_slp.nll(θ_chk) atol = 1e-12
        # Confirm REML single-term (0 + x | g) also resolves cleanly
        fit_slp_reml = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1)),
                           Gaussian(); data = d, method = :REML)
        @test objective_at(fit_slp_reml, Dict("sd:mu:(0 + x | g)" => re_sd(fit_slp_reml)[:g])) ≈
              -loglikelihood(fit_slp_reml) atol = 1e-6
        # Confirm multi-slope (0 + x | g) + (0 + z | g) does not fall back to bare "g"
        z_cov = [cos(i * 0.7) for i in 1:length(d.y)]
        d_z = (; y = d.y, x = d.x, z = z_cov, g = d.g)
        fit_two_slp = drm(bf(@formula(y ~ x + z + (0 + x | g) + (0 + z | g)), @formula(sigma ~ 1)),
                          Gaussian(); data = d_z)
        o_x = objective_at(fit_two_slp, Dict("sd:mu:(0 + x | g)" => 0.6))
        o_z = objective_at(fit_two_slp, Dict("sd:mu:(0 + z | g)" => 0.6))
        @test abs(o_x - o_z) > 1e-3
    end

    @testset "validation errors on malformed, out-of-range, or unknown sd:/cor:/phylo_sd: labels" begin
        fit_re = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
        fit_cs = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
        fit_fe = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = d)

        @test_throws ArgumentError objective_at(fit_re, Dict("sd:mu:(1 | g)" => 0.0))
        @test_throws ArgumentError objective_at(fit_re, Dict("sd:mu:(1 | g)" => -0.5))
        @test_throws ArgumentError objective_at(fit_re, Dict("sd:g" => 0.3))
        @test_throws ArgumentError objective_at(fit_re, Dict("sd:mu:(1 | nope)" => 0.3))
        @test_throws ArgumentError objective_at(fit_fe, Dict("sd:mu:(1 | g)" => 0.3))
        @test_throws ArgumentError objective_at(fit_cs, Dict("cor:mu:cor((Intercept),x | g)" => 1.0))
        @test_throws ArgumentError objective_at(fit_cs, Dict("cor:mu:cor((Intercept),x | g)" => -1.0))
        @test_throws ArgumentError objective_at(fit_cs, Dict("cor:mu:cor((Intercept),x | g)" => 1.5))
        @test_throws ArgumentError objective_at(fit_re, Dict("cor:mu:cor((Intercept),x | g)" => 0.2))
        @test_throws ArgumentError objective_at(fit_re, Dict("phylo_sd:mu" => 0.5))
    end
end
