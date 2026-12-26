module TestW19BFixedPriorsApiParity

using Test, DRModels

@testset "drmTMB prior constructor parity" begin
    args = (; dpar=:mu, coef="x", scale=2, df=5)
    t = drm_prior_student_t(; args..., location=-1)
    @test t.mean == -1
    @test drm_prior_student_t(; args..., mean=-1) === t
    @test drm_prior_student_t(; args...).mean == 0
    @test_throws ArgumentError drm_prior_student_t(; args..., mean=0, location=0)
    @test_throws ArgumentError drm_prior_student_t(; args..., mean=1, location=-1)

    @test drm_prior_normal(:mu, "x", -1, 2) ===
          drm_prior_normal(dpar=:mu, coef="x", mean=-1, sd=2)
    @test drm_prior_ridge(:sigma, "x", 0.5) ===
          drm_prior_ridge(dpar=:sigma, coef="x", lambda=0.5)
    @test drm_prior_student_t(:mu, "x", -1, 2, 5) === t

    allargs = (; dpar="mu", coef="all", intercept="exclude")
    @test drm_prior_normal("mu", "all", 1, 2, "exclude") ===
          drm_prior_normal(; allargs..., mean=1, sd=2)
    @test drm_prior_ridge("mu", "all", 3, "exclude") ===
          drm_prior_ridge(; allargs..., lambda=3)
    @test drm_prior_student_t("mu", "all", 1, 2, 5, "exclude") ===
          drm_prior_student_t(; allargs..., location=1, scale=2, df=5)

    sd = drm_prior_sd_gamma(dpar=:mu, group="site", coef="(Intercept)", shape=3, rate=0.5)
    @test drm_prior_sd_gamma(:mu, "site", "(Intercept)", 3, 0.5) === sd
    @test drm_prior_sd_gamma("site", 3, 0.5) === sd
    @test drm_prior_residual_sd_gamma(3, 0.5) ===
          drm_prior_residual_sd_gamma(dpar=:sigma, coef="(Intercept)", shape=3, rate=0.5)

    # Both APIs allow a zero ridge penalty.
    @test drm_prior_ridge(:mu, "x", 0) === drm_prior_ridge(dpar=:mu, coef="x", lambda=0)
    for x in (-1, Inf, -Inf, NaN)
        @test_throws ArgumentError drm_prior_ridge(:mu, "x", x)
    end
    for x in (0, -1, Inf, -Inf, NaN)
        @test_throws ArgumentError drm_prior_normal(:mu, "x", 0, x)
        @test_throws ArgumentError drm_prior_student_t(:mu, "x", 0, x, 5)
        @test_throws ArgumentError drm_prior_student_t(:mu, "x", 0, 2, x)
        @test_throws ArgumentError drm_prior_sd_gamma("site", 3, x)
        @test_throws ArgumentError drm_prior_residual_sd_gamma(3, x)
    end
    for shape in (1, 0.5, 0, -1, Inf, NaN)
        @test_throws ArgumentError drm_prior_sd_gamma("site", shape, 2)
        @test_throws ArgumentError drm_prior_residual_sd_gamma(shape, 2)
    end
    @test_throws ArgumentError drm_prior_sd_gamma(:sigma, "site", "(Intercept)", 3, 2)
    @test_throws ArgumentError drm_prior_sd_gamma(:mu, "site", "x", 3, 2)
    @test_throws ArgumentError drm_prior_sd_gamma("", 3, 2)
    @test_throws ArgumentError drm_prior_residual_sd_gamma(dpar=:mu, shape=3, rate=2)
    @test_throws ArgumentError drm_prior_residual_sd_gamma(coef="x", shape=3, rate=2)
    @test_throws ArgumentError drm_prior_student_t(; args..., mean=Inf)

    prior_method(m) = startswith(String(m.name), "drm_prior_")
    @test isempty(filter(pair -> any(prior_method, pair), Test.detect_ambiguities(DRModels)))
end

end
