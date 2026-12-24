# σ-phylo stored profile CIs honour the requested level (CCE-18 D24-F1).
# The boundary-aware SD intervals that profile_ci = true stores are computed at
# 0.95. Before this fix profile_result / confint returned those same 95% bounds,
# labelled with the caller's level, at every level. Now 0.95 reuses the stored
# bounds unchanged and any other level re-runs the same profile at that level.
using DRModels
using Test, Random, LinearAlgebra

const _D3 = DRModels

function _glsp_level_fixture(seed; sigma_only = false)
    Random.seed!(seed)
    p = 24; m = 4; n = p * m
    phy = random_balanced_tree(p; branch_length = 0.30)
    C = sigma_phy_dense(phy; σ²_phy = 1.0)
    LC = cholesky(Symmetric(C)).L
    u_mu = 0.7 .* (LC * randn(p)); u_sigma = 0.6 .* (LC * randn(p))
    species = repeat(1:p, inner = m)
    x = randn(n)
    y = [0.5 + 0.3 * x[i] + (sigma_only ? 0.0 : u_mu[species[i]]) +
         exp(0.2 + u_sigma[species[i]]) * randn() for i in 1:n]
    return (; y, x, species), phy
end

function _check_levels(fit)
    keys_ = [k for k in (:profile_ci_sd_mu, :profile_ci_sd_sigma) if haskey(fit.scales, k)]
    @test !isempty(keys_)
    r95 = profile_result(fit; level = 0.95)
    r90 = profile_result(fit; level = 0.90)
    r99 = profile_result(fit; level = 0.99)
    @test r95.level == 0.95 && r90.level == 0.90 && r99.level == 0.99
    for (k, param) in ((:profile_ci_sd_mu, :resd_mu), (:profile_ci_sd_sigma, :resd_sigma))
        haskey(fit.scales, k) || continue
        row(r) = only(filter(x -> x.param === param, r.ci))
        a95, a90, a99 = row(r95), row(r90), row(r99)
        # Level 0.95: exactly the stored bounds, as before.
        @test (a95.lower, a95.upper) == Tuple(fit.scales[k])
        # Re-running the profile at 0.95 reproduces the stored bounds, so the
        # recompute uses the same surface the fit stored them from.
        lo, hi = _D3._glsp_recompute_profile_ci(fit, param, 0.95)
        @test lo ≈ a95.lower rtol = 1e-6 atol = 1e-12
        @test hi ≈ a95.upper rtol = 1e-6
        # Narrower at 0.90, wider at 0.99.
        if isfinite(a95.upper)
            @test a90.upper < a95.upper < a99.upper
        else   # an unbounded 95% arm stays unbounded at 0.99
            @test a90.upper <= a95.upper && a99.upper == Inf
        end
        @test a90.lower >= a95.lower >= a99.lower
        a95.lower > 0 && @test a90.lower > a95.lower
        @test a90.lower <= a90.estimate <= a90.upper
        # confint(method = :profile) goes through the same rows.
        ci90 = only(filter(x -> x.param === param, confint(fit; method = :profile, level = 0.90)))
        @test (ci90.lower, ci90.upper) == (a90.lower, a90.upper)
    end
end

@testset "σ-phylo stored profile CIs follow the requested level" begin
    @testset "separate block, ML" begin
        data, phy = _glsp_level_fixture(202612121)
        fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ phylo(1 | species))),
                  Gaussian(); data = data, tree = phy, profile_ci = true)
        _check_levels(fit)
        # parm selection still works at a recomputed level.
        sel = profile_result(fit; level = 0.90, parm = :resd_sigma)
        @test length(sel.ci) == 1 && only(sel.ci).param === :resd_sigma
    end
    @testset "asymmetric (σ-only) block, ML" begin
        data, phy = _glsp_level_fixture(202612122; sigma_only = true)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ phylo(1 | species))),
                  Gaussian(); data = data, tree = phy, profile_ci = true)
        _check_levels(fit)
    end
    @testset "asymmetric (σ-only) block, REML" begin
        data, phy = _glsp_level_fixture(202612122; sigma_only = true)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ phylo(1 | species))),
                  Gaussian(); data = data, tree = phy, profile_ci = true, method = :REML)
        _check_levels(fit)
    end
end
