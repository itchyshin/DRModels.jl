# Parity tests for `phylo_interaction` with `offset(...)` across Gaussian (intercept,
# varying sigma, and slope), Poisson, and NegBinomial2 (Refs #2138; API map row 58).
#
# Reference values pinned against drmTMB 0.9.0 on Totoro (R 4.6.1, OPENBLAS_NUM_THREADS=1)
# using deterministic balanced 4x4 trees and deterministic responses.
using DRModels
using Test

function _phylo_interaction_offset_fixture()
    t1 = "((h1:1,h2:1):1,(h3:1,h4:1):1);"
    t2 = "((p1:1,p2:1):1,(p3:1,p4:1):1);"
    hosts_u = ["h1", "h2", "h3", "h4"]
    partners_u = ["p1", "p2", "p3", "p4"]
    # Match R's expand.grid(host = ..., partner = ...): host varies fastest
    grid_h = [h for _ in partners_u for h in hosts_u]
    grid_p = [p for p in partners_u for _ in hosts_u]
    n_each = 5
    host = repeat(grid_h; inner = n_each)
    partner = repeat(grid_p; inner = n_each)
    n = length(host)
    idx = collect(1:n)
    x = [-1.0 + 2.0 * (i - 1) / (n - 1) for i in idx]
    z = [cos(i * 0.35) for i in idx]
    off = [0.5 * sin(i * 0.6) for i in idx]
    pair_idx = [(i - 1) ÷ n_each + 1 for i in idx]
    u_pair = [0.9 * sin(p * 0.8) + 0.5 * cos(p * 1.3) for p in pair_idx]
    y = [0.7 + 0.45 * x[i] + off[i] + u_pair[i] + 0.35 * sin(i * 2.1) for i in idx]
    y_slp = [0.7 + 0.45 * x[i] + off[i] + x[i] * u_pair[i] + 0.35 * sin(i * 2.1) for i in idx]
    cnt = [max(0, round(Int, exp(0.8 + 0.4 * x[i] + off[i] + 0.8 * u_pair[i] + 0.35 * sin(i * 2.3)))) for i in idx]
    od = [iseven(i) ? 1.9 : 0.35 for i in idx]
    cnt_od = [max(0, round(Int, exp(1.1 + 0.4 * x[i] + off[i] + 0.8 * u_pair[i]) * od[i])) for i in idx]
    data = (; y, y_slp, cnt, cnt_od, x, z, off, host, partner)
    nd = (; x = [-0.5, 0.5], z = [0.2, -0.4], off = [0.3, -0.6],
          host = ["h1", "h3"], partner = ["p2", "p4"])
    return (; data, nd, t1, t2)
end

@testset "phylo_interaction supports offset(...) matching drmTMB 0.9.0 (#2138)" begin
    fx = _phylo_interaction_offset_fixture()
    d = fx.data
    nd = fx.nd
    grp = Symbol("host:partner")

    @testset "Gaussian intercept with offset (constant sigma)" begin
        fit = drm(
            bf(@formula(y ~ x + offset(off) + phylo_interaction(1 | host:partner)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            tree1 = fx.t1,
            tree2 = fx.t2,
        )
        @test fit.converged
        @test loglikelihood(fit) ≈ -37.416937098011083 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.705160841226284, -0.144180771867973] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-1.293954573442798] atol = 1e-5
        @test re_sd(fit)[grp] ≈ 0.768698635295445 atol = 1e-5
        @test fitted(fit)[1:3] ≈ [1.335083277890996, 1.515131438053852, 1.532385564386096] atol = 1e-5
        @test predict(fit, nd) ≈ [1.077251227160271, 0.033070455292298] atol = 1e-5
    end

    @testset "Gaussian intercept with offset (varying sigma ~ z)" begin
        fit = drm(
            bf(@formula(y ~ x + offset(off) + phylo_interaction(1 | host:partner)), @formula(sigma ~ z)),
            Gaussian();
            data = d,
            tree1 = fx.t1,
            tree2 = fx.t2,
        )
        @test fit.converged
        @test loglikelihood(fit) ≈ -37.416915989688086 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.705151350971650, -0.144216465461605] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-1.293956769716430, -0.000801145238433] atol = 1e-5
        @test re_sd(fit)[grp] ≈ 0.768697646207463 atol = 1e-5
        @test fitted(fit)[1:3] ≈ [1.335124248699915, 1.515171505227488, 1.532424727924451] atol = 1e-5
        @test predict(fit, nd) ≈ [1.077259583702453, 0.033043118240848] atol = 1e-5
    end

    @testset "Gaussian slope phylo_interaction(0 + x | host:partner) with offset" begin
        fit = drm(
            bf(@formula(y_slp ~ x + offset(off) + phylo_interaction(0 + x | host:partner)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            tree1 = fx.t1,
            tree2 = fx.t2,
        )
        @test fit.converged
        @test loglikelihood(fit) ≈ -22.295518622802341 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.791760454039113, 0.382677733215795] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-1.296964901807707] atol = 1e-5
        @test re_sd(fit)[grp] ≈ 0.559924382896290 atol = 1e-5
        @test fitted(fit)[1:3] ≈ [-0.196999023472593, 0.018878541401077, 0.071962072444137] atol = 1e-5
        @test predict(fit, nd) ≈ [0.900421587431216, 0.383099320647010] atol = 1e-5
    end

    @testset "Poisson intercept with offset" begin
        fit = drm(
            bf(@formula(cnt ~ x + offset(off) + phylo_interaction(1 | host:partner))),
            Poisson();
            data = d,
            tree1 = fx.t1,
            tree2 = fx.t2,
        )
        @test fit.converged
        @test loglikelihood(fit) ≈ -136.481751880645533 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.888237385180830, -0.029232316564028] atol = 1e-5
        @test re_sd(fit)[grp] ≈ 0.489983267332721 atol = 1e-5
        @test fitted(fit)[1:3] ≈ [3.569055313052312, 4.285594105742542, 4.372886878940148] atol = 1e-4
        @test predict(fit, nd) ≈ [3.329604550919074, 1.314716728583764] atol = 1e-5
    end

    @testset "NegBinomial2 intercept with offset" begin
        fit = drm(
            bf(@formula(cnt_od ~ x + offset(off) + phylo_interaction(1 | host:partner)), @formula(sigma ~ 1)),
            NegBinomial2();
            data = d,
            tree1 = fx.t1,
            tree2 = fx.t2,
        )
        @test fit.converged
        @test loglikelihood(fit) ≈ -195.371388102067812 atol = 1e-6
        @test coef(fit, :mu) ≈ [1.302019543098790, 0.024169233754614] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-0.418219698584824] atol = 1e-5
        @test re_sd(fit)[grp] ≈ 0.408232301806186 atol = 1e-5
        @test fitted(fit)[1:3] ≈ [4.570191622533086, 5.495146896092203, 5.614662457580516] atol = 1e-4
        @test predict(fit, nd) ≈ [4.903429833237429, 2.042356238027277] atol = 1e-5
    end

    @testset "offset on sigma remains refused" begin
        @test_throws ArgumentError drm(
            bf(@formula(y ~ x + phylo_interaction(1 | host:partner)), @formula(sigma ~ 1 + offset(off))),
            Gaussian();
            data = d,
            tree1 = fx.t1,
            tree2 = fx.t2,
        )
    end
end
