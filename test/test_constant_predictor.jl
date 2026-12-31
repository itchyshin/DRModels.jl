# A predictor that never varies has no estimable effect. The fit must say so and name it:
# an error for an `sd()` formula (the convention for a rank-deficient group-level design), the
# `fixed_effect_rank_deficiency` warning for the other parameters.

using DRModels, Test, Random, LinearAlgebra, Logging

function _constpred_newick(prefix, d, depth)
    d == 0 && return "$(prefix):$(1 / depth)"
    l = _constpred_newick(prefix * "a", d - 1, depth)
    r = _constpred_newick(prefix * "b", d - 1, depth)
    return d == depth ? "($l,$r);" : "($l,$r):$(1 / depth)"
end

_constpred_quiet(f) = with_logger(f, NullLogger())

@testset "a predictor that never varies is named" begin
    rng = MersenneTwister(20261228)
    tree = _constpred_newick("t", 4, 4)
    species = repeat(DRModels.augmented_phy(tree).leaf_names; inner = 10)
    G, n = 16, length(species)
    x = randn(rng, n)
    w = repeat(range(-1.0, 1.0; length = G), inner = 10)
    u = repeat(0.6 .* randn(rng, G), inner = 10)
    eta = 0.3 .+ 0.5 .* x .+ u
    yg = eta .+ randn(rng, n)
    y2 = 0.5 .* yg .+ randn(rng, n)
    y = Int.(rand(rng, n) .< 1 ./ (1 .+ exp.(-eta)))
    cnt = rand(rng, 0:4, n)
    z = fill(2.0, n)
    data = (; y, yg, y2, cnt, x, z, w = collect(w), species, zero = zeros(n))
    phy_sd(rhs) = bf(@formula(y ~ x + phylo(1 | species)), rhs)

    @testset "sd formulas are refused" begin
        for (f, fam, kw) in (
                (phy_sd(@formula(sd(species, phylogenetic) ~ z)), Binomial(), (; tree)),
                (phy_sd(@formula(sd(species, phylogenetic) ~ zero)), Binomial(), (; tree)),
                (bf(@formula(y ~ x + (1 | species)), @formula(sd(species) ~ z)), Binomial(), (;)),
                (bf(@formula(cnt ~ x + (1 | species)), @formula(sd(species) ~ z)), Poisson(), (;)),
                (bf(@formula(yg ~ x + (1 | species)), @formula(sd(species) ~ z)), Gaussian(), (;)),
                (bf(@formula(yg ~ x + phylo(1 | species)),
                    @formula(sd(species, phylogenetic) ~ z)), Gaussian(), (; tree)))
            err = _constpred_quiet() do
                try
                    drm(f, fam; data, kw...)
                    nothing
                catch e
                    e
                end
            end
            @test err isa ArgumentError
            msg = err === nothing ? "" : sprint(showerror, err)
            @test occursin("never varies", msg)
            @test occursin("`z`", msg) || occursin("`zero`", msg)
        end
    end

    @testset "constant only among the rows used" begin
        # One whole group has no observed response and is the only one with another value.
        yna = Vector{Union{Missing,Float64}}(yg)
        yna[(end - 9):end] .= missing
        zna = vcat(fill(2.0, n - 10), fill(9.0, 10))
        d = (; data..., yg = yna, z = zna)
        f = bf(@formula(yg ~ x + (1 | species)), @formula(sd(species) ~ z))
        @test_throws "never varies" _constpred_quiet(() -> drm(f, Gaussian(); data = d))

        for (f, block) in ((bf(@formula(yg ~ z)), :mu),
                           (bf(@formula(yg ~ x), @formula(sigma ~ z)), :sigma))
            fit = @test_logs (:warn, r"`z` never varies") match_mode = :any drm(f, Gaussian(); data = d)
            @test !is_converged(fit)
            @test all(isnan, fit.vcov[DRModels._aliased_coords(fit), :])
            @test check_drm(fit).fixed_effect_rank_deficiency.blocks[1].param === block
        end
    end

    @testset "mean and scale warnings say why" begin
        for (f, fam) in ((bf(@formula(y ~ z)), Binomial()),
                         (bf(@formula(yg ~ x), @formula(sigma ~ z)), Gaussian()),
                         (bf(@formula(cnt ~ x), @formula(zi ~ z)), Poisson()))
            fit = @test_logs (:warn, r"`z` never varies") match_mode = :any drm(f, fam; data)
            @test !is_converged(fit)
        end
    end

    @testset "bivariate parameters" begin
        base(; kw...) = bf(; mu1 = @formula(yg ~ x), mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
            rho12 = @formula(rho12 ~ 1), kw...)
        for f in (base(mu1 = @formula(yg ~ z)), base(sigma2 = @formula(sigma2 ~ z)),
                  base(rho12 = @formula(rho12 ~ z)))
            fit = @test_logs (:warn, r"`z` never varies") match_mode = :any drm(f, Gaussian(); data)
            @test !is_converged(fit)
        end
    end

    @testset "intercept-only and varying predictors are untouched" begin
        for rhs in (@formula(sd(species) ~ 1), @formula(sd(species) ~ w),
                    @formula(sd(species) ~ 0 + z))   # a constant without an intercept IS estimable
            fit = drm(bf(@formula(yg ~ x + (1 | species)), rhs), Gaussian(); data)
            @test is_converged(fit)
        end
        @test is_converged(drm(bf(@formula(yg ~ 1)), Gaussian(); data))
        # Prediction on new data with one value of the predictor is not a fit.
        fit = drm(bf(@formula(yg ~ x + (1 | species)), @formula(sd(species) ~ w)), Gaussian(); data)
        nd = (; yg = data.yg[1:10], x = data.x[1:10], w = data.w[1:10], species = data.species[1:10])
        @test length(predict_parameters(fit, nd)[:sd]) == 10
    end
end
