# refs #2042: explicit `anova(...; rule=:drmtmb)` orders and compares nested
# full vs split q=4 Gaussian REML fits by the free parameter count. Both Julia
# fits store 17 working coordinates; the split covariance pins four of them
# (13 free vs 17 free). Native `anova` / `lrtest` keep the storage-width count.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=test -e 'using DRModels, Test; include("test/test_issue_2042_drmtmb_split_anova.jl")'

module TestIssue2042DrmtmbSplitAnova

using DRModels
using Test
using Distributions: Chisq, ccdf
using DelimitedFiles: readdlm
using Random

const FIXTURE = joinpath(@__DIR__, "parity", "q4-reml", "biv-q4-phylo-reml")
# Pinned drmTMB 99bb72f65 on this nested pair: LRT 4.31821, df = 4.
const DRMTMB_LRT = 4.31821
const DRMTMB_LRT_ATOL = 5e-4

function _load_data(dir)
    raw, header = readdlm(joinpath(dir, "data.csv"), ','; header = true)
    cols = Symbol.(strip.(string.(vec(header))))
    numeric = Set((:y1, :y2, :x))
    pairs = map(enumerate(cols)) do (j, name)
        col = raw[:, j]
        if name in numeric
            name => Float64[parse(Float64, string(v)) for v in col]
        else
            name => string.(col)
        end
    end
    return NamedTuple(pairs)
end

const DAT = _load_data(FIXTURE)
const TREE = read(joinpath(FIXTURE, "tree.newick"), String)

# One block across both location and both log-scale predictors.
const FULL_FORM = bf(
    mu1    = @formula(y1 ~ x + phylo(1 | p | species)),
    mu2    = @formula(y2 ~ x + phylo(1 | p | species)),
    sigma1 = @formula(sigma1 ~ 1 + phylo(1 | p | species)),
    sigma2 = @formula(sigma2 ~ 1 + phylo(1 | p | species)),
    rho12  = @formula(rho12 ~ 1),
)

# Separate location and scale block labels.
const SPLIT_FORM = bf(
    mu1    = @formula(y1 ~ x + phylo(1 | location | species)),
    mu2    = @formula(y2 ~ x + phylo(1 | location | species)),
    sigma1 = @formula(sigma1 ~ 1 + phylo(1 | scale | species)),
    sigma2 = @formula(sigma2 ~ 1 + phylo(1 | scale | species)),
    rho12  = @formula(rho12 ~ 1),
)

_fit_q4_reml(form) = drm(form, Gaussian(); data = DAT, tree = TREE,
                         method = :REML, q4_vcov = false)

@testset "issue 2042: drmTMB-rule split ANOVA uses free q=4 counts" begin
    full = _fit_q4_reml(FULL_FORM)
    split = _fit_q4_reml(SPLIT_FORM)

    @testset "storage width is 17; split pins four coordinates" begin
        @test length(full.theta) == 17
        @test length(split.theta) == 17
        @test dof(full) == 17
        @test dof(split) == 17
        pins = DRModels._q4_block_lc_zero(["location", "location", "scale", "scale"])
        @test pins == [3, 4, 6, 7]
        phy = Dict(split.blocks)[:phylocov]
        @test all(iszero, split.theta[phy[pins]])
        @test DRModels._comparison_npar(full; rule = :drmtmb) == 17
        @test DRModels._comparison_npar(split; rule = :drmtmb) == 13
        @test DRModels._comparison_npar(full; rule = :native) == 17
        @test DRModels._comparison_npar(split; rule = :native) == 17
    end

    @testset "native ANOVA still refuses equal storage counts" begin
        err_fwd = try
            anova(split, full)
            nothing
        catch e
            e
        end
        @test err_fwd isa ArgumentError
        @test occursin("more parameters", err_fwd.msg)
        @test_throws ArgumentError anova(full, split)
        @test_throws ArgumentError anova(full, split; rule = :native)
        @test_throws ArgumentError anova(split, full; rule = :native)
    end

    @testset "rule=:drmtmb orders split (13) then full (17)" begin
        t_fwd = (@test_logs (:warn,) match_mode = :any anova(full, split; rule = :drmtmb))
        t_rev = (@test_logs (:warn,) match_mode = :any anova(split, full; rule = :drmtmb))
        @test t_fwd.dof == 4
        @test t_rev.dof == 4
        @test t_fwd.statistic ≈ t_rev.statistic
        @test t_fwd.pvalue ≈ t_rev.pvalue
        @test t_fwd.statistic ≈ 2 * (full.loglik - split.loglik)
        @test t_fwd.statistic ≈ DRMTMB_LRT atol = DRMTMB_LRT_ATOL
        @test t_fwd.pvalue ≈ ccdf(Chisq(4), max(t_fwd.statistic, 0))
        @test 0 <= t_fwd.pvalue <= 1
        # AIC / BIC / public dof stay on the native storage width (#2041 is separate).
        @test dof(full) == 17
        @test dof(split) == 17
    end

    @testset "native nested ML comparison is unchanged" begin
        Random.seed!(20260604)
        n = 600
        x = randn(n)
        y = 0.5 .- 0.8 .* x .+ exp.(-0.3 .+ 0.4 .* x) .* randn(n)
        data = (; y, x)
        ml_full = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + x)), Gaussian(); data = data)
        ml_reduced = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data = data)
        t = lrtest(ml_reduced, ml_full)
        @test anova(ml_reduced, ml_full) == t
        @test anova(ml_reduced, ml_full; rule = :native) == t
        @test t.dof == dof(ml_full) - dof(ml_reduced)
        t_drm = anova(ml_full, ml_reduced; rule = :drmtmb)
        @test t_drm.dof == t.dof
        @test t_drm.statistic ≈ t.statistic
        @test t_drm.pvalue ≈ t.pvalue
        @test_throws ArgumentError anova(ml_full, ml_reduced)
        @test_throws ArgumentError anova(ml_reduced, ml_full; rule = :other)
    end

    @testset "native mixture reference stays independent of the drmTMB ANOVA rule" begin
        Random.seed!(20261114)
        G = 20; m = 10; nn = G * m
        g = repeat(1:G, inner = m); x = randn(nn)
        b = 0.6 .* randn(G)
        y = 0.5 .- 0.4 .* x .+ b[g] .+ 0.7 .* randn(nn)
        d = (; y, x, g)
        full_re = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
        red_re  = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = d)
        plain = (@test_logs (:warn,) match_mode = :any lrtest(red_re, full_re))
        mixed = (@test_logs lrtest(red_re, full_re; mixture = true))
        @test mixed.reference === :chibar_0_1
        @test mixed.pvalue_naive == plain.pvalue
        @test mixed.pvalue ≈ 0.5 * ccdf(Chisq(1), max(mixed.statistic, 0)) rtol = 1e-12
        native = (@test_logs (:warn,) match_mode = :any anova(red_re, full_re; rule = :native))
        @test native == plain
        drmtmb_rule = (@test_logs (:warn,) match_mode = :any anova(full_re, red_re; rule = :drmtmb))
        @test drmtmb_rule.dof == plain.dof
        @test drmtmb_rule.statistic ≈ plain.statistic
        # drmTMB-rule ANOVA reports the chi-square reference; the mixture stays
        # on the native `lrtest(...; mixture = true)` path.
        @test drmtmb_rule.pvalue ≈ plain.pvalue
        @test !haskey(drmtmb_rule, :reference)
        @test mixed.pvalue < plain.pvalue || mixed.statistic <= 0
    end
end

end # module
