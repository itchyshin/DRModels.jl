# The quantile-residual formula probes must not swallow InterruptException
# (Ctrl-C), matching `_mean_re_has_slope`; other parse errors still fall back
# to "ordinary" (false), as before.
module _QrpInterruptTest
using DRModels
using Test, Random

struct _QrpInterruptTerm end
struct _QrpErrorTerm end
DRModels._split_ranef(::_QrpInterruptTerm; kwargs...) = throw(InterruptException())
DRModels._split_ranef(::_QrpErrorTerm; kwargs...) = error("unparseable mean formula")

@testset "quantile-residual formula probes rethrow InterruptException" begin
    rng = MersenneTwister(20261212)
    n = 40
    x = randn(rng, n)
    y = 0.3 .+ 0.5 .* x .+ randn(rng, n)
    fit = drm(bf(@formula(y ~ x)), Gaussian(); data = (; y, x))
    with_mu(term) = DRModels._withformula(fit,
        DRModels.DrmFormula(:y, Pair{Symbol,Any}[:mu => term]))

    @test DRModels._structured_mean_re(fit) == false
    @test_throws InterruptException DRModels._structured_mean_re(with_mu(_QrpInterruptTerm()))
    @test DRModels._structured_mean_re(with_mu(_QrpErrorTerm())) == false
    @test DRModels._mean_re_has_slope(with_mu(_QrpErrorTerm())) == false
    @test_throws InterruptException DRModels._mean_re_has_slope(with_mu(_QrpInterruptTerm()))
end

# `_dense_gls_phylo_pit_exact` returns early unless the fit is a dense `:gls`
# Gaussian `phylo(1 | g)` fit, so its probe needs one.
@testset "dense :gls phylo probe rethrows InterruptException" begin
    rng = MersenneTwister(20261213)
    ntip = 16
    phy = random_balanced_tree(ntip; branch_length = 1 / log2(ntip))   # height 1
    species = repeat(1:ntip, inner = 4)
    x = randn(rng, length(species))
    y = 0.3 .+ 0.5 .* x .+ 0.6 .* randn(rng, ntip)[species] .+ 0.4 .* randn(rng, length(species))
    fit = drm(bf(@formula(y ~ x + phylo(1 | species))), Gaussian();
              data = (; y, x, species), tree = phy, algorithm = :gls)
    @test fit.phylo_scale === :correlation
    @test !(fit.ranef isa DRModels.LocOnlyRanef)
    with_mu(term) = DRModels._withformula(fit,
        DRModels.DrmFormula(:y, Pair{Symbol,Any}[:mu => term]))

    @test DRModels._dense_gls_phylo_pit_exact(fit)
    @test_throws InterruptException DRModels._dense_gls_phylo_pit_exact(with_mu(_QrpInterruptTerm()))
    @test DRModels._dense_gls_phylo_pit_exact(with_mu(_QrpErrorTerm())) == false
end

end # module
