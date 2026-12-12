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

end # module
