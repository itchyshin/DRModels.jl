# #1002: two Binomial fits with different links are not nested models, so lrtest,
# anova and lrt_boundary refuse them. An intercept-only reduced mean is the same
# model under every link and stays accepted.
using DRModels
using Test
using Random

@testset "Binomial link nesting in likelihood-ratio tests (#1002)" begin
    rng = MersenneTwister(1002)
    n = 200
    x = randn(rng, n)
    z = randn(rng, n)
    s = [sum(rand(rng) < 1 / (1 + exp(-(0.2 + 0.7 * x[i]))) for _ in 1:12) for i in 1:n]
    fl = 12 .- s
    data = (; s, fl, x, z)
    fitb(form, link) = drm(form, DRModels.Binomial(link); data)
    small = bf(@formula(cbind(s, fl) ~ x))
    big = bf(@formula(cbind(s, fl) ~ x + z))
    null = bf(@formula(cbind(s, fl) ~ 1))

    probit, logit = fitb(small, :probit), fitb(big, :logit)
    for call in (() -> DRModels.lrtest(probit, logit), () -> anova(probit, logit),
                 () -> lrt_boundary(logit, probit))
        err = try
            call()
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin("different links", err.msg)
    end

    # Same link is unchanged.
    @test DRModels.lrtest(fitb(small, :probit), fitb(big, :probit)).dof == 1

    # A constant probability is the same model under either link: same statistic.
    cross = DRModels.lrtest(fitb(null, :probit), fitb(small, :logit))
    same = DRModels.lrtest(fitb(null, :logit), fitb(small, :logit))
    @test cross.statistic ≈ same.statistic atol = 1e-6
end
