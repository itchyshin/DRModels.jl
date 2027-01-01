using DRModels
using Test, DelimitedFiles

# #2160: a plain `(0 + x | g)` slope. The data are R's set.seed(1) draw of the issue; the
# reference values are drmTMB's.
@testset "BetaBinomial independent random slope (#2160)" begin
    m, _ = readdlm(joinpath(@__DIR__, "fixtures", "betabinomial_indep_slope_2160.csv"), ',', header = true)
    d = (x = Float64.(m[:, 1]), g = String.(m[:, 2]), y2 = Int.(m[:, 4]), f2 = Int.(m[:, 5]))
    fit = drm(bf(@formula(cbind(y2, f2) ~ x + (0 + x | g)), @formula(sigma ~ 1)), BetaBinomial(); data = d)
    @test is_converged(fit)
    @test loglik(fit) ≈ -703.8283 atol = 1e-4
    @test fit.theta ≈ [0.1914, 0.5867, -0.8627, -1.6637] atol = 2e-4
    @test length(fitted(fit)) == length(d.x)
    # No fresh random-effect draw for this shape: bootstrap and the default `simulate` say so.
    for call in (() -> bootstrap_result(fit; data = d, B = 2), () -> bootstrap_ci(fit; data = d, B = 2),
                 () -> simulate(fit; data = d))
        err = try; call(); nothing; catch e; e; end
        @test err isa ArgumentError && occursin("no fresh random-effect draw", err.msg)
    end
    @test length(simulate(fit; data = d, re = :zero)) == length(d.x)
    # An intercept beside the slope; drmTMB fits it with the intercept SD near zero.
    both = drm(bf(@formula(cbind(y2, f2) ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1)),
               BetaBinomial(); data = d)
    @test loglik(both) ≈ -703.8283 atol = 1e-3
    @test_throws ArgumentError bootstrap_result(both; data = d, B = 2)
    @test_throws ErrorException drm(bf(@formula(cbind(y2, f2) ~ x + (0 + x | g) + (1 + x | g)),
                                       @formula(sigma ~ 1)), BetaBinomial(); data = d)
end
