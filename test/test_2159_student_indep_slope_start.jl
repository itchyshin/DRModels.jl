using DRModels
using Test, DelimitedFiles

# #2159: near-Gaussian data on which one start stops with the slope SD at zero. The data are
# R's set.seed(505) draw of the issue; -252.3434 is drmTMB's log-likelihood.
@testset "Student independent slope second start (#2159)" begin
    m, _ = readdlm(joinpath(@__DIR__, "fixtures", "student_indep_slope_2159.csv"), ',', header = true)
    d = (x = Float64.(m[:, 1]), g = String.(m[:, 2]), y = Float64.(m[:, 3]))
    fit = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data = d)
    @test loglik(fit) ≈ -252.3434 atol = 1e-3
    @test exp(fit.theta[end]) ≈ 0.143 atol = 2e-3
end
