# Regression: Gamma crossed (1|g) + (1|h) with sigma ~ 1, parity scorecard data main2 (240 rows,
# 12 g levels; `ygam` carries no h effect). From the default start the first L-BFGS pass shrank
# both log SDs together along a ridge and ran past the lower clamp -8, where the gradient in
# log SD vanishes: logLik -303.0352807, converged = false. drmTMB reaches -302.837541580873 with
# sd(g) = exp(-2.3849) and sd(h) on the zero boundary. `_fit_crossed_mean_laplace_nuisance` now
# re-fits once from log SD = -2 when a log SD ends at the lower clamp, and adopts the re-fit only
# if it strictly lowers the objective. sd(h) stays at the clamp (exp(-8)), which costs 2.6e-5
# in logLik against drmTMB's exp(-12.4).
using DRModels, Test, DelimitedFiles

function _gcr_data()
    m, h = readdlm(joinpath(@__DIR__, "fixtures", "gamma_crossed_lower_clamp", "data.csv"), ',',
                   Any; header = true)
    c = Dict(String(h[j]) => m[:, j] for j in eachindex(vec(h)))
    return (; ygam = Float64.(c["ygam"]), x = Float64.(c["x"]), f = String.(c["f"]),
            g = String.(c["g"]), h = String.(c["h"]))
end

@testset "Gamma crossed: lower-clamp run-off is re-fitted (scorecard main2)" begin
    d = _gcr_data()
    fm = bf(@formula(ygam ~ x + f + (1 | g) + (1 | h)), @formula(sigma ~ 1))
    fit = drm(fm, Gamma(); data = d)
    @test fit.converged
    # drmTMB 0.9.0 on the same file: logLik and the mu / sigma coefficients with their SEs
    @test isapprox(loglikelihood(fit), -302.837541580873; atol = 1e-4)
    ref = [0.474939159278622, 0.105568023743026, -0.183813782812979, -0.471703471802285]
    se = [0.0585456547606196, 0.0368245396741011, 0.0917277286076800, 0.0447627462974780]
    @test maximum(abs.(fit.theta[1:4] .- ref) ./ se) < 1e-3
    @test isapprox(fit.theta[5], -2.384878877747691; atol = 1e-2)   # log sd(g)
    @test fit.theta[6] <= -8.0 + 1e-3                                 # sd(h) at the zero boundary
end
