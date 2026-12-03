using DRModels, Test
import DelimitedFiles

# Parity-scorecard row `re_student_crossed` (draft PR #1689): Student-t
# `y ~ x + f + (1 | g) + (1 | h)`, `sigma ~ 1`, `nu ~ 1`, on the scorecard's
# `main.csv` columns. The response is the Gaussian draw `y` (seed 20261203 in
# the scorecard's `gen_data.R`), fitted as `student()`. drmTMB's recorded
# Laplace logLik is finite. Before the inner-mode floor, DRModels.jl's Newton
# step stalled a hair above `tol*(1+||b||)` while the line search kept
# accepting ~1 ulp moves, the 100-iteration cap failed closed with nll = 1e18,
# and `loglik` was NaN with `converged = false`. The default marginal stays
# `:LA` (this route's Laplace tag). Coefficients below are the optimum that
# matches that recorded log-likelihood.
const _SCR_LL_R = -406.76195342254
const _SCR_COEF = [0.6026049872615206, 0.5133351350375404, 0.2916765041896282,
                   -0.27311636285019103, 1.7947438166690342,
                   -0.7844552029259645, -1.2951301036969605]

@testset "Student crossed intercepts: scorecard re_student_crossed is finite" begin
    m, h = DelimitedFiles.readdlm(joinpath(@__DIR__, "fixtures", "student_crossed_re_nan", "data.csv"),
                                  ',', Any; header = true)
    h = String.(vec(h)); col(n) = m[:, findfirst(==(n), h)]
    dat = (; y = Float64.(col("y")), x = Float64.(col("x")), f = String.(col("f")),
           g = String.(col("g")), h = String.(col("h")))
    fit = drm(bf(@formula(y ~ x + f + (1 | g) + (1 | h)),
                 @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data = dat)
    @test fit.marginal === :LA
    @test fit.converged
    @test isfinite(loglik(fit))
    @test loglik(fit) ≈ _SCR_LL_R atol = 1e-6
    @test coef(fit) ≈ _SCR_COEF atol = 1e-5
    @test all(isfinite, stderror(fit))
end
