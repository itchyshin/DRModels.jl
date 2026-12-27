# test_bootstrap_type8_percentile_d18.jl -- bootstrap percentile intervals use
# Hyndman-Fan type 8 quantiles, as drmTMB does (stats::quantile(type = 8) in
# bootstrap_percentile_interval, R/profile.R). Held decision D18, refs #1689.
#
# Reference values were computed in R 4.6.0 with
#   quantile(x, p, type = 8, names = FALSE).
# The three percentile sites are checked on fixed draws, so no RNG is involved:
#   _bootstrap_summary_rows (bootstrap_ci / bootstrap_summary / bootstrap_result),
#   _q4_boot_row (q4 phylo bootstrap) and _mf_boot_ci (mixed-family latent rho).

module TestBootstrapType8PercentileD18

using DRModels
using Statistics
using Test

# Hyndman-Fan (1996) type 8, written out: m = (p + 1) / 3, h = n p + m.
function hf8(x, p)
    xs = sort(collect(Float64, x))
    n = length(xs)
    h = n * p + (p + 1) / 3
    j = floor(Int, h)
    j < 1 && return xs[1]
    j >= n && return xs[n]
    g = h - j
    return (1 - g) * xs[j] + g * xs[j + 1]
end

const X = [2.0, 3.5, 1.0, 7.25, 4.0, 5.5, 9.0, 6.0, 0.5, 8.0, 4.75, 3.0]
# R: quantile(X, c(0.025, 0.975, 0.1, 0.5, 0.9), type = 8)
const P = [0.025, 0.975, 0.1, 0.5, 0.9]
const R8 = [0.5, 9.0, 0.78333333333333333, 4.3749999999999991, 8.4333333333333336]

@testset "bootstrap percentiles are type 8 (D18, #1689)" begin
    @testset "helper matches R type 8" begin
        for (p, r) in zip(P, R8)
            @test DRModels._bootstrap_percentile(X, p) ≈ r rtol = 1e-12 atol = 1e-14
            @test DRModels._bootstrap_percentile(X, p) ≈ hf8(X, p) rtol = 1e-12 atol = 1e-14
        end
        # type 7 (the Statistics default) differs at the interval ends here
        @test !(DRModels._bootstrap_percentile(X, 0.1) ≈ quantile(X, 0.1))
        @test DRModels._bootstrap_percentile(view(X, 1:12), 0.5) ≈ R8[4] rtol = 1e-12
    end

    # A real fit only for its block layout; draws are fixed numbers.
    n = 40
    x = [sin(1.3 * i) for i in 1:n]
    y = [0.4 + 0.7 * x[i] + 0.3 * cos(2.1 * i) for i in 1:n]
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = (; y, x))
    p = length(coef(fit))
    B = 40
    draws = [sin(0.37 * b * c) + 0.1 * c for b in 1:B, c in 1:p]

    @testset "_bootstrap_summary_rows (bootstrap_ci / _summary / _result)" begin
        for level in (0.95, 0.9)
            α = (1 - level) / 2
            rows = DRModels._bootstrap_summary_rows(fit, draws, coef(fit), level)
            @test length(rows) == p
            k = 0
            for ((pp, r), _) in zip(fit.blocks, fit.coefnames), col in r
                k += 1
                row = rows[k]
                @test row.lower ≈ hf8(draws[:, col], α) rtol = 1e-12
                @test row.upper ≈ hf8(draws[:, col], 1 - α) rtol = 1e-12
            end
        end
    end

    @testset "_q4_boot_row" begin
        α = 0.025
        col = [X; NaN]                       # non-finite draws are dropped first
        row = DRModels._q4_boot_row(:a1, 1.0, col, α)
        @test row.lower ≈ R8[1] rtol = 1e-12
        @test row.upper ≈ R8[2] rtol = 1e-12
        row10 = DRModels._q4_boot_row(:a1, 1.0, col, 0.1)
        @test row10.lower ≈ R8[3] rtol = 1e-12
        @test row10.upper ≈ R8[5] rtol = 1e-12
    end

    @testset "_mf_boot_ci" begin
        ρ = [tanh(0.1 * b - 1.2) for b in 1:24]
        fits = Any[(converged = true, loglik = -10.0, rho_latent = r) for r in ρ]
        push!(fits, nothing)                                          # threw
        push!(fits, (converged = false, loglik = -10.0, rho_latent = 0.99))  # skipped
        (lo, hi), nk = DRModels._mf_boot_ci(fits, 26, 0.8)
        @test nk == 24
        @test lo ≈ hf8(ρ, 0.1) rtol = 1e-12
        @test hi ≈ hf8(ρ, 0.9) rtol = 1e-12
        @test !(lo ≈ quantile(ρ, 0.1))
    end
end

end # module
