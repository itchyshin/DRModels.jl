# test_d11_q2_structured_onecol_design.jl -- D11-F1 (main parity audit, 12 Dec 2026).
#
# The bivariate q=2 structured route (`relmat` / `animal` / `phylo` / `spatial` on both
# means) reads `sigma1`, `sigma2` and `rho12` as one constant each. It guarded that with a
# column count, so a one-column regression such as `sigma1 ~ 0 + x` passed: the route then
# fitted a constant and returned it under the coefficient name `x`. drmTMB fits the
# regression the formula asks for. This route cannot, so it must refuse, as it already
# does for `sigma1 ~ x`.
#
# Red on main ffe6b6f33: the three `0 + x` calls below returned a fit.
# The data are literal (no RNG): the assertions are refusals and one shape check.

using DRModels
using Test, LinearAlgebra

@testset "D11-F1 q=2 structured route refuses one-column sigma1/sigma2/rho12 regressions" begin
    G = 8; nrep = 3
    group = repeat(1:G, inner = nrep)
    n = length(group)
    x = [sin(1.7 * i) for i in 1:n]
    u1 = [cos(2.3 * g) for g in 1:G]
    u2 = [sin(0.9 * g) for g in 1:G]
    y1 = [0.2 + 0.3 * x[i] + 0.5 * u1[group[i]] + 0.3 * cos(3.1 * i) for i in 1:n]
    y2 = [0.1 - 0.2 * x[i] + 0.4 * u2[group[i]] + 0.3 * sin(4.3 * i + 1) for i in 1:n]
    dat = (; y1, y2, x, grp = ["g$(g)" for g in group])
    K = [0.5^abs(i - j) for i in 1:G, j in 1:G] + 1e-6I

    form(; sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1)) =
        bf(mu1 = @formula(y1 ~ x + relmat(1 | grp)),
           mu2 = @formula(y2 ~ x + relmat(1 | grp)),
           sigma1 = sigma1, sigma2 = sigma2, rho12 = rho12)
    msg = "intercept-only sigma1, sigma2, and rho12 formulas"

    for f in (form(sigma1 = @formula(sigma1 ~ 0 + x)),
              form(sigma2 = @formula(sigma2 ~ 0 + x)),
              form(rho12 = @formula(rho12 ~ 0 + x)))
        err = try
            drm(f, Gaussian(); data = dat, K = K)
        catch e
            e
        end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin(msg, err.msg)
    end

    # Two columns were refused before and still are.
    @test_throws ArgumentError drm(form(sigma1 = @formula(sigma1 ~ x)), Gaussian();
                                   data = dat, K = K)

    # The guard reads the column values, so a genuine intercept still fits.
    fit = drm(form(), Gaussian(); data = dat, K = K)
    @test length(coef(fit, :sigma1)) == 1
    @test length(coef(fit, :sigma2)) == 1
    @test length(coef(fit, :rho12)) == 1
    @test isfinite(loglik(fit))

    @test DRModels._q2_intercept_only(ones(4, 1))
    @test !DRModels._q2_intercept_only(reshape(x, :, 1))
    @test !DRModels._q2_intercept_only(ones(4, 2))
end
