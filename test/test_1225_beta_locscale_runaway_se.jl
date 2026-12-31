# #1225: when the mean fits a set of rows exactly, their sigma runs to zero, the
# log-likelihood has no maximum, and some standard errors came out as practically zero.
# Those standard errors, and only those, are `NaN`.
using DRModels
using Test
using DelimitedFiles
using LinearAlgebra
using Logging

_se_1225(fit) = sqrt.(diag(vcov(fit)))
_quiet_1225(f) = with_logger(f, NullLogger())

# Level "a" is all exactly 0.5, so its mean fits exactly and its sigma has no maximum.
function _constant_level_1225(k)
    n = 40
    x = [sin(i) for i in 1:n]
    lev = [i <= k ? "a" : "b" for i in 1:n]
    y = [i <= k ? 0.5 : 1 / (1 + exp(-(0.2 + 0.3 * x[i] + 0.4 * sin(7i)))) for i in 1:n]
    return (; y, x, lev)
end

@testset "#1225 Beta: one level with sigma running to zero" begin
    # Treatment coding: level "a" is the intercept, so both sigma coefficients involve
    # it. The mean contrast still has the spread of level "b" behind it.
    d = _constant_level_1225(20)
    fit = _quiet_1225(() -> drm(bf(@formula(y ~ lev), @formula(sigma ~ lev)), Beta(); data = d))
    @test !fit.converged
    @test isnan.(_se_1225(fit)) == [true, false, true, true]
    @test _se_1225(fit)[2] > 1e-3
    V = vcov(fit)
    @test all(isnan, V[1, :]) && all(isnan, V[:, 1])

    # Cell coding: only the coefficients of level "a" are lost.
    fit0 = _quiet_1225(() -> drm(bf(@formula(y ~ 0 + lev), @formula(sigma ~ 0 + lev)),
                                 Beta(); data = _constant_level_1225(5)))
    @test isnan.(_se_1225(fit0)) == [true, false, true, false]
    @test all(>(1e-3), filter(isfinite, _se_1225(fit0)))
end

# With a continuous predictor the Hessian guard can flag the runaway coordinates itself and
# then lift its flags when the fit is re-judged; the `NaN`s of this rule must survive that.
@testset "#1225 Beta: the NaNs survive the re-judged flags with a continuous predictor" begin
    d = _constant_level_1225(1)
    fit = _quiet_1225(() -> drm(bf(@formula(y ~ lev + x), @formula(sigma ~ lev)), Beta(); data = d))
    @test !fit.converged
    # One row fixes neither mean coefficient on its own, and no other row is in level "a".
    @test isnan.(_se_1225(fit)) == [false, false, false, true, true]
    V = vcov(fit)
    @test all(isnan, V[4:5, :]) && all(isnan, V[:, 4:5])
    @test all(>(1e-3), filter(isfinite, _se_1225(fit)))

    fit0 = _quiet_1225(() -> drm(bf(@formula(y ~ 0 + lev + x), @formula(sigma ~ 0 + lev)),
                                 Beta(); data = d))
    @test !fit0.converged
    @test isnan.(_se_1225(fit0)) == [false, false, false, true, false]
end

@testset "#1225 Beta: barley, one site with sigma running to zero" begin
    m, h = readdlm(joinpath(@__DIR__, "fixtures", "beta_locscale_1225", "wedderburn_barley.csv"),
                   ',', Any; header = true)
    nm = String.(vec(h))
    col(name) = m[:, findfirst(==(name), nm)]
    y = Float64.(col("y")); n = length(y)
    d = (; y = (y ./ 100 .* (n - 1) .+ 0.5) ./ n,
         site = String.(col("site")), gen = String.(col("gen")))
    sites = sort(unique(d.site)); gens = sort(unique(d.gen))
    Xsigma = hcat(ones(n), [Float64(d.site[i] == s) for i in 1:n, s in sites[2:end]])
    Xmu = hcat(Xsigma, [Float64(d.gen[i] == g) for i in 1:n, g in gens[2:end]])

    # Start on the runaway direction of site S2: its rows fitted exactly, log sigma -16.
    rows = findall(==("S2"), d.site)
    logit_y = log.(d.y ./ (1 .- d.y))
    bmu = Xmu \ logit_y
    bmu += pinv(Xmu[rows, :]) * (logit_y[rows] - Xmu[rows, :] * bmu)
    target = fill(-1.5, n); target[rows] .= -16.0
    start = vcat(bmu, Xsigma \ target)

    fm = bf(@formula(y ~ site + gen), @formula(sigma ~ site))
    fit = _quiet_1225(() -> drm(fm, Beta(); data = d, control = DRMControl(start = start)))
    @test !fit.converged
    # S2's ten rows determine the nine genotype contrasts and S2's own log-sigma offset.
    nmu = size(Xmu, 2)
    lost = vcat(collect((length(sites) + 1):nmu), nmu + findfirst(==("S2"), sites))
    @test findall(isnan, _se_1225(fit)) == lost
    @test all(>(1e-3), filter(isfinite, _se_1225(fit)))
end

@testset "#1225 Beta: a converged fit with a small sigma keeps its standard errors" begin
    n = 100
    x = [sin(i) for i in 1:n]
    y = [1 / (1 + exp(-(0.2 + 0.3 * x[i] + 2e-5 * sin(7i)))) for i in 1:n]
    fit = _quiet_1225(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Beta(); data = (; y, x)))
    @test fit.converged
    @test exp(coef(fit, :sigma)[1]) < 1e-4
    @test all(isfinite, _se_1225(fit))
end
