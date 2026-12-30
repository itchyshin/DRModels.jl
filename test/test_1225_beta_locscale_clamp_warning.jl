# #1225: the fixed-effect Beta location-scale route must say when a fitted log sigma
# ends at its clamp (the #959 report). Data: agridat wedderburn.barley, frozen in
# test/fixtures/beta_locscale_1225.
using DRModels
using Test
using DelimitedFiles
using LinearAlgebra
using Logging

function _barley_1225_clamp()
    m, h = readdlm(joinpath(@__DIR__, "fixtures", "beta_locscale_1225", "wedderburn_barley.csv"),
                   ',', Any; header = true)
    nm = String.(vec(h))
    col(n) = m[:, findfirst(==(n), nm)]
    y = Float64.(col("y")); n = length(y)
    return (; y = (y ./ 100 .* (n - 1) .+ 0.5) ./ n,
            site = String.(col("site")), gen = String.(col("gen")))
end

@testset "#1225 Beta location-scale: log sigma at its clamp is reported" begin
    d = _barley_1225_clamp()
    n = length(d.y)
    sites = sort(unique(d.site)); gens = sort(unique(d.gen))
    Xsigma = hcat(ones(n), [Float64(d.site[i] == s) for i in 1:n, s in sites[2:end]])
    Xmu = hcat(Xsigma, [Float64(d.gen[i] == g) for i in 1:n, g in gens[2:end]])
    logit_y = log.(d.y ./ (1 .- d.y))

    # A point that fits every row of site S5 exactly, with that site at `logsigma`.
    rows = findall(==("S5"), d.site)
    bmu = Xmu \ logit_y
    bmu += pinv(Xmu[rows, :]) * (logit_y[rows] - Xmu[rows, :] * bmu)
    function point(logsigma)
        target = fill(-1.5, n); target[rows] .= logsigma
        return vcat(bmu, Xsigma \ target)
    end

    fm = bf(@formula(y ~ site + gen), @formula(sigma ~ site))
    fit = @test_logs (:warn, r"log sigma at its lower clamp") match_mode = :any begin
        drm(fm, Beta(); data = d, control = DRMControl(start = point(-40.0)))
    end
    @test !fit.converged

    # Why the fit runs there: the log-likelihood has no maximum. Each of the 10 rows
    # of the exactly fitted site gains one unit per unit fall of its log sigma.
    ll(logsigma) = -fit.nll(point(logsigma))
    @test ll(-9.0) - ll(-6.0) ≈ 30 atol = 0.5
    @test ll(-12.0) - ll(-9.0) ≈ 30 atol = 0.5

    # A fit away from the clamp stays silent.
    fm0 = bf(@formula(y ~ site + gen), @formula(sigma ~ 1))
    @test_logs min_level = Logging.Warn drm(fm0, Beta(); data = d)
end
