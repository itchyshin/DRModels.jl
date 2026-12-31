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

# The random-slope route starts from the fixed-effect fit. That start runs to the clamp
# here (level "a" is all exactly 0.5), but its warning does not describe the slope fit.
@testset "#1225 Beta random slopes: the starting fit does not warn" begin
    n = 200
    x = [sin(i) for i in 1:n]
    g = [string("g", mod1(i, 20)) for i in 1:n]
    lev = [i <= 10 ? "a" : "b" for i in 1:n]
    y = [i <= 10 ? 0.5 :
         1 / (1 + exp(-(0.2 + 0.5 * sin(3 * mod1(i, 20)) + 0.3 * x[i]))) + 0.06 * sin(7 * i)
         for i in 1:n]
    d = (; y, x, g, lev)
    # The fixed-effect fit of these data warns at the clamp. From the default start the
    # optimiser stops short of it on some processors, so start it there: level "a" fitted
    # exactly with log sigma -16, level "b" at its own fit.
    b = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Beta(); data = (; y = y[11:n]))
    start = [0.0, b.theta[1], -16.0, b.theta[2] + 16.0]
    fixed = bf(@formula(y ~ lev), @formula(sigma ~ lev))
    @test_logs (:warn, r"log sigma at its lower clamp") match_mode = :any begin
        drm(fixed, Beta(); data = d, control = DRMControl(start = start))
    end

    # The slope route's own starting fit, run to the same point, stays quiet. The route
    # takes no `control`, so open the scope that hands `start` to the optimiser here.
    X = hcat(ones(n), Float64.(lev .== "b"))
    scope = DRModels._ControlScope(DRMControl(start = start), nothing, fixed, false, false,
                                   false, Float64[], 0, NamedTuple[], :primary)
    logs, theta = task_local_storage(DRModels._CTL_KEY, scope) do
        Test.collect_test_logs(; min_level = Logging.Warn) do
            DRModels._indep_fixed_start(Val(:beta), Beta(), y, X, X, nothing,
                                        ["(Intercept)", "lev: b"], ["(Intercept)", "lev: b"],
                                        nothing, 1e-8)
        end
    end
    @test !any(l -> occursin("Beta fixed effects", string(l.message)), logs)
    @test scope.used_optim
    @test theta[3] <= -15 + 1e-3
    fm = bf(@formula(y ~ lev + (1 | g) + (0 + x | g)), @formula(sigma ~ lev))
    logs, _ = Test.collect_test_logs(; min_level = Logging.Warn) do
        drm(fm, Beta(); data = d)
    end
    @test !any(l -> occursin("Beta fixed effects", string(l.message)), logs)
end
