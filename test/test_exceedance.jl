# exceedance against a drmTMB 0.9.0 run on the bridge-minus-term data.
# TMB::openmp(1). Generated outputs only (distributional-drmtmb-0.9.0.csv).
using DRModels
using Test
using DelimitedFiles
using Random
using Distributions: Normal, ccdf

const _EX_FIX = joinpath(@__DIR__, "parity", "fixtures", "bridge-minus-term")

function _ex_fixture()
    raw, hdr = readdlm(joinpath(_EX_FIX, "data.csv"), ',', Any; header = true)
    cols = String.(vec(hdr))
    data = NamedTuple{Tuple(Symbol.(cols))}(Tuple(Float64.(raw[:, j]) for j in eachindex(cols)))
    ref, rh = readdlm(joinpath(_EX_FIX, "distributional-drmtmb-0.9.0.csv"), ',', Float64; header = true)
    names = String.(vec(rh))
    col = name -> ref[:, findfirst(==(name), names)]
    return data, col("exceedance"), col("exceedance_lower")
end

@testset "exceedance matches drmTMB on bridge-minus-term (#1700)" begin
    data, above, below = _ex_fixture()
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
    ex = exceedance(fit, 1)
    @test ex isa AbstractVector
    @test length(ex) == length(data.y)
    @test ex.calibrated == false
    @test ex ≈ above atol = 1e-6
    @test exceedance(fit, 1, nothing, true) ≈ below atol = 1e-6
    nd = (y = data.y[1:2], x = data.x[1:2], z = data.z[1:2])
    @test exceedance(fit, 1, nd) ≈ above[1:2] atol = 1e-6
    theta_before = copy(fit.theta)
    exceedance(fit, 1)
    @test fit.theta == theta_before
    @test_throws ArgumentError exceedance(fit, 1, nothing, false, 1)
    y = [0, 1, 0, 3, 0, 2, 1, 0]
    x = collect(range(-1.0, 1.0; length = 8))
    zip = drm(bf(@formula(y ~ x), @formula(zi ~ 1)), Poisson(); data = (; y, x))
    @test_throws ArgumentError exceedance(zip, 1)
end

# Φ̄(1) and Φ(1). A one-unit gap above a mean of 1e16 is this upper tail;
# rounding the threshold to Float64 first makes it 1/2.
const _EX_UNIT_UPPER = 0.15865525393145702
const _EX_UNIT_LOWER = 0.841344746068543

@testset "exceedance keeps a wide threshold past Float64 rounding" begin
    data = (; y = [0.2, 0.5, 1.1, 1.4], x = [-1.0, -0.5, 0.0, 0.5])
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
    # Float64 responses cannot sit one unit away from 1e16, so pin the fit.
    mu0 = copy(fit.means[:mu])
    sigma0 = copy(fit.scales[:sigma])
    fit.means[:mu] .= 1e16
    fit.scales[:sigma] .= 1.0
    n = length(data.y)
    # `big"..."` of an integer is a BigInt; BigFloat(...) is the float case.
    wide = (
        big"10000000000000001",
        BigFloat(10000000000000001),
        Int64(10000000000000001),
        Int128(10000000000000001),
        10000000000000001//1,
    )
    for t in wide
        ex = exceedance(fit, t)
        @test ex isa ExceedanceVector
        @test ex.calibrated == false
        @test length(ex) == n
        @test all(==(_EX_UNIT_UPPER), ex)
        @test all(==(_EX_UNIT_LOWER), exceedance(fit, t, nothing, true))
    end
    # The gap the other way is Φ̄(-1), not another 1/2.
    @test all(==(_EX_UNIT_LOWER), exceedance(fit, big"9999999999999999"))
    @test all(==(0.5), exceedance(fit, 1e16))
    @test all(isnan, exceedance(fit, NaN))
    @test all(isnan, exceedance(fit, big"NaN"))
    @test all(isnan, exceedance(fit, Float32(NaN)))
    @test all(==(0.0), exceedance(fit, Inf))
    @test all(==(1.0), exceedance(fit, -Inf))
    @test all(==(0.0), exceedance(fit, big"Inf"))
    @test all(==(1.0), exceedance(fit, big"-Inf"))
    fit.scales[:sigma] .= -1.0
    @test_throws DomainError exceedance(fit, big"10000000000000001")
    fit.scales[:sigma] .= 1.0
    fit.means[:mu] .= mu0
    fit.scales[:sigma] .= sigma0
    for t in (0, Int32(4), Float32(0.25), Float32(-Inf), 3//2, 1//3, big"1.5", 1.25)
        @test exceedance(fit, t) == exceedance(fit, Float64(t))
    end
end

@testset "exceedance refuses meta_V fits" begin
    Random.seed!(1700)
    n = 40
    x = randn(n)
    v = fill(0.05, n)
    y = 0.3 .+ 0.5 .* x .+ 0.5 .* randn(n)
    data = (; y, x, v)
    fit = drm(bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data)
    for nd in (nothing, data)
        err = try; exceedance(fit, 1, nd); nothing; catch e; e; end
        @test err isa ArgumentError
        @test occursin("meta_V", sprint(showerror, err))
    end
end

# drmTMB 01818d55 outputs (make_reference.R) on the data of make_data.jl (#2050).
# Fitted rows of a random-effect fit are conditional on the modes; `newdata`
# rows are population level.
const _EX2050 = joinpath(@__DIR__, "parity", "fixtures", "exceedance-2050")

function _ex2050_data()
    raw, hdr = readdlm(joinpath(_EX2050, "data.csv"), ',', Any; header = true)
    cols = Symbol.(vec(hdr))
    column(j) = cols[j] === :g ? String.(raw[:, j]) :
        cols[j] in (:y_ord, :y_pois, :y_nb, :succ, :fail, :bb_succ, :bb_fail) ?
        Int.(raw[:, j]) : Float64.(raw[:, j])
    return NamedTuple{Tuple(cols)}(Tuple(column(j) for j in eachindex(cols)))
end

function _ex2050_reference()
    raw, _ = readdlm(joinpath(_EX2050, "reference.csv"), ',', Any; header = true)
    ref = Dict{Tuple{String,String,Float64},Tuple{Vector{Float64},Vector{Float64}}}()
    for r in eachrow(raw)
        key = (String(r[1]), String(r[2]), Float64(r[3]))
        above, below = get!(() -> (Float64[], Float64[]), ref, key)
        push!(above, Float64(r[5]))
        push!(below, Float64(r[6]))
    end
    return ref
end

# drmTMB integrates with Laplace; DRModels' ordinal default is adaptive
# quadrature. One node is Laplace, so both sides maximise the same likelihood.
function _ex2050_ordinal_laplace(data)
    levels = unique(data.g)
    gidx = [findfirst(==(v), levels) for v in data.g]
    fit = DRModels._fit_cumulative_ranef(CumulativeLogit(), data.y_ord, hcat(data.x), 4,
                                         gidx, length(levels), ["x"], :g, 1e-8; nq = 1)
    return DRModels._withformula(fit, bf(@formula(y_ord ~ x + (1 | g))))
end

function _ex2050_fit(name, data)
    s1 = @formula(sigma ~ 1)
    sx = @formula(sigma ~ x)
    name == "gaussian_re" &&
        return drm(bf(@formula(y_g ~ x + (1 | g)), sx), Gaussian(); data)
    name == "gaussian_sigma_re" &&
        return drm(bf(@formula(y_gs ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data,
                   marginal = :Laplace)
    name == "lognormal_re" &&
        return drm(bf(@formula(y_ln ~ x + (1 | g)), sx), LogNormal(); data)
    name == "ordinal_re" && return _ex2050_ordinal_laplace(data)
    name == "poisson" && return drm(bf(@formula(y_pois ~ x)), Poisson(); data)
    name == "nbinom2" && return drm(bf(@formula(y_nb ~ x), s1), NegBinomial2(); data)
    name == "gamma" && return drm(bf(@formula(y_gam ~ x), s1), Gamma(); data)
    name == "beta" && return drm(bf(@formula(y_beta ~ x), s1), Beta(); data)
    name == "binomial" && return drm(bf(@formula(cbind(succ, fail) ~ x)), Binomial(); data)
    name == "beta_binomial" &&
        return drm(bf(@formula(cbind(bb_succ, bb_fail) ~ x), s1), BetaBinomial(); data)
    name == "student" &&
        return drm(bf(@formula(y_t ~ x), s1, @formula(nu ~ 1)), Student(); data)
    error("unknown case $name")
end

@testset "exceedance matches drmTMB across families (#2050)" begin
    data = _ex2050_data()
    ref = _ex2050_reference()
    nd = (x = [-1.0, 0.0, 1.0], trials = [8, 10, 12])
    for name in sort(unique(first.(keys(ref))))
        @testset "$name" begin
            fit = _ex2050_fit(name, data)
            for ((case, where_, threshold), (above, below)) in ref
                case == name || continue
                rows = where_ == "fitted" ? nothing : nd
                if name == "gaussian_sigma_re" && where_ == "fitted"
                    # this route keeps no `sigma` modes: refused, not population values
                    @test_throws ArgumentError exceedance(fit, threshold)
                    continue
                end
                got = exceedance(fit, threshold, rows)
                @test got isa ExceedanceVector
                @test !got.calibrated
                @test maximum(abs, got .- above) < 1e-7
                @test maximum(abs, exceedance(fit, threshold, rows, true) .- below) < 1e-7
            end
        end
    end
end

@testset "exceedance on the default ordinal and structured fits (#2050)" begin
    data = _ex2050_data()
    ref = _ex2050_reference()
    # default (quadrature) ordinal fit: close to drmTMB's Laplace values
    fit = drm(bf(@formula(y_ord ~ x + (1 | g))), CumulativeLogit(); data)
    above, _ = ref[("ordinal_re", "fitted", 1.75)]
    @test maximum(abs, exceedance(fit, 1.75) .- above) < 5e-3
    # `phylo(1 | g)`: fitted rows are conditional, `newdata` is population level
    Random.seed!(1700)
    phy = random_balanced_tree(16; branch_length = 0.25)
    g = repeat(1:16, inner = 4)
    x = randn(length(g))
    y = 0.3 .+ 0.5 .* x .+ 0.6 .* randn(16)[g] .+ 0.5 .* randn(length(g))
    d = (; y, x, g)
    ph = drm(bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ 1)), Gaussian();
             data = d, tree = phy)
    sigma = predict_parameters(ph, d)[:sigma]
    @test exceedance(ph, 1) ≈ ccdf.(Normal.(fitted(ph), sigma), 1.0)
    @test exceedance(ph, 1, d) ≈ ccdf.(Normal.(predict(ph, d), sigma), 1.0)
    @test !(exceedance(ph, 1) ≈ exceedance(ph, 1, d))
end

@testset "exceedance thresholds: per row, fractional, off support (#2050)" begin
    data = _ex2050_data()
    nd = (x = [-1.0, 0.0, 1.0],)
    ord = _ex2050_fit("ordinal_re", data)
    # Pr(Y <= 1.75) is Pr(Y <= 1): the threshold is floored, not rounded.
    @test exceedance(ord, 1.75, nd) == exceedance(ord, 1, nd)
    @test exceedance(ord, 1.75) == exceedance(ord, 1)
    @test exceedance(ord, big"1.9999999999999999999", nd) == exceedance(ord, 1, nd)
    @test all(==(1.0), exceedance(ord, 0.99, nd))
    @test all(==(0.0), exceedance(ord, 4, nd))
    @test all(==(1.0), exceedance(ord, -Inf, nd))
    @test all(==(0.0), exceedance(ord, Inf, nd))
    @test all(isnan, exceedance(ord, NaN, nd))
    for name in ("gaussian_re", "lognormal_re", "ordinal_re", "poisson")
        fit = _ex2050_fit(name, data)
        each = exceedance(fit, [1.0, 2.0, 3.0], nd)
        @test each == [exceedance(fit, t, nd)[i] for (i, t) in enumerate((1.0, 2.0, 3.0))]
        @test_throws ArgumentError exceedance(fit, [1.0, 2.0], nd)
    end
    bin = _ex2050_fit("binomial", data)
    @test_throws ArgumentError exceedance(bin, 4, nd)          # no `trials` column
end

@testset "exceedance: fixed-effect Gaussian keeps rows with a missing response" begin
    x = collect(range(-1.0, 1.0; length = 40))
    y = Vector{Union{Missing,Float64}}(0.3 .+ 0.5 .* x .+ sin.(1:40))
    y[1:4] .= missing
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = (; y, x))
    p = exceedance(fit, 0.5)
    @test length(p) == 40
    @test p ≈ exceedance(fit, 0.5, (; x)) rtol = 1e-12
end
