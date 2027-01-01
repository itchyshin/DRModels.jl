# exceedance against a drmTMB 0.9.0 run on the bridge-minus-term data.
# TMB::openmp(1). Generated outputs only (distributional-drmtmb-0.9.0.csv).
using DRModels
using Test
using DelimitedFiles
using Random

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
    y = [0, 1, 2, 1, 0]
    x = [-1.0, -0.5, 0.0, 0.5, 1.0]
    pois = drm(bf(@formula(y ~ x)), Poisson(); data = (; y, x))
    @test_throws ArgumentError exceedance(pois, 1)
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

# Same scope as `fitted_distribution`: the stored rows of these fits are not the
# population values computed for `newdata`.
@testset "exceedance refuses random-effect, structured and meta_V fits" begin
    Random.seed!(1700)
    phy = random_balanced_tree(16; branch_length = 0.25)
    g = repeat(1:16, inner = 4)
    n = length(g)
    x = randn(n)
    v = fill(0.05, n)
    y = 0.3 .+ 0.5 .* x .+ 0.6 .* randn(16)[g] .+ 0.5 .* randn(n)
    data = (; y, x, g, v)
    s1 = @formula(sigma ~ 1)
    fits = (
        drm(bf(@formula(y ~ x + (1 | g)), s1), Gaussian(); data),
        drm(bf(@formula(y ~ x + phylo(1 | g)), s1), Gaussian(); data, tree = phy),
        drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data),
        drm(bf(@formula(y ~ x + meta_V(v)), s1), Gaussian(); data),
    )
    for (fit, what) in zip(fits, ("term on `mu`", "term on `mu`", "term on `sigma`", "meta_V"))
        for nd in (nothing, data)
            err = try; exceedance(fit, 1, nd); nothing; catch e; e; end
            @test err isa ArgumentError
            @test occursin(what, sprint(showerror, err))
        end
    end
end
