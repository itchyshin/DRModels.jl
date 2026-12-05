# exceedance against a drmTMB 0.9.0 run on the bridge-minus-term data.
# TMB::openmp(1). Generated outputs only (distributional-drmtmb-0.9.0.csv).
using DRModels
using Test
using DelimitedFiles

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
