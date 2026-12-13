# The REML objective of the bivariate ordinary `(1 | p | g)` route must return the one rejection value
# (finite 1e18) at every trial point, also when every guarded piece is finite but the final sum
# `ml_from(...) + logdet(chH)/2 - ...` is not. Before the fix, nll_reml returned that sum unchecked
# (nll_full already had `isfinite(v) ? v : 1e18`), so a wild line-search trial gave NaN to Hager-Zhang,
# which asserts a finite value while it brackets. Points found by a random scan of 200000 trial points.
using DRModels
using Test, DelimitedFiles

const _FIXR = joinpath(@__DIR__, "fixtures", "biv_re_domainfix")

@testset "bivariate ordinary (1 | p | g): REML objective never returns a non-finite value" begin
    script = """
    using DRModels, DelimitedFiles, Logging
    cap = Ref{Any}(nothing)
    DRModels._biv_re_best_start(run, obj, x0::AbstractVector) = (cap[] = obj; error("captured"))
    f = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    m, h = readdlm(joinpath($(repr(_FIXR)), "r7080.csv"), ',', Any; header = true)
    cols = Pair{Symbol,Any}[]
    for (j, n) in enumerate(String.(vec(h)))
        c = m[:, j]; push!(cols, Symbol(n) => n == "g" ? String.(c) : Float64.(c))
    end
    try with_logger(NullLogger()) do; drm(f, Gaussian(); data = (; cols...), method = :REML); end catch e; end
    obj = cap[]
    for x in ([-344.1886922650463, 334.87948244039774, -653.3917051803579, -303.97357970337174, 15.601446303387807, -157.07237506829645],
              [-344.6979459057314, 89.48341504050799, -132.44193108141587, -489.87532523030615, 489.8758075683152, -183.2285553130492],
              [-343.8904635555785, 282.48414745475566, -19.411264427864314, -653.516525777631, -312.5148250342567, -461.90154967224817])
        println("POINT ", repr(obj(x)))
    end
    """
    out = IOBuffer()
    ok = success(pipeline(`$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $script`; stdout = out, stderr = devnull))
    @test ok
    v = [parse(Float64, split(l)[2]) for l in split(String(take!(out)), '\n') if startswith(l, "POINT")]
    @test length(v) == 3
    @test all(isfinite, v)
    @test all(==(1e18), v)
end
