# DRModels.jl#1578: drmTMB-style parallel= is refused with a pointer to threads=
module TestIssue1578BootstrapParallelKw

using DRModels, Random, Test

function _argmsg(f)
    try
        f()
        error("expected an ArgumentError")
    catch err
        err isa ArgumentError || rethrow()
        return err.msg
    end
end

@testset "issue 1578: bootstrap rejects parallel= keyword" begin
    rng = MersenneTwister(1)
    y = randn(rng, 60)
    yp = Float64.(rand(rng, 0:4, 60))
    data = (; y, yp)
    fg = bf(@formula(y ~ 1), @formula(sigma ~ 1))
    fp = bf(@formula(yp ~ 1))
    for (form, fam) in ((fg, Gaussian()), (fp, Poisson()))
        fit = drm(form, fam; data)
        for boot in (bootstrap_result, bootstrap_ci, bootstrap_summary), parallel in (true, false)
            for f in (() -> boot(fit; data, B = 2, rng, parallel),
                      () -> boot(form, fam; data, B = 2, rng, parallel),
                      () -> boot(fit; parallel))      # reported before the missing `data`
                msg = _argmsg(f)
                @test occursin("parallel", msg)
                @test occursin("threads", msg)
                @test occursin(string(nameof(boot)), msg)
            end
        end
        @test bootstrap_result(fit; data, B = 2, rng, threads = false).attempted == 2
    end
end

end
