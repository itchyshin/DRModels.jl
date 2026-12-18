using DRModels
using Test, Random

# mf_summary(fit; nobs) printed most of the summary and then failed inside
# mf_bic: a MethodError for a non-Integer nobs (1.5, NaN) and a late
# ArgumentError for 0 or a negative value. It must refuse before printing.
function _rpois_mfs(rng, λ)
    L = exp(-λ); k = 0; p = 1.0
    while true
        k += 1
        p *= rand(rng)
        p <= L && return k - 1
    end
end

@testset "mf_summary checks nobs before printing" begin
    rng = MersenneTwister(20260610)
    n = 300
    x = randn(rng, n)
    X1 = hcat(ones(n), x); X2 = hcat(ones(n), x)
    u = randn(rng, n)
    y1 = X1 * [0.5, 0.8] .+ 0.7 .* u .+ 0.5 .* randn(rng, n)
    η2 = X2 * [0.3, -0.5] .+ 0.6 .* u
    y2 = Float64[_rpois_mfs(rng, exp(clamp(η2[i], -20.0, 20.0))) for i in 1:n]
    fit = DRModels.fit_mixed_family(y1 = y1, X1 = X1, fam1 = Gaussian(),
                                    y2 = y2, X2 = X2, fam2 = DRModels.Poisson(),
                                    confint = false)
    for bad in (0, -1, 1.5, NaN)
        buf = IOBuffer()
        err = try
            mf_summary(fit; nobs = bad, io = buf)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err !== nothing && occursin("nobs must be a positive integer", sprint(showerror, err))
        @test isempty(take!(buf))
    end
    buf = IOBuffer()
    @test mf_summary(fit; nobs = n, io = buf) === fit
    @test occursin("BIC", String(take!(buf)))
end
