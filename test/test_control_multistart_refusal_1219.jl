# Refs #1219: the issue's model, one `(1 | Seed)` with `sigma ~ age`, honours `multi_start`
# since #1508. A mixed model of another shape still refuses maxit/start/multi_start before
# fitting, and the message names #1219.
using DRModels
using Test, Random, Logging

@testset "DRMControl multi_start on (1|g) routes (#1219)" begin
    Random.seed!(20261031)
    n = 84
    g = repeat(string.(1:14), inner = 6)[1:n]
    age = (collect(1:n) .- n / 2) ./ 10
    y = 4.5 .+ 0.3 .* age .+ 0.02 .* age .^ 2 .+ randn(n)
    data = (; y, age, Seed = g)
    f = bf(@formula(y ~ age + age^2 + (1|Seed)), @formula(sigma ~ age))
    fit = Logging.with_logger(Logging.NullLogger()) do
        drm(f, Gaussian(); data, control = DRMControl(multi_start = 5))
    end
    @test length(control_info(fit).start_logliks) == 5
    @test control_info(fit).start_logliks[1] == loglikelihood(drm(f, Gaussian(); data))

    fslope = bf(@formula(y ~ age + age^2 + (1 + age|Seed)), @formula(sigma ~ age))
    msg = try
        drm(fslope, Gaussian(); data, control = DRMControl(multi_start = 5))
        ""
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    @test occursin("#1219", msg)
    @test occursin("drm_control(multi_start", msg)
    @test occursin("refused before it started", msg)
end
