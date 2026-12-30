# refs #1964 (logical reference in centile_data), #1989 (failed-fit notice in the
# plain-text display).
using DRModels
using Test, LinearAlgebra

@testset "centile_data holds a logical predictor at its first observed value (#1964)" begin
    i = 1:40
    x = repeat(range(-1.0, 1.0; length = 10), 4)
    for head in (true, false)
        flag = repeat(vcat(fill(head, 10), fill(!head, 10)), 2)
        data = (; x, flag, y = 0.4 .+ 0.7 .* x .+ 1.5 .* flag .+ cos.(i))
        fit = drm(bf(@formula(y ~ x + flag)), Gaussian(); data)
        d = centile_data(fit, data; covariate = :x, n = 3, prob = [0.5])
        @test d.reference.flag === head
        pars = predict_parameters(fit, (; x = d.x, flag = fill(head, 3)))
        @test d.value ≈ pars[:mu]
    end
end

@testset "centile_data names an all-missing logical column (#1964)" begin
    for col in (Union{Missing,Bool}[missing, missing], Bool[])
        err = try
            DRModels._centile_reference(col)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("logical reference column", err.msg)
    end
    @test DRModels._centile_reference(Union{Missing,Bool}[missing, true, false]) === true
end

@testset "plain-text display marks a failed fit (#1989)" begin
    y = [1.0, 2.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0]
    make(loglik, converged) = DrmFit(Gaussian(), [:mu => 1:2], [:mu => ["(Intercept)", "x"]],
        [1.0, 2.0], Matrix{Float64}(I, 2, 2), loglik, length(y), converged,
        Dict(:mu => y), Dict(:mu => y), Dict(:sigma => ones(length(y))))
    shown(f) = sprint(show, MIME("text/plain"), f)

    bad = make(NaN, false)
    @test bad.failed
    out = shown(bad)
    @test occursin("FAILED FIT", out)
    @test occursin("Residual SD (response scale, failed fit: not a valid estimate)", out)
    @test occursin("Mean model (μ) [failed fit: not valid estimates]:", out)

    good = make(-12.0, true)
    out = shown(good)
    @test !occursin(r"failed fit"i, out)
    @test occursin("Mean model (μ):", out)
    @test occursin("(Intercept)", out)
end
