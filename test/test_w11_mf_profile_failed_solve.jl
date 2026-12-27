using Test, DRModels

# W10D-05-F7: when inner profile solves throw, _mf_profile_ci must report
# unresolved endpoints (NaN), not abort on Optim.minimizer(nothing) or on
# comparing a warm-start rescue with an absent result.
@testset "W10D-05-F7: thrown inner profile solves are unresolved, not an error" begin
    calls = Ref(0)
    obj = θ -> (calls[] += 1; calls[] == 1 ? sum(abs2, θ) : error("inner solve failed"))
    ci = DRModels._mf_profile_ci(obj, θ -> tanh(θ[1]), [0.0, 0.0], 0.0, 0.95)
    @test length(ci) == 2
    @test all(isnan, ci)
end

@testset "W10D-05-F7: a warm-start rescue after a thrown solve is used" begin
    # The objective throws whenever a solve starts from θ̂ after its first five
    # evaluations there, so later profile points must rescue from a warm start.
    FD = DRModels.ForwardDiff
    val(x) = x isa FD.Dual ? val(FD.value(x)) : x
    θ̂ = [0.3, -0.2]
    hits = Ref(0)
    obj = θ -> begin
        if all(val.(θ) .== θ̂)
            hits[] += 1
            hits[] > 5 && error("inner solve failed at the start point")
        end
        sum(abs2, θ .- θ̂)
    end
    ci = DRModels._mf_profile_ci(obj, θ -> tanh(θ[1]), θ̂, tanh(θ̂[1]), 0.95)
    @test length(ci) == 2
    @test all(x -> isnan(x) || -1 < x < 1, ci)
    @test isnan(ci[1]) || ci[1] < tanh(θ̂[1])
end
