module W25BEmSquaremContractTest

using Test, LinearAlgebra, Random

# Load the optimizer without the standalone driver or sparse fitting dependencies.
let path = joinpath(@__DIR__, "..", "src", "experimental", "em_squarem_fit.jl")
    lines = Iterators.takewhile(
        line -> !startswith(line, "if abspath(PROGRAM_FILE)"), readlines(path))
    source = join((line for line in lines if !startswith(line, "using ") &&
                   !startswith(line, "include(")), "\n")
    Base.include_string(@__MODULE__, source, path)
end

# The first two calls are plain EM. A third call stabilises the extrapolation.
struct ScriptedEM
    steps::Vector{Vector{Float64}}
    scores::Vector{Float64}
    calls::Base.RefValue{Int}
end

function make_em_map(p::ScriptedEM, Q, warm)
    return function (θ)
        @test all(isfinite, θ)
        i = (p.calls[] += 1)
        warm[] = [Float64(i)]
        return p.steps[i]
    end
end

function marginal_at(p::ScriptedEM, Q, θ, warm)
    @test all(isfinite, θ)
    warm[] === nothing && return 0.0
    if θ == p.steps[2]
        @test warm[] == [2.0]
        return p.scores[1]
    end
    @test θ == p.steps[3]
    return p.scores[2]
end

state(x, y=0.0) = vcat(x, y, zeros(15))
function trial(first, second; third=state(3.0), plain=1.0, accelerated=2.0)
    p = ScriptedEM([first, second, third], [plain, accelerated], Ref(0))
    result = squarem(p, nothing, zeros(17); max_it=1, verbose=false)
    @test all(isfinite, result.ll_hist) && issorted(result.ll_hist)
    return result, p.calls[]
end

@testset "SQUAREM packing and input contract" begin
    rng = Random.Xoshiro(20261228)
    β = (mu1=randn(rng, 2), mu2=randn(rng, 2), s1=randn(rng, 1),
         s2=randn(rng, 1), rho=randn(rng, 1))
    # Binary fractions make the Cholesky round trip exact.
    L = [1.0 0 0 0; 0.5 1 0 0; -0.25 0.5 1 0; 0.125 -0.5 0.25 1]
    Λ = L * L'
    θ = pack(β, Λ)
    @test θ == vcat(values(β)..., [0, 0.5, -0.25, 0.125, 0, 0.5, -0.5, 0, 0.25, 0])
    @test unpack17(θ) == (β, Λ)
    @test pack(unpack17(θ)...) == θ
    @test unpack17(pack(β, 4.0 * I(4))) == (β, Matrix(4.0 * I(4)))

    @test_throws ArgumentError pack((; β.mu1, β.mu2, β.s1, β.s2), Λ)
    @test_throws ArgumentError pack((; β..., extra=[0.0]), Λ)
    for (name, block) in pairs(β)
        for bad in (Float64[], [block; 0.0], fill(Inf, length(block)), fill(NaN, length(block)))
            @test_throws ArgumentError pack(merge(β, NamedTuple{(name,)}((bad,))), Λ)
        end
    end
    for bad in (ones(3, 3), ones(4, 5), L, zeros(4, 4), Diagonal([1., 1., 1., -1.]),
                fill(NaN, 4, 4), fill(Inf, 4, 4))
        @test_throws ArgumentError pack(β, bad)
    end
    for bad in (θ[1:16], [θ; 0.0], state(NaN), state(Inf), [θ[1:16]; -Inf])
        @test_throws ArgumentError unpack17(bad)
        @test_throws ArgumentError squarem(nothing, nothing, bad)
    end
    for limit in (0, -1)
        @test_throws ArgumentError squarem(nothing, nothing, θ; max_it=limit)
    end
    for tol in (0.0, -1.0, Inf, -Inf, NaN)
        @test_throws ArgumentError squarem(nothing, nothing, θ; tol)
    end
end

@testset "SQUAREM safe extrapolation" begin
    # A small change in curvature can push a finite log diagonal beyond exp's range.
    logstep = state(0.)
    logstep[8] = 100.
    for (a, b) in ((logstep, 1.9 .* logstep),
                   (state(8e307), state(1.6e308, 1e-10)),   # α overflows
                   (state(1e154), state(2e154, 1.)),       # extrapolated vector overflows
                   (state(1.), state(2.)),                  # zero curvature
                   (state(1.), state(1e200)),               # v'v overflows
                   (state(1e308), state(-1e308)),           # v overflows
                   (state(1e200), state(2e200, 1.)))        # α² overflows
        result, calls = trial(a, b)
        @test calls == 2
        @test (result.β, result.Λ) == unpack17(b)
        @test result.ll_hist == [0., 1.]
    end
    a, b = state(1.), state(1.5)
    result, calls = trial(a, b)
    @test calls == 3
    @test result.ll_hist == [0., 2.]
    for score in (NaN, Inf, -Inf, -1.)
        result, calls = trial(a, b; accelerated=score)
        @test calls == 3
        @test result.β.mu1 == b[1:2]
        @test result.ll_hist == [0., 1.]
        stopped, _ = trial(a, b; accelerated=-1., plain=score)
        @test stopped.ll_hist == [0.]
        @test stopped.β.mu1 == zeros(2)
    end
    result, _ = trial(a, b; third=state(NaN))
    @test result.ll_hist == [0., 1.]
end

end
