# refs #1705: the polish stage of the ordinary Laplace outer loop must not swallow a
# Ctrl-C. A synthetic two-parameter kernel throws one InterruptException at call
# `trip`; for every call the outer loop makes, the interrupt has to reach the caller.
using DRModels
using Test

@testset "ordinary Laplace polish rethrows InterruptException (#1705)" begin
    target = [1.0, 0.5]
    function make_fg(trip::Int)
        calls = Ref(0)
        fg = function (θ, b0, grad)
            calls[] += 1
            calls[] == trip && throw(InterruptException())
            d = θ .- target
            v = 0.5 * sum(abs2, d) + 1.0
            return grad ? (v, collect(d), zeros(1), true) : (v, zeros(1), true)
        end
        return fg, calls
    end
    run_opt(fg) = DRModels._ordinary_laplace_optimize(fg, [0.0, 0.0], 10, 1, 1e-8;
                                                      se = false, context = "test #1705")

    fg0, calls0 = make_fg(0)
    θ̂, nllhat, converged, _ = run_opt(fg0)
    @test θ̂ ≈ target atol = 1e-6
    @test converged
    ntot = calls0[]
    @test ntot > 1

    function interrupted(trip)
        fg, _ = make_fg(trip)
        try
            run_opt(fg)
        catch e
            return e isa InterruptException
        end
        return false
    end
    swallowed = [trip for trip in 1:ntot if !interrupted(trip)]
    @test isempty(swallowed)
end
