# MoreThuente can throw `ArgumentError("Minimizer not bracketed")`, which Optim does not catch. Seen on
# GitHub in a two-response REML fit with responses in very different units. It depends on the machine, so
# the test uses an objective whose values contradict its gradient.
using DRModels, Test
using DRModels: Optim

@testset "a line search that finds no bracket is a failed fit, not a crash" begin
    calls = Ref(0)
    broken(args...) = (calls[] += 1; calls[] > 2 ? throw(ArgumentError("Minimizer not bracketed")) :
                       Optim.LineSearches.MoreThuente()(args...))
    f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    g!(G, x) = (G[1] = -2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2); G[2] = 200 * (x[2] - x[1]^2); G)
    @test_throws ArgumentError Optim.optimize(f, g!, [-1.2, 1.0], Optim.LBFGS(linesearch = broken))
    for method in (Optim.LBFGS, Optim.BFGS)
        calls[] = 0
        accepted = Ref([-1.2, 1.0])
        opts = Optim.Options(extended_trace = true, callback = st -> (accepted[] = copy(st.metadata["x"]); false))
        res = Optim.optimize(f, g!, [-1.2, 1.0], method(linesearch = DRModels._GuardedMoreThuente(broken)), opts)
        @test calls[] == 3 && !Optim.converged(res)
        @test Optim.minimizer(res) == accepted[] && f(accepted[]) < f([-1.2, 1.0])
    end
    # Any other error is passed on, and a normal search is unchanged.
    other = DRModels._GuardedMoreThuente((args...) -> throw(ArgumentError("something else")))
    @test_throws ArgumentError Optim.optimize(f, g!, [-1.2, 1.0], Optim.LBFGS(linesearch = other))
    plain = Optim.optimize(f, g!, [-1.2, 1.0], Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente()))
    guarded = Optim.optimize(f, g!, [-1.2, 1.0], Optim.LBFGS(linesearch = DRModels._GuardedMoreThuente()))
    @test Optim.minimizer(plain) == Optim.minimizer(guarded) && Optim.converged(guarded)
end
