# W16D-03-F1: the multi-start picker ranked starts by Optim.minimum(res), which holds a
# rejected line-search trial's value after a failed L-BFGS line search (see
# src/optim_minimum_guard.jl). With the route's objective supplied it scores each start
# at its returned minimizer, as drmTMB ranks on the returned objective.
using DRModels, Test
using DRModels: Optim

@testset "W16D-03-F1 multi-start ranks starts by the objective at the minimizer" begin
    SENTINEL = 1e18
    f(x) = x[1] > 5.0 ? SENTINEL : (x[1] - 3.0)^2
    g!(G, x) = (G[1] = x[1] > 5.0 ? 0.0 : 2 * (x[1] - 3.0))
    failing = (x, opts, method) -> Optim.optimize(f, g!, x,
        Optim.LBFGS(alphaguess = Optim.LineSearches.InitialStatic(alpha = 1e7),
                    linesearch = Optim.LineSearches.HagerZhang(linesearchmax = 2)),
        Optim.Options(iterations = 50, allow_f_increases = true))
    # a second start whose true objective is 10 (worse than the failed run's 9)
    x_ten = [3.0 - sqrt(10.0)]
    function make_run()
        calls = Ref(0)
        return (x, opts, method) -> begin
            calls[] += 1
            calls[] == 1 ? failing(x, opts, method) :
                Optim.optimize(f, g!, x_ten, Optim.LBFGS(), Optim.Options(iterations = 0))
        end
    end
    function pick(; objective)
        scope = DRModels._ControlScope(DRMControl(multi_start = 2, se = false), nothing, nothing,
                                       false, false, false, Float64[], 0, NamedTuple[], :none)
        res = Base.task_local_storage(
            () -> DRModels._ctl_optimize(make_run(), [0.0]; g_tol = 1e-8, objective = objective),
            :DRModels_drm_control_scope, scope)
        return scope, res
    end

    # the failure mode this test relies on (a green run without it would mean Optim changed)
    r1 = failing([0.0], nothing, nothing)
    @test !Optim.converged(r1) && Optim.minimum(r1) == SENTINEL
    @test isapprox(f(Optim.minimizer(r1)), 9.0; atol = 1e-8)

    scope, res = pick(objective = f)
    @test scope.kept == 1
    @test isapprox(scope.start_nll[1], 9.0; atol = 1e-8)
    @test isapprox(scope.start_nll[2], 10.0; atol = 1e-8)
    @test isapprox(scope.optimizer_runs[1].objective, 9.0; atol = 1e-8)
    @test isapprox(f(Optim.minimizer(res)), 9.0; atol = 1e-8)

    # without the objective the cached value is used, as before this change
    scope0, _ = pick(objective = nothing)
    @test scope0.kept == 2
    @test scope0.start_nll[1] == SENTINEL
end
