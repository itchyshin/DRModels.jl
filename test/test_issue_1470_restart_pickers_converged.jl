using DRModels, Test

# #1470: multi-start / restart pickers must prefer a converged candidate over a
# lower-objective non-converged one; if none converged, keep the lowest objective
# (the route's own convergence reporting then speaks for it).
const _O = DRModels.Optim

@testset "#1470 restart pickers prefer converged" begin
    @testset "_restart_prefer rule" begin
        pref = DRModels._restart_prefer
        @test pref(true, 5.0, false, -50.0)        # converged beats lower non-converged
        @test !pref(false, -50.0, true, 5.0)       # non-converged never displaces converged
        @test pref(true, 1.0, true, 2.0)           # both converged: lower objective
        @test !pref(true, 3.0, true, 2.0)
        @test pref(false, 1.0, false, 2.0)         # none converged: old behaviour (lowest)
        @test !pref(false, 3.0, false, 2.0)
    end

    @testset "DRMControl multi_start picker (control.jl)" begin
        calls = Ref(0)
        run = function (x0, opts, method)
            calls[] += 1
            if calls[] == 1   # lower objective, NOT converged (0 iterations)
                return _O.optimize(x -> x[1]^2 - 100, [2.0], _O.LBFGS(),
                                   _O.Options(iterations = 0))
            else              # higher objective, converged
                return _O.optimize(x -> (x[1] - 1)^2, [2.0], _O.LBFGS(),
                                   _O.Options(g_tol = 1e-8))
            end
        end
        ctl = DRMControl(multi_start = 2)
        scope = DRModels._ControlScope(ctl, nothing, nothing, false, false, false,
                                       Float64[], 0, NamedTuple[], :none)
        res = task_local_storage(DRModels._CTL_KEY, scope) do
            DRModels._ctl_optimize(run, [2.0]; g_tol = 1e-8)
        end
        @test calls[] == 2
        @test _O.converged(res)
        @test scope.kept == 2
        @test _O.minimum(res) > -50   # the converged (higher-objective) one

        # None converged: lowest objective kept, as before.
        calls[] = 0
        run2 = function (x0, opts, method)
            calls[] += 1
            f = calls[] == 1 ? (x -> x[1]^2 - 100) : (x -> x[1]^2)
            return _O.optimize(f, [2.0], _O.LBFGS(), _O.Options(iterations = 0))
        end
        scope2 = DRModels._ControlScope(ctl, nothing, nothing, false, false, false,
                                        Float64[], 0, NamedTuple[], :none)
        res2 = task_local_storage(DRModels._CTL_KEY, scope2) do
            DRModels._ctl_optimize(run2, [2.0]; g_tol = 1e-8)
        end
        @test !_O.converged(res2)
        @test scope2.kept == 1
    end
end
