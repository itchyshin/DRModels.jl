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

    # Run the picker on two prepared Optim results; returns the index of the kept start.
    function kept_of(results; objective = nothing)
        k = Ref(0)
        scope = DRModels._ControlScope(DRMControl(multi_start = 2), nothing, nothing, false,
                                       false, false, Float64[], 0, NamedTuple[], :none)
        task_local_storage(DRModels._CTL_KEY, scope) do
            DRModels._ctl_optimize((x0, opts, method) -> results[k[] += 1], [2.0];
                                   g_tol = 1e-8, objective)
        end
        return scope.kept
    end

    @testset "a stalled start does not replace a lower one that ran out of iterations" begin
        steep(x) = 1e4 * (x[1]^2 + 0.3 * x[1]^4)
        capped = _O.optimize(x -> steep(x) - 1e6, [2.0], _O.LBFGS(), _O.Options(iterations = 0))
        # `f_abstol = Inf` stops after one step with a large gradient, as a stalled
        # line search does; Optim calls it converged.
        stalled = _O.optimize(steep, [2.0], _O.LBFGS(), _O.Options(f_abstol = Inf, g_tol = 1e-8))
        @test _O.converged(stalled) && _O.g_residual(stalled) > 1
        @test !_O.converged(capped)
        @test _O.minimum(stalled) > _O.minimum(capped)
        @test kept_of([capped, stalled]) == 1
        @test kept_of([stalled, capped]) == 2
    end

    @testset "a stationary start above the absolute 1e-8 bar still counts as converged" begin
        # Two wells. The lower one is steep (a predictor in large units), so its run stops
        # above 1e-8, at a Newton step that is negligible in SE units.
        f(x) = x[1] < 0 ? 1e10 * (cosh(x[1] + sqrt(5)) - 1) - 5 : 0.5 * (x[1] - 2)^2
        low = _O.optimize(f, [-sqrt(5) + 0.1], _O.LBFGS(), _O.Options(f_abstol = Inf);
                          autodiff = :forward)
        @test !DRModels.drm_optim_converged(low)
        high = _O.optimize(f, [2.5], _O.LBFGS(), _O.Options(g_tol = 1e-8); autodiff = :forward)
        @test DRModels._ctl_start_converged(f, high)
        @test DRModels._ctl_start_converged(f, low)
        @test kept_of([low, high]; objective = f) == 1
        @test kept_of([high, low]; objective = f) == 2
    end

    @testset "location-only pickers use the gradient, not Optim's flag" begin
        ok = DRModels._loconly_start_ok
        @test ok(1e-4, 1e-6)
        @test !ok(0.5, 1e-6)
        @test !ok(NaN, 1e-6)
    end
end
