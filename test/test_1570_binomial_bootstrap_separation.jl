# DRModels.jl#1570 — completely separated Binomial bootstrap must not report success with
# zero-width CIs when `check_converged = true`.

using Random
using DRModels
using Test

@testset "#1570 binomial complete separation bootstrap" begin
    Random.seed!(4026)
    n = 40
    x = repeat([0.0, 1.0], outer = n ÷ 2)
    y = ifelse.(x .> 0, 1.0, 0.0)
    data = (; y, x)

    fit = drm(bf(@formula(y ~ x)), Binomial(); data = data)
    @test fit.converged
    @test !is_converged(fit)
    @test convergence_status(fit) === :degenerate

    logs, err = Test.collect_test_logs() do
        try
            bootstrap_result(
                fit; data = data, B = 20,
                rng = MersenneTwister(4026), threads = false, check_converged = true)
            return nothing
        catch err
            return err
        end
    end
    @test err isa ErrorException
    @test occursin("all 20 bootstrap replicates failed", sprint(showerror, err))
    @test occursin("degenerate optimum", sprint(showerror, err))
    @test any(l -> occursin("seed fit has (quasi-)complete separation", string(l.message)) &&
                 occursin(":binomial_separation", string(l.message)), logs)
    @test fit.geometry === :binomial_separation
end

@testset "#1570 only the separated refits are dropped" begin
    # a weak overlap: some simulated responses are separated, the original is not
    x = collect(1.0:10.0); y = [0.0, 0, 0, 1, 0, 1, 0, 1, 1, 1]
    data = (; y, x)
    fit = drm(bf(@formula(y ~ x)), Binomial(); data)
    @test fit.geometry === :ok
    run(cc) = bootstrap_result(fit; data, B = 60, rng = MersenneTwister(1), check_converged = cc)
    kept = run(true); all_refits = run(false)
    @test 0 < kept.failed < 60
    @test kept.used + kept.failed == 60
    slope(r) = only(q for q in r.summary if q.coef == "x")
    @test slope(kept).upper < slope(all_refits).upper
end

@testset "#1570 the gate accepts fits that are not a DrmFit" begin
    # the joint missing-data fits define only `_converged_nondegenerate`
    @test DRModels._bootstrap_separation_fit(nothing) === false
    @test hasmethod(DRModels._bootstrap_refit_ok, Tuple{DRModels.JointDrmFit})
end
