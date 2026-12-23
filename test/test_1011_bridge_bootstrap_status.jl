using DRModels
using Random, Test

# #1011 item 3: bridge bootstrap status must not report `"bootstrap"` when too few
# refits survive (e.g. B = 199 with only two converged replicates).

@testset "#1011 bootstrap status requires enough retained refits" begin
    @test DRModels._bootstrap_status(2, 197, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(9, 10, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(98, 101, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(99, 100, false) == "bootstrap_incomplete"
    @test DRModels._bootstrap_status(10, 0, false) == "bootstrap"
    @test DRModels._bootstrap_status(12, 4, false) == "bootstrap_incomplete"
    @test DRModels._bootstrap_status(9, 0, true) == "bootstrap_unavailable"
    # Too few refits remain: one warning gives the counts and the floor (#1650).
    st = @test_logs (:warn, r"only 2 of 199 refits succeeded and at least 99 are needed") DRModels._finish_bootstrap_status(
        2, 197, String[])
    @test st == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(1, 0, false) == "bootstrap_unavailable"
end

# #1650: below the floor the limits are missing and a warning gives the counts, as in drmTMB.
@testset "#1650 a bootstrap interval needs max(10, half) successful refits" begin
    @test DRModels._bootstrap_floor.((1, 19, 20, 21, 40, 41)) == (10, 10, 10, 10, 20, 20)

    rng = MersenneTwister(1650)
    x = randn(rng, 40)
    data = (; x, y = 0.3 .+ 0.5 .* x .+ randn(rng, 40))
    form = bf(@formula(y ~ x), @formula(sigma ~ 1))
    fit = drm(form, Gaussian(); data)
    function boot(B, good)
        calls = Ref(0)
        refit(d) = (calls[] += 1) <= good ? drm(form, Gaussian(); data = d) : error("forced failure")
        return DRModels._bootstrap_result(fit, form, data, B, 0.9, MersenneTwister(2), false, refit)
    end
    limits(res, test) = all(r -> test(r.lower) && test(r.upper), res.summary)

    few = @test_logs (:warn, r"only 14 of 30 refits succeeded and at least 15 are needed") match_mode = :any boot(30, 14)
    @test (few.used, few.failed, few.status) == (14, 16, "bootstrap_unavailable")
    @test limits(few, isnan)
    @test all(r -> isfinite(r.estimate) && isfinite(r.std_error), few.summary)
    enough = boot(30, 15)
    @test enough.status == "bootstrap_incomplete" && limits(enough, isfinite)

    # `B` below 10 can never give an interval: said once, before the refits.
    small = @test_logs (:info, r"B = 9 cannot give a bootstrap interval") boot(9, 9)
    @test small.status == "bootstrap_unavailable" && limits(small, isnan)
    @test limits(@test_logs(boot(10, 10)), isfinite)

    row = drm_bridge_inference(; formula = "y ~ x; sigma ~ 1", family = "gaussian", data,
                               method = "bootstrap", B = 5, seed = 1, parm = "fixef:mu:x")
    @test row["status"] == "bootstrap_unavailable" && isnan(row["lower"]) && isnan(row["upper"])
    @test row["message"] == "5/5 successful refits; need at least 10 for an interval"
end
