using DRModels
using Test, Logging

# #959: the NB2 slope and sd(...) routes say when log sigma ran to the Poisson limit or to the
# upper guard inside the likelihood.
function _nb2_logs_959(f)
    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = with_logger(f, logger)
    return fit, join((string(r.message) for r in logger.logs), "\n")
end

@testset "NB2 dispersion limit warnings (#959)" begin
    n = 200
    g = string.("g", mod1.(1:n, 10))
    x = [sin(i) for i in 1:n]
    # Counts with variance below the mean: no overdispersion to estimate.
    y = [Float64(round(Int, exp(1.5 + 0.3x[i] + 0.3sin(3 * mod1(i, 10))))) for i in 1:n]
    data = (; y, x, g)
    limit = r"Poisson limit|no overdispersion"
    for form in (bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)),
                 bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1)),
                 bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1)))
        _, text = _nb2_logs_959(() -> drm(form, NegBinomial2(); data))
        @test occursin(limit, text)
    end
    # The hurdle `sd(...)` route has its own call site and message.
    hdata = (; y = [i % 5 == 0 ? 0.0 : y[i] for i in 1:n], x, g)
    _, text = _nb2_logs_959(() -> drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1),
                                        @formula(sd(g) ~ 1)), NegBinomial2(); data = hdata))
    @test occursin("no overdispersion", text)
    # The upper side, on the helper itself (counts that reach it need extreme data).
    fit, _ = _nb2_logs_959(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), NegBinomial2(); data))
    _, text = _nb2_logs_959(() -> DRModels._warn_nb2_dispersion_limit(fit, fill(25.0, n); hi = 20.0))
    @test occursin("upper limit", text)
    _, text = _nb2_logs_959(() -> DRModels._warn_nb2_dispersion_limit(fit, fill(0.0, n); hi = 20.0))
    @test isempty(text)
end
