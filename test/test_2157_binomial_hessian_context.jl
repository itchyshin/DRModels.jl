# #2157: the singular-Hessian warning of a Binomial `(1 | g)` fit at the random-effect SD
# boundary named no model (`context = ""`), where the Gaussian fit names its own. The
# Binomial route now passes a descriptive context. The fit itself is unchanged: same
# log-likelihood, same `:boundary` status.
#
# Data: matched strata (the shape of R's `infert`), one case and one control per stratum, so
# the response is exactly under-dispersed within a stratum and the group SD goes to 0.

using DRModels
using Test
using Logging

@testset "#2157 Binomial (1 | g) singular-Hessian context" begin
    G = 60
    id = repeat(1:G, inner = 2)
    y = repeat([1.0, 0.0], G)                       # one case, one control per stratum
    x1 = Float64[]; x2 = Float64[]
    for g in 1:G
        push!(x1, mod(3g, 5) / 4);     push!(x2, mod(g, 2))        # case row
        push!(x1, mod(2g + 1, 5) / 4); push!(x2, mod(g + 1, 3) / 2)  # control row
    end
    data = (; y, x1, x2, id)

    fit = nothing
    logs, _ = Test.collect_test_logs(min_level = Logging.Warn) do
        fit = drm(bf(@formula(y ~ x1 + x2 + (1 | id))), Binomial(); data = data)
    end

    # The fit is unchanged: boundary status, finite log-likelihood equal to the
    # fixed-effect logistic fit (the random-effect SD is 0 there).
    @test convergence_status(fit) === :boundary
    ref = drm(bf(@formula(y ~ x1 + x2)), Binomial(); data = data)
    @test isfinite(loglik(fit))
    @test isapprox(loglik(fit), loglik(ref); atol = 1e-3)

    # No warning from this fit carries an empty context; a singular-Hessian warning, if
    # emitted, names the Binomial `(1 | id)` model.
    ctx(r) = get(r.kwargs, :context, nothing)
    for r in logs
        c = ctx(r)
        c === nothing && continue
        @test !isempty(String(c))
    end
    singular = filter(r -> occursin("numerically singular", string(r.message)), logs)
    for r in singular
        @test ctx(r) !== nothing
        @test occursin("Binomial (1 | id)", String(ctx(r)))
    end

    # The shared helper forwards `context` and keeps its default behaviour.
    H = [4.0 1.0; 1.0 3.0]
    @test DRModels._vcov_or_nan(H; context = "Binomial (1 | id) AGHQ") ≈ DRModels._vcov_or_nan(H)
end
