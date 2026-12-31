using DRModels
using Test, Logging

# #2157: the singular-Hessian warning of a random-effect fit at the boundary names the model.
@testset "singular-Hessian warning context (#2157)" begin
    id = repeat(1:40, inner = 2)
    data = (; y = repeat([1.0, 0.0], 40), x = [Float64(mod(k, 7)) for k in 1:80], id = string.(id))
    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = with_logger(logger) do
        drm(bf(@formula(y ~ x + (1 | id))), Binomial(); data)
    end
    @test convergence_status(fit) === :boundary
    hits = [r for r in logger.logs if occursin("numerically singular", string(r.message))]
    @test !isempty(hits)
    @test all(r -> occursin("Binomial", r.kwargs[:context]) && occursin("id", r.kwargs[:context]), hits)
end
