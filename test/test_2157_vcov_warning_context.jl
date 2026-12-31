# DRModels.jl#2157: the singular-Hessian warning must name the fit it is about.
# A Binomial (1 | g) fit at the group-SD boundary used to warn with `context = ""`.

using DRModels
using Test
using Logging

@testset "singular-Hessian warning context (#2157)" begin
    x = [1.43941117899116, 0.778826426368403, 0.192743160380563, -0.3244252191031, 2.09766874641634, 0.369686510094048, 1.79478191004505, 0.606502031264434, 0.0312916522780309, -0.910572582677395, 0.806725615836395, 0.612734177592478, -0.611163641309853, -0.159343666027289, 1.05500813010401, -1.06458870705857, 1.12065628331957, 0.387953130608195, -0.224004141372002, -0.109023652368118]
    g = repeat(["g01", "g02", "g03", "g04"], 5)
    s = [4, 6, 4, 7, 6, 3, 4, 6, 3, 5, 5, 6, 5, 7, 7, 5, 6, 5, 2, 5]
    fl = [4, 2, 4, 1, 2, 5, 4, 2, 5, 3, 3, 2, 3, 1, 1, 3, 2, 3, 6, 3]
    d = (; x, g, s, fl)

    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = Logging.with_logger(logger) do
        drm(bf(@formula(cbind(s, fl) ~ x + (1 | g))), Binomial(); data = d)
    end
    @test convergence_status(fit) === :boundary

    recs = filter(r -> occursin("numerically singular", string(r.message)), logger.logs)
    @test length(recs) == 1
    @test only(recs).kwargs[:context] == "Binomial fit"
end
