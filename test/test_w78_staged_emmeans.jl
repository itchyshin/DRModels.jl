# #2120: an R method that refuses a request is not a marginal-means estimator.
# Replay the positive controls separately from the two public R refusals.
using Test, DRModels
using DelimitedFiles: readdlm

@testset "Staged associations and the emmeans boundary (#2120)" begin
    root = joinpath(@__DIR__, "fixtures", "w78_staged_emmeans")
    values, header = readdlm(joinpath(root, "data.tsv"), '\t', Float64; header = true)
    data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(values)))
    @test size(values) == (144, 6)

    rows, fields = readdlm(joinpath(root, "reference.tsv"), '\t', String; header = true)
    @test vec(fields) == ["pair", "case", "status", "link", "eta", "loglik", "recover_data", "emm_basis"]
    @test size(rows) == (7, 8)
    msg = "emmeans is unavailable for Arc 6 frozen-margin association estimates."
    @test all(==(msg), rows[:, 7])
    @test all(==(msg), rows[:, 8])

    # Only the R dispatch is under test for these two cases.
    for (case, pair, status) in (("varying", "bernoulli_nbinom2", "interior"),
                                 ("boundary", "bernoulli_bernoulli", "boundary_unresolved"))
        i = only(findall(==(case), rows[:, 2]))
        @test (rows[i, 1], rows[i, 3]) == (pair, status)
        @test all(==("NA"), rows[i, 4:6])
    end

    g = drm(bf(@formula(g ~ x), @formula(sigma ~ 1)), Gaussian(); data)
    b1 = drm(bf(@formula(b1 ~ x)), Binomial(); data)
    b2 = drm(bf(@formula(b2 ~ x)), Binomial(); data)
    n1 = drm(bf(@formula(n1 ~ x), @formula(sigma ~ 1)), NegBinomial2(); data)
    n2 = drm(bf(@formula(n2 ~ x), @formula(sigma ~ 1)), NegBinomial2(); data)
    margins = (g, b1, b2, n1, n2)
    newrows = (x = [-1.0, 0.0, 1.0],)
    expected, columns = readdlm(joinpath(root, "margins.tsv"), '\t', Float64; header = true)
    @test columns == header
    @test expected[:, 1] == newrows.x
    predictions() = hcat((predict(m, newrows; type = :response) for m in margins)...)
    before = predictions()
    @test size(before) == (3, 5)
    for j in axes(before, 2), i in axes(before, 1)
        @test before[i, j] ≈ expected[i, j+1] atol = 1e-6 rtol = 1e-4
    end

    for (pair, left, right) in ((:gaussian_bernoulli, g, b2), (:gaussian_nbinom2, n2, g),
                                (:bernoulli_bernoulli, b1, b2), (:bernoulli_nbinom2, b1, n2),
                                (:nbinom2_nbinom2, n1, n2))
        @testset "$pair" begin
            i = only(findall((rows[:, 1] .== string(pair)) .& (rows[:, 2] .== "constant")))
            @test rows[i, 3] == "interior"
            link, eta, ll = parse.(Float64, rows[i, 4:6])
            for (m1, m2) in ((left, right), (right, left))
                fit = associate_pairs(m1, m2; kernel = latent_normal())
                report = association(fit)
                @test report.pair_class === pair
                @test report.nobs == size(values, 1)
                @test !report.near_boundary && !report.multistart_disagreement
                @test report.curvature < 0
                @test occursin("conditional", report.uncertainty)
                @test occursin("frozen", report.uncertainty)
                @test report.eta ≈ 0.999999 * tanh(only(fit.coefficients)) atol = 1e-12
                @test only(fit.coefficients) ≈ link atol = 1e-6
                @test report.eta ≈ eta atol = 1e-6
                @test fit.loglik ≈ ll atol = 1e-6
            end
        end
    end
    @test predictions() == before
end
