using Test, DRModels, LinearAlgebra, SparseArrays

# W13D-04-F4: mstep_beta looped over 1:prob.p (levels), so replicate rows of a level
# were dropped and the update depended on row order.
function _w13_prob(y1, group, nlev)
    n = length(y1)
    Q = Matrix{Float64}(I, nlev, nlev)
    ones1 = ones(n, 1)
    prob, _ = DRModels.make_problem_from_Q(Q, y1, fill(NaN, n), ones1, ones1, ones1, ones1, ones1;
                                           group = group)
    return prob
end

@testset "W13D-04-F4: mstep_beta uses every data row" begin
    beta0 = (mu1 = [0.5], mu2 = [0.0], s1 = [0.0], s2 = [0.0], rho = [0.0])
    # two replicate rows of one level: the intercept is their mean and the log-sd is
    # that of the two rows, whatever the row order
    for y in ([0.0, 2.0], [2.0, 0.0])
        f = DRModels.mstep_beta(_w13_prob(y, [1, 1], 1), zeros(4), beta0)
        @test isapprox(f.mu1[1], 1.0; atol = 1e-3)
        @test isapprox(f.s1[1], 0.0; atol = 1e-2)
    end
    # one row per level (rows == levels) is the previously correct case and must give
    # the same answer
    f2 = DRModels.mstep_beta(_w13_prob([0.0, 2.0], [1, 2], 2), zeros(8), beta0)
    @test isapprox(f2.mu1[1], 1.0; atol = 1e-3)
    @test isapprox(f2.s1[1], 0.0; atol = 1e-2)
end
