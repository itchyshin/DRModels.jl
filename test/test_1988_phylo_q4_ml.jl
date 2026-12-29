# Issue #1988: the four-axis phylogenetic ML fit stopped at log-likelihood -1376.0844, below
# the -1376.0119 of drmTMB on the same rows and tree.
#
# Λ = LLᵀ is fitted through log(L[j, j]). The optimiser had driven L[3, 3] to 0 with L[4, 3]
# on the wrong side of 0. Λ is unchanged when the sign of a whole column of L changes, so the
# path to the optimum continues through L[3, 3] < 0, which log(L[3, 3]) cannot reach. The
# gradient in log(L[3, 3]) goes to 0 there although the likelihood still rises.
#
# Fixture: the simulated data and tree of the issue (`set.seed(619)`), and the values printed by
# drmTMB 0.9.0 at commit 99bb72f65. Only generated output is stored.
#
#   julia --project=. -e 'include("test/test_1988_phylo_q4_ml.jl")'

module Test1988PhyloQ4ML

using DRModels
using LinearAlgebra
using Test

const FIXTURE = joinpath(@__DIR__, "fixtures", "phylo_q4_ml_1988")

const R_LOGLIK = -1376.01191072963
const R_BETA = [-0.459054541036936, 0.420629437093542, -0.499977893600856, 0.512125711172791,
                -0.336835141634126, 0.213404772199679, 0.247887606768561]
const R_SD = [0.700649439475065, 0.590927348386510, 0.555422980893220, 0.411054854730239]
# (mu1, mu2), (mu1, sigma1), (mu1, sigma2), (mu2, sigma1), (mu2, sigma2), (sigma1, sigma2)
const R_COR = [0.3851085893930757, 0.5050008764592049, -0.0168890813141064,
               -0.5969783682984865, 0.0263440224434994, -0.1363873399821018]

function load_data()
    rows = [split(row, '\t') for row in readlines(joinpath(FIXTURE, "data.tsv"))[2:end]]
    return (; taxon = String[row[1] for row in rows],
            x = [parse(Float64, row[2]) for row in rows],
            height = [parse(Float64, row[3]) for row in rows],
            mass = [parse(Float64, row[4]) for row in rows])
end

const FORM = bf(mu1 = @formula(height ~ x + phylo(1 | joint | taxon)),
                mu2 = @formula(mass ~ x + phylo(1 | joint | taxon)),
                sigma1 = @formula(sigma1 ~ 1 + phylo(1 | joint | taxon)),
                sigma2 = @formula(sigma2 ~ 1 + phylo(1 | joint | taxon)))

fit_q4(; kw...) = drm(FORM, Gaussian(); data = load_data(),
                      tree = read(joinpath(FIXTURE, "tree.nwk"), String), q4_vcov = false, kw...)

correlations(Λ) = (s = sqrt.(diag(Λ)); [Λ[i, j] / (s[i] * s[j]) for i in 1:3 for j in (i + 1):4])

@testset "#1988: four-axis phylogenetic ML reaches the drmTMB optimum" begin
    @testset "default tolerances" begin
        @test fit_q4().loglik > R_LOGLIK - 1e-3
    end

    @testset "tolerances of the issue" begin
        fit = fit_q4(q4_f_reltol = 1e-12, q4_g_tol = 1e-7, q4_iterations = 2200)
        Λ = fit.ranef.Sigma_a
        @test fit.loglik ≈ R_LOGLIK atol = 1e-4
        @test fit.theta[1:7] ≈ R_BETA atol = 2e-3
        @test sqrt.(diag(Λ)) ≈ R_SD atol = 1e-3
        @test correlations(Λ) ≈ R_COR atol = 5e-3
        # The stored value is the objective at the stored estimates.
        @test -fit.nll(fit.theta) ≈ fit.loglik atol = 1e-6
    end

    # The step itself, on f(L) = ‖LLᵀ - T‖², whose minimum is known.
    @testset "reflecting a collapsed pivot" begin
        L0 = [0.7 0 0 0; 0.3 0.6 0 0; 0.2 -0.2 0.5 0; -0.2 0.1 0.2 0.4]
        diagonal = (1, 5, 8, 10)
        lc(L) = [i == j ? log(L[i, i]) : L[i, j] for j in 1:4 for i in j:4]
        for units in (1.0, 1e-3)
            S = Diagonal([units, 1.0, 1.0, 1.0])
            T = S * L0 * L0' * S
            function fg!(F, G, θ)
                L = zeros(4, 4)
                for (k, (i, j)) in enumerate((i, j) for j in 1:4 for i in j:4)
                    L[i, j] = i == j ? exp(θ[k]) : θ[k]
                end
                R = L * L' - T
                if G !== nothing
                    D = 4 * R * L
                    G .= [i == j ? D[i, i] * L[i, i] : D[i, j] for j in 1:4 for i in j:4]
                end
                return sum(abs2, R)
            end
            @test DRModels._q4_reflect_collapsed_pivot(fg!, lc(S * L0), 0) === nothing
            for j in 1:3
                L = S * L0
                L[j, j] *= 1e-6
                L[(j + 1):4, j] .*= -1
                θ = lc(L)
                start = DRModels._q4_reflect_collapsed_pivot(fg!, θ, 0)
                @test start !== nothing
                start === nothing && continue
                @test fg!(true, nothing, start) < fg!(true, nothing, θ)
                @test start[diagonal[j]] > θ[diagonal[j]]
                @test all(start[k] == -θ[k] for k in (diagonal[j] + 1):(diagonal[j + 1] - 1))
            end
        end
    end
end

end # module
