# refs #2040: information-criterion warnings must use the same convergence
# `rule` as `convergence_status` / `loglikelihood` (drmTMB structured q=4 diagnostic).
using DRModels
using Test, LinearAlgebra, Random, Logging

const _Q4_SPLIT_FORM = bf(
    mu1 = @formula(y1 ~ x + phylo(1 | loc | species)),
    mu2 = @formula(y2 ~ x + phylo(1 | loc | species)),
    sigma1 = @formula(sigma1 ~ 1 + phylo(1 | sc | species)),
    sigma2 = @formula(sigma2 ~ 1 + phylo(1 | sc | species)),
    rho12 = @formula(rho12 ~ 1),
)

function _split_tag_q4_fit(; seed = 2040, method = :ML)
    rng = MersenneTwister(seed)
    p, nrep = 40, 6
    phy = random_balanced_tree(p; branch_length = 0.2)
    species = repeat(1:p, inner = nrep)
    n = length(species)
    x = randn(rng, n)
    C = Matrix(cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 1.0))).L)
    U = C * randn(rng, p, 4) * Diagonal([1.0, 0.9, 0.6, 0.6])
    z = randn(rng, n, 2)
    y1 = 0.5 .+ 0.3 .* x .+ U[species, 1] .+ exp.(-0.5 .+ U[species, 3]) .* z[:, 1]
    y2 = -0.2 .+ 0.4 .* x .+ U[species, 2] .+ exp.(-0.4 .+ U[species, 4]) .*
         (0.3 .* z[:, 1] .+ sqrt(1 - 0.09) .* z[:, 2])
    data = (; y1, y2, x, species)
    fit = drm(
        _Q4_SPLIT_FORM,
        Gaussian();
        data,
        tree = phy,
        q4_g_tol = 1e-6,
        q4_f_reltol = 1e-13,
        q4_iterations = 500,
        q4_vcov = false,
        method = method,
    )
    return fit
end

function _expect_native_ic_warn(warn_nm::AbstractString, f, fit)
    @test_logs (:warn, Regex("^$warn_nm: .*convergence_status = not_converged")) f(fit)
end

@testset "IC warnings follow convergence_status rule (#2040)" begin
    fit = _split_tag_q4_fit()
    fixed, marker = DRModels._bivariate_q4_marker(Dict(fit.formula.forms))
    @test marker[3] == [3, 4, 6, 7]
    @test convergence_status(fit) == :not_converged
    @test convergence_status(fit; rule = :drmtmb) == :converged
    @test isfinite(fit.loglik)
    for (warn_nm, f) in (("loglik", loglik), ("loglik", loglikelihood),
                         ("aic", aic), ("bic", bic), ("deviance", deviance),
                         ("aic", aicc))
        v = _expect_native_ic_warn(warn_nm, f, fit)
        @test isfinite(v)
        @test isfinite(@test_logs f(fit; rule = :drmtmb))
    end
end
@testset "the engine diagnostic is not applied to REML fits (#2040)" begin
    fit = _split_tag_q4_fit(; method = :REML)
    @test fit.estim_method === :REML
    @test convergence_status(fit; rule = :drmtmb) == convergence_status(fit)
end
