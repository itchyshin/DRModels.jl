# A split q = 4 fit (`phylo(1 | location | g)` on the means, `phylo(1 | scale | g)` on the scales)
# holds the cross-block log-Cholesky entries of Sigma_a at 0. Its covariance, standard errors and
# convergence status must be those of the 13 estimated coordinates (#2024). They used all 17.
module Test2024SplitQ4Vcov

using DRModels, Test, LinearAlgebra, Logging, StableRNGs, Distributions
using ForwardDiff: ForwardDiff

const P, M = 36, 6
const SP = repeat(1:P, inner = M)
const L_GROUP = cholesky(Symmetric([0.5 0.2 0 0; 0.2 0.4 0 0; 0 0 0.25 0.08; 0 0 0.08 0.2])).L

newick(a, b) = a == b ? "$a:1.0" :
    (h = (a + b) ÷ 2; "(" * newick(a, h) * "," * newick(h + 1, b) * "):0.5")
const TREE = augmented_phy(replace(newick(1, P), r":0\.5$" => "") * ";")
const K_PHY = (S = Matrix(sigma_phy_dense(TREE)); S ./ S[1, 1])
const K_ID = Matrix(1.0I, P, P)

function simulate(seed, K)
    rng = StableRNG(seed)
    U = (cholesky(Symmetric(K)).L * randn(rng, P, 4) * L_GROUP')[SP, :]
    n = P * M
    x, z1, z2 = randn(rng, n), randn(rng, n), randn(rng, n)
    y1 = 0.5 .+ 0.4 .* x .+ U[:, 1] .+ exp.(-0.7 .+ U[:, 3]) .* z1
    y2 = -0.2 .+ 0.3 .* x .+ U[:, 2] .+ exp.(-0.5 .+ U[:, 4]) .* (0.3 .* z1 .+ sqrt(0.91) .* z2)
    return (; y1, y2, x, species = SP)
end

const SPLIT = bf(mu1 = @formula(y1 ~ x + phylo(1 | location | species)),
                 mu2 = @formula(y2 ~ x + phylo(1 | location | species)),
                 sigma1 = @formula(sigma1 ~ 1 + phylo(1 | scale | species)),
                 sigma2 = @formula(sigma2 ~ 1 + phylo(1 | scale | species)),
                 rho12 = @formula(rho12 ~ 1))
const CROSSED = bf(mu1 = @formula(y1 ~ x + phylo(1 | a | species)),
                   mu2 = @formula(y2 ~ x + phylo(1 | b | species)),
                   sigma1 = @formula(sigma1 ~ 1 + phylo(1 | a | species)),
                   sigma2 = @formula(sigma2 ~ 1 + phylo(1 | b | species)),
                   rho12 = @formula(rho12 ~ 1))
const FULL = bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
                mu2 = @formula(y2 ~ x + phylo(1 | species)),
                sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
                sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
                rho12 = @formula(rho12 ~ 1))
const SPLIT_RELMAT = bf(mu1 = @formula(y1 ~ x + relmat(1 | location | species)),
                        mu2 = @formula(y2 ~ x + relmat(1 | location | species)),
                        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | scale | species)),
                        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | scale | species)),
                        rho12 = @formula(rho12 ~ 1))

const TOL = (q4_f_reltol = 1e-12, q4_g_tol = 1e-7, q4_iterations = 550)
const DAT = simulate(19, K_PHY)          # the 17-coordinate Hessian is indefinite at this fit

pins(fit, tags) = last(last(fit.blocks))[DRModels._q4_block_lc_zero(tags)]
const LS = ["location", "location", "scale", "scale"]

# The covariance of the estimated coordinates is the inverse of their own Hessian block, and the
# fixed ones have no variance.
function check_active_covariance(fit, fixed)
    active = setdiff(eachindex(coef(fit)), fixed)
    H = DRModels.hessian(fit)
    V = vcov(fit)
    @test all(iszero, coef(fit)[fixed])
    @test eigmin(Symmetric(H[active, active])) > 0
    @test V[active, active] ≈ inv(Symmetric(H[active, active])) rtol = 1e-4
    @test all(isnan, V[fixed, :]) && all(isnan, V[:, fixed])
    return active
end

@testset "split phylogenetic fit" begin
    fit = @test_logs min_level = Logging.Warn drm(SPLIT, Gaussian(); data = DAT, tree = TREE, TOL...)
    fixed = pins(fit, LS)
    @test length(coef(fit)) == 17 && length(fixed) == 4
    active = check_active_covariance(fit, fixed)
    # The case of the issue: the point is a saddle of the 17-coordinate likelihood.
    @test eigmin(Symmetric(DRModels.hessian(fit))) < 0

    @testset "standard errors and Wald intervals" begin
        se = stderror(fit)
        @test all(isfinite, se[active]) && all(>(0), se[active])
        @test all(isnan, se[fixed])
        ci = confint(fit)
        z = quantile(Normal(), 0.975)
        @test [r.lower for r in ci][active] ≈ (coef(fit) .- z .* se)[active]
        @test [r.upper for r in ci][active] ≈ (coef(fit) .+ z .* se)[active]
        @test all(r -> isnan(r.lower) && isnan(r.upper), ci[fixed])
        tab = coeftable(fit)
        @test tab.cols[2][active] == se[active]
        @test all(c -> all(isnan, c[fixed]), tab.cols[2:6])
    end

    @testset "convergence" begin
        info = convergence_info(fit)
        @test fit.converged
        @test info.converged && info.convergence_status === :converged && is_converged(fit)
        @test info.pd_hessian === true
        @test info.max_gradient <= 1e-3
        report = @test_logs min_level = Logging.Warn check_drm(fit)
        @test report.ok && report.vcov_complete && report.vcov_posdef
        @test report.max_abs_grad < 1e-1          # the score of the fixed entries is above 1
        @test isempty(DRModels.bridge_diagnostics(fit).boundary)
    end

    @testset "a fixed entry is a constant in a derived quantity" begin
        r = last(last(fit.blocks))
        cov12(t) = DRModels.lc_to_Λ(t[r])[1, 2]
        cross(t) = DRModels.lc_to_Λ(t[r])[1, 3]
        J = ForwardDiff.gradient(cov12, coef(fit))[active]
        @test bias_correct(fit, cov12).se ≈ sqrt(J' * vcov(fit)[active, active] * J)
        b = bias_correct(fit, cross)
        @test b.estimate == 0 && b.se == 0        # held at 0, not estimated
    end

    @testset "se = false keeps the status" begin
        off = drm(SPLIT, Gaussian(); data = DAT, tree = TREE, TOL...,
                  control = DRMControl(se = false))
        @test all(isnan, vcov(off))
        @test convergence_status(off) === :converged
    end
end

@testset "log-normal, REML and other tags" begin
    lfit = drm(SPLIT, LogNormal(); data = merge(DAT, (; y1 = exp.(DAT.y1), y2 = exp.(DAT.y2))),
               tree = TREE, TOL...)
    active = setdiff(1:17, pins(lfit, LS))
    @test all(isfinite, vcov(lfit)[active, active])
    @test convergence_status(lfit) === :converged

    rfit = drm(SPLIT, Gaussian(); data = DAT, tree = TREE, method = :REML)
    @test isposdef(Symmetric(vcov(rfit)[active, active]))
    @test all(isnan, vcov(rfit)[pins(rfit, LS), :])
    @test convergence_status(rfit) !== :converged        # no restricted curvature, as before

    cfit = drm(CROSSED, Gaussian(); data = simulate(6, K_PHY), tree = TREE, TOL...)
    check_active_covariance(cfit, pins(cfit, ["a", "b", "a", "b"]))
end

@testset "split relatedness-matrix fit" begin
    fit = drm(SPLIT_RELMAT, Gaussian(); data = simulate(2, K_ID), K = K_ID, TOL...)
    check_active_covariance(fit, pins(fit, LS))
    @test convergence_status(fit) === :converged
end

# Standard errors must scale with the response. With an absolute finite-difference step they were
# about five times too narrow for the mean coefficients at y * 1e4.
@testset "standard errors of a split fit follow the units of y" begin
    scaled(s) = drm(SPLIT, Gaussian(); data = merge(DAT, (; y1 = s .* DAT.y1, y2 = s .* DAT.y2)),
                    tree = TREE, TOL...)
    one = stderror(scaled(1.0))
    for s in (1e-2, 1e3, 1e4, 1e5)
        se = stderror(scaled(s))
        @test se[1:4] ./ s ≈ one[1:4] rtol = 0.01
        @test se[9] / s ≈ one[9] rtol = 0.01          # the mean-mean covariance-factor entry
        @test se[[5, 6, 7, 8, 12, 15, 16, 17]] ≈ one[[5, 6, 7, 8, 12, 15, 16, 17]] rtol = 0.01
    end
    # At y * 1e6 the optimiser stops far below the maximum: no finite standard error.
    @test !any(isfinite, stderror(scaled(1e6)))
end

# A positive definite Hessian at a point far from the maximum is not a covariance either. In these
# units the optimiser stops short, and finite, wrong standard errors were reported.
@testset "no standard error where the optimiser stopped short of the maximum" begin
    function short_fit(seed, s1, s2; method = :ML)
        D = simulate(seed, K_PHY)
        kw = method === :ML ? TOL : (;)
        drm(SPLIT, Gaussian(); data = merge(D, (; y1 = s1 .* D.y1, y2 = s2 .* D.y2)),
            tree = TREE, method = method, kw...)
    end
    for (seed, s1, s2) in ((5, 1e5, 1e5), (5, 1e-3, 1e-3), (2, 1e5, 1e5), (19, 1e4, 1.0),
                           (19, 100.0, 0.01))
        @testset "seed $seed, y times ($s1, $s2)" begin
            @test !any(isfinite, stderror(short_fit(seed, s1, s2)))
        end
    end
    @test !any(isfinite, stderror(short_fit(2, 1e-4, 1e-4; method = :REML)))
    # At a maximum the standard errors stay, under ML and under REML.
    for method in (:ML, :REML)
        fit = short_fit(2, 1.0, 1.0; method = method)
        @test all(isfinite, stderror(fit)[setdiff(1:17, pins(fit, LS))])
    end
end

@testset "a full-block fit keeps all 17 coordinates" begin
    fit = drm(FULL, Gaussian(); data = simulate(10, K_PHY), tree = TREE, TOL...)
    @test isempty(DRModels._q4_block_lc_zero([nothing, nothing, nothing, nothing]))
    @test check_active_covariance(fit, Int[]) == 1:17
    @test all(isfinite, vcov(fit)) && all(isfinite, stderror(fit))
    @test convergence_status(fit) === :converged
end

end # module
