using DRModels, Test, LinearAlgebra, DelimitedFiles

# drmTMB issue 2025, Julia side: the Gaussian fit with a random intercept in `sigma`
# (`re_gaussian_sigma_re` of the parity scorecard) against drmTMB 0.9.0 with TMB.
# Both engines report positive-definite outer curvature and the same estimates and
# log-likelihood. Reference values: fixtures/drmtmb_2025_sigma_re/r_reference_output.txt,
# written by r_reference.R in that directory. Both engines hold the coordinates
# (mu coefficients, log sigma intercept, log SD of the sigma random intercept).
@testset "drmTMB#2025 Gaussian sigma ~ 1 + (1 | g): outer curvature and logLik" begin
    raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "drmtmb_2025_sigma_re", "main_y_x_z_f_g.csv"),
                     ','; header = true)
    d = (y = Float64.(raw[:, 1]), x = Float64.(raw[:, 2]), z = Float64.(raw[:, 3]),
         f = String.(raw[:, 4]), g = String.(raw[:, 5]))
    fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data = d,
              marginal = :Laplace)

    r_par = [0.616523530854, 0.42923890262, 0.294368007438, 0.00497863730608, -2.72246888193]
    r_loglik = -428.166550525865
    r_se = [0.08300387109, 0.05772828655, 0.1172056643, 0.04457915766, 1.878150886]
    r_eig = [0.2834217004, 57.78669876, 311.1533427, 370.7037091, 534.8647038]
    r_pd_hessian = true

    @test fit.coefnames == [:mu => ["(Intercept)", "x", "f: b"], :sigma => ["(Intercept)"],
                            :resd => ["g_logsigma"]]
    @test estimation_method(fit) === :ML
    @test fit.theta ≈ r_par atol = 1e-8
    @test loglik(fit) ≈ r_loglik atol = 1e-9
    V = vcov(fit)
    @test all(isfinite, V)
    @test isposdef(Symmetric(V)) == r_pd_hessian
    @test convergence_status(fit) === :converged            # drmTMB: "converged"
    @test stderror(fit) ≈ r_se rtol = 1e-5
    # The outer Hessian itself, not only its sign: eigenvalues of the inverse covariance.
    @test eigvals(Symmetric(inv(V))) ≈ r_eig rtol = 1e-5
end
