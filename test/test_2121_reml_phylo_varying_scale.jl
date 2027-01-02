# #2121: Gaussian REML with a phylogenetic mean intercept and a varying residual scale.
#
#   bf(y ~ x + phylo(1 | g, tree = tree), sigma ~ z),  Gaussian(),  method = :REML
#
# drmTMB (pinned 99bb72f65) fits this with `REML = TRUE`. `drm` used to refuse it at fit
# admission (constant-scale REML and the ML varying-scale fit were already served). The fit is the
# dense location-scale assembly V = diag(sigma_i^2) + sd_phylo^2 Z C Z' with the exact
# Patterson-Thompson restriction  0.5 logdet(X'V^-1 X) - 0.5 p log(2 pi)  on the full parameter
# vector, so the mean coefficients are integrated out as in drmTMB, and the Hessian of that
# restricted objective is the joint covariance (the #1091 convention).
#
# Fixture: the 96-row, 12-group data set and tree from #2121, written out below exactly.
#
# Two kinds of evidence:
#   * an independent dense reference, built here from the tree (no DRModels internals): the
#     restricted and the ordinary log-likelihood, the optimum (zero gradient, local minimum), and
#     the covariance (inverse Hessian of the restricted objective);
#   * drmTMB's own numbers, read from test/fixtures/reml_phylo_varying_scale_2121/ref.toml, which
#     test/parity/gen_2121_reml_phylo_varying_scale.R writes from native drmTMB. If that file has
#     not been generated yet the drmTMB block is reported as broken (`@test_broken`) rather than
#     skipped silently.
using DRModels
using Test, TOML, LinearAlgebra, ForwardDiff, StatsAPI

# ---------------------------------------------------------------------------------------------
# The #2121 fixture
# ---------------------------------------------------------------------------------------------
const T2121_NEWICK = "(((g1:.5,g2:.5):.5,(g3:.5,g4:.5):.5):1,((g5:.5,g6:.5):.5,(g7:.5,g8:.5):.5):1,((g9:.5,g10:.5):.5,(g11:.5,g12:.5):.5):1);"

function t2121_data()
    i = collect(1:96)
    j = repeat(1:12, inner = 8)
    x = sin.(0.47 .* i)
    z = cos.(0.31 .* i)
    y = 0.2 .+ 0.35 .* x .+ 0.54 .* cos.(1.2 .* j) .+
        exp.(0.27 .* z) .* (0.21 .* cos.(1.87 .* i) .+ 0.20 .* sin.(0.72 .* i))
    return (y = y, x = x, z = z, g = ["g$(k)" for k in j]), j
end

# Tip correlation of the tree, from its structure: every tip is 2 from the root
# (0.5 tip edge + 0.5 pair edge + 1 clade edge). Tips 2k-1, 2k are a pair (shared path 1.5, so
# correlation 0.75); tips 4k-3..4k are a clade (shared path 1, correlation 0.5); different clades
# share nothing (the root is a three-way split).
function t2121_tip_correlation()
    C = zeros(12, 12)
    for a in 1:12, b in 1:12
        C[a, b] = a == b ? 1.0 :
                  cld(a, 2) == cld(b, 2) ? 0.75 :
                  cld(a, 4) == cld(b, 4) ? 0.5 : 0.0
    end
    return C
end

# Dense negative log-likelihood, theta = [beta_mu; beta_sigma; log sd_phylo].
# ML: 0.5 (n log 2pi + logdet V + r' V^-1 r). REML adds 0.5 logdet(X' V^-1 X) - 0.5 p log 2pi.
function t2121_dense(θ, y, X, Xs, Z, C; reml::Bool)
    p, q = size(X, 2), size(Xs, 2)
    β = θ[1:p]; γ = θ[(p + 1):(p + q)]; sd = exp(θ[p + q + 1])
    V = Matrix(Diagonal(exp.(2 .* (Xs * γ)))) .+ sd^2 .* (Z * C * Z')
    F = cholesky(Symmetric(V))
    r = y .- X * β
    ml = 0.5 * (length(y) * log(2π) + logdet(F) + dot(r, F \ r))
    reml || return ml
    return ml + 0.5 * logdet(Symmetric(X' * (F \ X))) - 0.5 * p * log(2π)
end

t2121_relcov(A, B) = maximum(abs.(A .- B) ./ sqrt.(abs.(diag(B)) * abs.(diag(B))'))

const T2121_FORMULA = bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ z))
const T2121_REF = joinpath(@__DIR__, "fixtures", "reml_phylo_varying_scale_2121", "ref.toml")

@testset "#2121 Gaussian REML: phylo(1 | g) mean intercept, sigma ~ z" begin
    data, j = t2121_data()
    y = data.y
    X = hcat(ones(96), data.x)
    Xs = hcat(ones(96), data.z)
    Z = zeros(96, 12); for r in 1:96; Z[r, j[r]] = 1.0; end
    C = t2121_tip_correlation()
    dense(θ; reml) = t2121_dense(θ, y, X, Xs, Z, C; reml)

    fit_reml = drm(T2121_FORMULA, Gaussian(); data = data, tree = T2121_NEWICK, method = :REML)
    fit_ml = drm(T2121_FORMULA, Gaussian(); data = data, tree = T2121_NEWICK)

    @testset "REML: admitted, converged, the exact restricted likelihood" begin
        @test estimation_method(fit_reml) === :REML
        @test is_converged(fit_reml)
        @test convergence_status(fit_reml) === :converged
        @test nobs(fit_reml) == 96
        θ̂ = fit_reml.theta
        @test length(θ̂) == 5            # beta_mu (2), beta_sigma (2), log sd_phylo
        @test all(isfinite, θ̂)

        # the reported log-likelihood is the restricted one, and equals the dense reference
        @test loglik(fit_reml) == reml_loglik(fit_reml)
        @test loglik(fit_reml) ≈ -dense(θ̂; reml = true) atol = 1e-8
        # the ordinary likelihood at the same point is kept alongside, and is a different number
        @test ml_loglik(fit_reml) ≈ -dense(θ̂; reml = false) atol = 1e-8
        @test abs(reml_loglik(fit_reml) - ml_loglik(fit_reml)) > 1e-3
        # the objective stored on the fit is the restricted one
        @test fit_reml.nll(θ̂) ≈ -loglik(fit_reml) rtol = 1e-10
        @test fit_reml.nll.objective(θ̂) ≈ -loglik(fit_reml) rtol = 1e-10
    end

    @testset "REML: the fit is an optimum of the dense restricted objective" begin
        θ̂ = fit_reml.theta
        g = ForwardDiff.gradient(t -> dense(t; reml = true), θ̂)
        @test maximum(abs.(g)) < 1e-4
        H = ForwardDiff.hessian(t -> dense(t; reml = true), θ̂)
        @test isposdef(Symmetric((H .+ H') ./ 2))
        f0 = dense(θ̂; reml = true)
        for k in 1:5, s in (-0.05, 0.05)
            δ = zeros(5); δ[k] = s
            @test dense(θ̂ .+ δ; reml = true) > f0
        end
        # beta_mu is the GLS solution for the fitted variances: the restricted objective in beta is
        # minimised there, so the fitted means solve the generalised normal equations
        p = 2
        γ = θ̂[3:4]; sd = exp(θ̂[5])
        V = Matrix(Diagonal(exp.(2 .* (Xs * γ)))) .+ sd^2 .* (Z * C * Z')
        βgls = (X' * (V \ X)) \ (X' * (V \ y))
        @test θ̂[1:p] ≈ βgls rtol = 1e-6
    end

    @testset "REML: covariance and standard errors" begin
        θ̂ = fit_reml.theta
        V = vcov(fit_reml)
        @test size(V) == (5, 5)
        @test all(isfinite, V)
        @test V ≈ V' rtol = 1e-8
        @test isposdef(Symmetric((V .+ V') ./ 2))
        se = stderror(fit_reml)
        @test all(isfinite, se) && all(se .> 0)
        @test se ≈ sqrt.(diag(V))

        # the joint covariance: inverse Hessian of the full restricted objective R(beta, v)
        H = ForwardDiff.hessian(t -> dense(t; reml = true), θ̂)
        Vfull = inv(Symmetric((H .+ H') ./ 2))
        @test t2121_relcov(V, Vfull) < 1e-5
        # ... which is more than the conditional GLS covariance (variance parameters held fixed)
        γ = θ̂[3:4]; sd = exp(θ̂[5])
        Vm = Matrix(Diagonal(exp.(2 .* (Xs * γ)))) .+ sd^2 .* (Z * C * Z')
        Ainv = inv(Symmetric(X' * (Vm \ X)))
        @test all(se[1:2] .>= sqrt.(diag(Ainv)) .* (1 - 1e-8))
        @test any(se[1:2] .> sqrt.(diag(Ainv)) .* (1 + 1e-6))

        # every public route reads the same matrix
        @test stderror(fit_reml) == se
        ct = coeftable(fit_reml)
        @test ct.cols[2] ≈ se
    end

    @testset "ML: unchanged, still the dense ML optimum" begin
        @test estimation_method(fit_ml) === :ML
        @test is_converged(fit_ml)
        θ̂ = fit_ml.theta
        @test length(θ̂) == 5
        @test loglik(fit_ml) ≈ -dense(θ̂; reml = false) atol = 1e-8
        g = ForwardDiff.gradient(t -> dense(t; reml = false), θ̂)
        @test maximum(abs.(g)) < 1e-4
        H = ForwardDiff.hessian(t -> dense(t; reml = false), θ̂)
        @test t2121_relcov(vcov(fit_ml), inv(Symmetric((H .+ H') ./ 2))) < 1e-5
        # REML and ML are different fits of the same model, not one relabelled
        @test fit_reml.theta != fit_ml.theta
        @test loglik(fit_reml) != loglik(fit_ml)
    end

    @testset "constant-scale REML: unchanged" begin
        fc = drm(bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ 1)), Gaussian();
                 data = data, tree = T2121_NEWICK, method = :REML)
        @test estimation_method(fc) === :REML
        @test is_converged(fc)
        θc = fc.theta                      # beta_mu (2), log sigma, log sd_phylo
        @test length(θc) == 4
        dense_c(t) = t2121_dense([t[1:2]; t[3]; 0.0; t[4]], y, X, hcat(ones(96), zeros(96)), Z, C; reml = true)
        @test loglik(fc) ≈ -dense_c(θc) atol = 1e-8
    end

    @testset "neighbouring shapes under REML" begin
        # relmat(1 | id) with sigma ~ z is admitted under REML via AI-REML (#2065),
        # while algorithm = :em still has no varying-scale REML objective and refuses.
        Kid = Matrix{Float64}(I, 12, 12)
        d_rel = (y = y, x = data.x, z = data.z, id = j)
        frel = drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ z)),
                   Gaussian(); data = d_rel, K = Kid, method = :REML)
        @test estimation_method(frel) === :REML && is_converged(frel) && isfinite(reml_loglik(frel))
        @test_throws ArgumentError drm(T2121_FORMULA, Gaussian(); data = data, tree = T2121_NEWICK,
                                       method = :REML, algorithm = :em)
    end

    @testset "drmTMB 99bb72f65: REML and ML" begin
        if !isfile(T2121_REF)
            # Native drmTMB numbers have not been generated. Say so, loudly, instead of passing.
            @info "#2121: $(relpath(T2121_REF, @__DIR__)) is missing; run " *
                  "`Rscript --vanilla test/parity/gen_2121_reml_phylo_varying_scale.R` from the repo root."
            @test_broken isfile(T2121_REF)
        else
            ref = TOML.parsefile(T2121_REF)
            for (key, fit, tol) in (("reml", fit_reml, 1e-3), ("ml", fit_ml, 1e-3))
                @testset "$key" begin
                    r = ref[key]
                    θ̂ = fit.theta; V = vcov(fit)
                    @test loglik(fit) ≈ r["loglik"] atol = 1e-5
                    @test θ̂[1:2] ≈ r["mu"] atol = 1e-5
                    @test θ̂[3:5] ≈ r["par"] atol = 1e-3
                    # drmTMB's vcov: (mu, sigma) coefficients; par_se: sigma coefficients, log sd_phylo
                    Vtmb = reshape(Float64.(r["vcov"]), 4, 4)
                    @test t2121_relcov(V[1:4, 1:4], Vtmb) < tol
                    @test sqrt(V[5, 5]) ≈ r["par_se"][3] rtol = tol
                end
            end
        end
    end
end
