# #1091 (D-336): REML standard errors of the mean coefficients on the Gaussian
# phylogenetic-mean route are the JOINT ones.
#
#   bf(y ~ x + phylo(1 | species), sigma ~ 1),  Gaussian(),  method = :REML
#
# The route profiles the mean coefficients b out by GLS and optimises the restricted
# objective over v = (log sigma, log sd_phylo). With A = X'V^-1 X:
#
#   R(b, v)  = nll_ML(b, v) + 0.5 logdet A(v) - 0.5 p log(2 pi)      (the full objective)
#   R_bb     = A,     R_bv = d2 nll_ML / db dv     (the log-determinant is free of b)
#   bhat(v)  = argmin_b R(b, v) = GLS,   G = d bhat / dv = -A^-1 R_bv
#   f(v)     = R(bhat(v), v)    (the restricted objective),   f'' = R_vv - R_vb A^-1 R_bv
#
# so, by block inversion of the Hessian of R, with Vvv = (f'')^-1:
#
#   Var(bhat) = A^-1 + G Vvv G',   Cov(bhat, vhat) = G Vvv,   Var(vhat) = Vvv.
#
# This is what drmTMB's `sdreport` gives for `beta_mu` under REML (a TMB random effect
# there). DRModels used to report A^-1 alone, which holds the variance parameters fixed.
#
# Fixtures: test/fixtures/reml_joint_se_1091/<case>/, written by
# test/parity/gen_1091_reml_joint_se.R from native drmTMB.
using DRModels
using Test, TOML, LinearAlgebra, ForwardDiff, StatsAPI
using Distributions: Normal, quantile   # not the whole package: its `Binomial` would clash in later files

const R1091_DIR = joinpath(@__DIR__, "fixtures", "reml_joint_se_1091")

function r1091_case(case)
    lines = readlines(joinpath(R1091_DIR, case, "data.csv"))
    hdr = [Symbol(strip(c, '"')) for c in split(lines[1], ',')]
    col(j) = String[strip(split(l, ',')[j], '"') for l in lines[2:end]]
    num(c) = any(==("NA"), c) ?
        Union{Missing,Float64}[v == "NA" ? missing : parse(Float64, v) for v in c] :
        [parse(Float64, v) for v in c]
    data = (; (h => (h === :species ? col(j) : num(col(j))) for (j, h) in enumerate(hdr))...)
    newick = read(joinpath(R1091_DIR, case, "tree.newick"), String)
    return data, newick, TOML.parsefile(joinpath(R1091_DIR, case, "ref.toml"))
end

r1091_formula(data) = haskey(data, :z) ?
    bf(@formula(y ~ x + z + phylo(1 | species)), @formula(sigma ~ 1)) :
    bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1))

# Dense pieces on the observed rows: design, response, tip correlation of those rows.
function r1091_dense(data, newick)
    obs = findall(!ismissing, data.y)
    y = Float64[data.y[i] for i in obs]
    X = haskey(data, :z) ? hcat(ones(length(obs)), data.x[obs], data.z[obs]) :
                           hcat(ones(length(obs)), data.x[obs])
    phy, scale = DRModels._phylo_mean_correlation_tree(DRModels._bridge_tree(newick))
    @assert scale === :correlation
    leaf = DRModels._phylo_mean_leaf_index(phy, data.species[obs])
    C = sigma_phy_dense(phy; σ²_phy = 1.0)[leaf, leaf]
    return y, X, C
end

# The full restricted objective R(b, v), theta = [b; log sigma; log sd_phylo].
function r1091_full(θ, y, X, C)
    p = size(X, 2)
    V = exp(2 * θ[p + 1]) * I + exp(2 * θ[p + 2]) * C
    F = cholesky(Symmetric(V))
    r = y - X * θ[1:p]
    ml = 0.5 * (length(y) * log(2π) + logdet(F) + dot(r, F \ r))
    return ml + 0.5 * logdet(Symmetric(X' * (F \ X))) - 0.5 * p * log(2π)
end

# The restricted objective of v alone, the GLS solution, and its Jacobian.
function r1091_gls(v, y, X, C)
    F = cholesky(Symmetric(exp(2 * v[1]) * I + exp(2 * v[2]) * C))
    return (X' * (F \ X)) \ (X' * (F \ y))
end
r1091_profiled(v, y, X, C) = r1091_full(vcat(r1091_gls(v, y, X, C), v), y, X, C)

relcov(A, B) = maximum(abs.(A .- B) ./ sqrt.(diag(B) * diag(B)'))

# `tol`: DRModels' covariance against drmTMB's and against the dense reference. The variance
# block comes from the exact gradient of the restricted objective. On carnivora (a taxonomic
# tree with near-zero branches) that agrees to about 2e-5, the other cases to 1e-6. Second
# differences of the objective were 0.6% to 1.8% off on carnivora, depending on the machine,
# so its limit of 1e-3 fails if they come back.
const R1091_CASES = [("rep3", 1e-4), ("single2x", 1e-4), ("unbalanced", 5e-4),
                     ("missing", 1e-4), ("carnivora", 1e-3)]

@testset "#1091 REML phylo-mean: joint mean-coefficient SEs" begin
    for (case, tol) in R1091_CASES
        @testset "$case" begin
            data, newick, ref = r1091_case(case)
            fit = drm(r1091_formula(data), Gaussian(); data = data,
                      tree = DRModels._bridge_tree(newick), method = :REML)
            pμ = length(ref["mu"]); k = pμ + 1; nθ = pμ + 2
            Vtmb = reshape(Float64.(ref["vcov"]), k, k)        # (mean; log sigma) from drmTMB
            V = vcov(fit)

            # same fit as drmTMB
            @test is_converged(fit)
            @test estimation_method(fit) === :REML
            @test nobs(fit) == ref["nobs"]
            @test loglik(fit) ≈ ref["loglik"] atol = 1e-6
            @test fit.theta[1:pμ] ≈ ref["mu"] atol = 1e-5
            @test fit.theta[(pμ + 1):nθ] ≈ ref["par"] atol = 1e-3

            # (1) drmTMB: mean block, the mean-by-log-sigma cross block and log sigma;
            #     then the log sd_phylo SE
            @test relcov(V[1:k, 1:k], Vtmb) < tol
            @test sqrt(V[nθ, nθ]) ≈ ref["par_se"][2] rtol = tol

            # (2) the dense reference: the inverse Hessian of the FULL restricted objective
            #     R(b, v) at the fitted point, by automatic differentiation
            y, X, C = r1091_dense(data, newick)
            θ̂ = fit.theta
            @test r1091_full(θ̂, y, X, C) ≈ -loglik(fit) atol = 1e-6
            H = ForwardDiff.hessian(t -> r1091_full(t, y, X, C), θ̂)
            Vfull = inv(Symmetric((H .+ H') ./ 2))
            @test relcov(V, Vfull) < tol
            # ... which drmTMB's numbers match closely on every case, carnivora included
            @test relcov(Vfull[1:k, 1:k], Vtmb) < 1e-4

            # (3) the derivation: that inverse is A^-1 + G Vvv G' (and G Vvv, Vvv)
            v̂ = θ̂[(pμ + 1):nθ]
            Fv = cholesky(Symmetric(exp(2 * v̂[1]) * I + exp(2 * v̂[2]) * C))
            Ainv = inv(Symmetric(X' * (Fv \ X)))
            G = ForwardDiff.jacobian(v -> r1091_gls(v, y, X, C), v̂)
            Hv = ForwardDiff.hessian(v -> r1091_profiled(v, y, X, C), v̂)
            Vvv = inv(Symmetric((Hv .+ Hv') ./ 2))
            @test Vfull[1:pμ, 1:pμ] ≈ Ainv .+ G * Vvv * G' rtol = 1e-6
            @test Vfull[1:pμ, (pμ + 1):nθ] ≈ G * Vvv rtol = 1e-5 atol = 1e-10
            @test Vfull[(pμ + 1):nθ, (pμ + 1):nθ] ≈ Vvv rtol = 1e-6

            # (4) not the conditional GLS SEs: those are never larger, and smaller here
            se = sqrt.(diag(V)); se_gls = sqrt.(diag(Ainv))
            @test all(se[1:pμ] .>= se_gls .* (1 - 1e-8))
            @test any(se[1:pμ] .> se_gls .* 1.0001)
            # the reported mean SEs match the dense joint ones much more closely than the
            # conditional ones do (a base that reports GLS SEs fails this on every case)
            se_joint = sqrt.(diag(Vfull))[1:pμ]
            @test maximum(abs.(se[1:pμ] ./ se_joint .- 1)) <
                  0.2 * maximum(abs.(se_gls ./ se_joint .- 1))

            # (5) every public route reads the same covariance
            @test stderror(fit) == se
            z = quantile(Normal(), 0.975)
            ci = confint(fit)
            @test length(ci) == nθ
            @test [r.lower for r in ci] ≈ θ̂ .- z .* se
            @test [r.upper for r in ci] ≈ θ̂ .+ z .* se
            ct = coeftable(fit)
            @test ct.cols[2] ≈ se
            @test ct.cols[5] ≈ θ̂ .- z .* se
            bridged = drm_bridge(; formula = haskey(data, :z) ?
                                     "y ~ x + z + phylo(1 | species); sigma ~ 1" :
                                     "y ~ x + phylo(1 | species); sigma ~ 1",
                                 family = "gaussian", data = data, tree = newick,
                                 options = Dict(:method => "REML"))
            @test bridged["estim_method"] == "REML"
            @test bridged["vcov"] ≈ V rtol = 1e-8
            @test relcov(bridged["vcov"][1:k, 1:k], Vtmb) < tol
        end
    end
end

@testset "#1091 REML phylo-mean: missing responses are the observed-row fit" begin
    data, newick, _ = r1091_case("missing")
    tree = DRModels._bridge_tree(newick)
    obs = findall(!ismissing, data.y)
    @test length(obs) < length(data.y)
    dropped = (species = data.species[obs], x = data.x[obs], y = Float64[data.y[i] for i in obs])
    f = r1091_formula(data)
    fit_na = drm(f, Gaussian(); data = data, tree = tree, method = :REML)
    fit_drop = drm(f, Gaussian(); data = dropped, tree = tree, method = :REML)
    @test fit_na.theta ≈ fit_drop.theta rtol = 1e-8
    @test vcov(fit_na) ≈ vcov(fit_drop) rtol = 1e-6
end

@testset "#1091 REML phylo-mean: weights and EM are still refused" begin
    # No restricted objective exists for these. A sigma predictor fits (test_aireml_general.jl).
    data, newick, _ = r1091_case("rep3")
    tree = DRModels._bridge_tree(newick)
    n = length(data.y)
    @test_throws ArgumentError drm(r1091_formula(data), Gaussian(); data = data, tree = tree,
                                   method = :REML, weights = fill(2.0, n))
    fx = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ x)),
             Gaussian(); data = data, tree = tree, method = :REML)
    @test estimation_method(fx) === :REML && isfinite(reml_loglik(fx))
    @test_throws ArgumentError drm(r1091_formula(data), Gaussian(); data = data, tree = tree,
                                   method = :REML, algorithm = :em)
end
