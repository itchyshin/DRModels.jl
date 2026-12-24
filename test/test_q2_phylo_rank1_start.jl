# Regression: Gaussian bivariate phylo(1 | p | species) on mu1 and mu2 (q = 2), scorecard
# fixture phylo_t2b (60-tip tree, 240 rows; row bx_biv_phylo_q2_s2 of the parity scorecard).
# The q2 likelihood is multimodal here. The default start Lambda0 = [0.25 0.02; 0.02 0.25]
# lands in an interior local optimum, ML logLik -520.7544319932, while drmTMB reaches the
# boundary optimum (phylo correlation 0.999999), logLik -519.625841195884. The route now also
# fits from a rank-1 start (Cholesky L22 near zero) and keeps that fit only if its objective
# is strictly higher. Under REML the default start already wins, so the REML fit is unchanged.
using DRModels, Test, DelimitedFiles, Random

function _q2r1_data()
    dir = joinpath(@__DIR__, "fixtures", "q2_phylo_rank1")
    m, h = readdlm(joinpath(dir, "data.csv"), ',', Any; header = true)
    c = Dict(String(h[j]) => m[:, j] for j in eachindex(vec(h)))
    d = (; species = String.(c["species"]), x = Float64.(c["x"]),
         y = Float64.(c["y"]), y2 = Float64.(c["y2"]))
    tree = strip(read(joinpath(dir, "tree.nwk"), String))
    return d, tree
end

@testset "Gaussian q2 phylo: rank-1 second start reaches the boundary optimum" begin
    d, tree = _q2r1_data()
    f = bf(mu1 = @formula(y ~ x + phylo(1 | p | species)),
           mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))
    fit = drm(f, Gaussian(); data = d, tree = tree)
    # drmTMB (parity scorecard, R tsv of bx_biv_phylo_q2_s2): logLik and mean coefficients.
    # atol is 1e-5 because the optimiser stops up to about 1.5e-6 short here, by an amount that
    # depends on rounding: with y shifted by 1e-11, about 1 fit in 25 missed 1e-6, with or without
    # the closed-form logdet P. The interior optimum this test guards against is 1.13 lower.
    @test isapprox(loglikelihood(fit), -519.625841195884; atol = 1e-5)
    ref = [-0.273896075224645, 0.571012463042564, -0.245448166439189, -0.306468229216721,
           -0.117629592674929, -0.62454511816188]
    se = [0.959639669929383, 0.0572009087681411, 0.047139558972286, 0.0333201472800105,
          0.0505399065368734, 0.0456619848058658]
    @test maximum(abs.(fit.theta[1:6] .- ref) ./ se) < 1e-3
    # REML: the second start is not better, so the default-start fit is kept (value on main).
    fr = drm(f, Gaussian(); data = d, tree = tree, method = :REML)
    @test isapprox(loglikelihood(fr), -524.4687675097103; atol = 1e-6)
end

@testset "Gaussian q2 phylo: BFGS polish reaches gradient tolerance at rank-1 boundary" begin
    d, tree = _q2r1_data()
    f = bf(mu1 = @formula(y ~ x + phylo(1 | p | species)),
           mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))
    fit = drm(f, Gaussian(); data = d, tree = tree)
    θ = coef(fit)
    h = 1e-6
    g = [(fit.nll(let t = copy(θ); t[k] += h; t end) -
          fit.nll(let t = copy(θ); t[k] -= h; t end)) / (2h) for k in eachindex(θ)]
    @test maximum(abs, g) / length(d.y) < 1e-6
    ref = [-0.273896075224645, 0.571012463042564, -0.245448166439189, -0.306468229216721,
           -0.117629592674929, -0.62454511816188]
    @test maximum(abs.(θ[1:6] .- ref) ./ max.(abs.(ref), 1e-6)) < 1e-4
    # Final log-likelihood matches direct Cholesky evaluation (lc_to_chol, not Λ = L*L')
    @test isapprox(loglikelihood(fit), -fit.nll(θ); atol = 1e-12)
    # REML path also stays converged within the requested iteration budget
    fr = drm(f, Gaussian(); data = d, tree = tree, method = :REML)
    @test fr.converged
    @test isapprox(loglikelihood(fr), -524.4687675097103; atol = 1e-6)
end

# The REML half of the BFGS polish. On this noisy copy of the fixture, L-BFGS alone halts
# on `f_reltol` at -614.8056055939; the polish reaches -614.8056055648.
@testset "Gaussian q2 phylo: REML BFGS polish improves on the early f_reltol stop" begin
    d0, tree = _q2r1_data()
    rng = Xoshiro(1)
    y = d0.y .+ 0.5 .* randn(rng, length(d0.y))
    y2 = d0.y2 .+ 0.5 .* randn(rng, length(d0.y))
    d = (; d0.species, d0.x, y, y2)
    f = bf(mu1 = @formula(y ~ x + phylo(1 | p | species)),
           mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))
    fr = drm(f, Gaussian(); data = d, tree = tree, method = :REML)
    @test fr.converged
    # The optimum is at a boundary: the last Cholesky entry drifts to -Inf (log scale) while the
    # likelihood hardly moves, so where the fit stops depends on the processor. On Julia 1.10.14
    # OPENBLAS_CORETYPE HASWELL and ZEN stop at -614.8056059563, SKYLAKEX at -614.8056054416.
    @test isapprox(loglikelihood(fr), -614.8056055648; atol = 1e-6)
    # The strict bound, which fails without the polish, holds on 1.13.5 on all three.
    VERSION >= v"1.12" && @test loglikelihood(fr) > -614.80560558
end
