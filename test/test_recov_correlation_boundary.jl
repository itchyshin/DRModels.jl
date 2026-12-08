# A `:recov` correlation coordinate (`g:atanh_rho`, rho = tanh(theta) up to _Q2_RHO_BOUND) with
# |rho| above 0.98 is a boundary fit, as for every other correlation (drmTMB `rho_boundary`,
# R/check.R). Before this rule such a fit read `:converged` (or `:degenerate`) because `vc` refuses
# SD-regression fits and the `:recov` coordinate was never inspected.
using DRModels, Test, Random, DelimitedFiles
import Distributions

@testset "recov correlation at +-1: synthetic Poisson (1 + x | g), Laplace" begin
    rng = MersenneTwister(20261129)
    G, n = 80, 15
    g = repeat(["g$i" for i in 1:G], inner = n); x = randn(rng, G * n)
    u = repeat(randn(rng, G), inner = n)             # slope RE = 0.8 * intercept RE: rho = 1
    y = Float64[rand(rng, Distributions.Poisson(exp(0.3 + 0.2 * x[i] + u[i] * (1 + 0.8 * x[i])))) for i in 1:G * n]
    fit = drm(bf(@formula(y ~ x + (1 + x | g))), DRModels.Poisson();
              data = (; y, x, g), marginal = :Laplace)
    @test fit.coefnames[end] == (:recov => ["g:atanh_rho"])
    @test abs(tanh(fit.theta[end])) > 0.98
    @test convergence_status(fit) === :boundary
    @test !is_converged(fit)
    bp = DRModels._twin_boundary_params(fit)
    @test bp == [("recov:g:atanh_rho", :rho)]
end

@testset "recov correlation just inside the cut-off is not flagged" begin
    mk(th) = (fit = (; blocks = [:recov => 1:1], coefnames = [:recov => ["g:atanh_rho"]], theta = [th]);
              DRModels._twin_recov_correlations(fit))
    @test abs(last(only(mk(atanh(0.97))))) < 0.98
    @test abs(last(only(mk(atanh(0.99))))) > 0.98
    @test abs(last(only(mk(-atanh(0.99))))) > 0.98
end

@testset "NB2 spatial q2 sd-z (PR #1511 cell), se = true: :boundary with the recov coordinate" begin
    dir = joinpath(@__DIR__, "fixtures")
    m = DelimitedFiles.readdlm(joinpath(dir, "gamma_sdz", "coords.csv"), ',', Any; skipstart = 1)
    C = Dict(String(m[i, 1]) => [Float64(m[i, 2]), Float64(m[i, 3])] for i in 1:size(m, 1))
    m, h = DelimitedFiles.readdlm(joinpath(dir, "spatial_parity", "data_nb2_spatial.csv"), ',', Any; header = true)
    h = String.(vec(h)); col(nm) = m[:, findfirst(==(nm), h)]
    d = (; y = Float64.(col("y")), x1 = Float64.(col("x1")), x2 = Float64.(col("x2")),
         x3 = Float64.(col("x3")), z = Float64.(col("z")), g = String.(col("g")))
    f = bf(@formula(y ~ x1 + x2 + x3 + spatial(1 + x1 | p | g)), @formula(sigma ~ 1),
           @formula(sd(g, spatial, coef(intercept)) ~ z), @formula(sd(g, spatial, coef(x1)) ~ z))
    fit = drm(f, NegBinomial2(); data = d, coords = C)
    @test convergence_status(fit) === :boundary
    @test ("recov:g:atanh_rho", :rho) in DRModels._twin_boundary_params(fit)
end
