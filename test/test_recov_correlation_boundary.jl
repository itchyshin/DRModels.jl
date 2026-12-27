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

# A hand-built stationary SD-regression fit with one `g:atanh_rho` coordinate, which `vc` refuses. The cut-off
# applies to the correlation in the likelihood, `_Q2_RHO_BOUND * tanh(theta)`.
function _recov_fit(theta_rho; converged = true)
    theta = [0.1, 0.2, -0.5, 0.3, -0.7, theta_rho]
    fit = DRModels.DrmFit(DRModels.Poisson(), [:mu => 1:2, :sd_intercept => 3:4, :sd_slope => 5:5, :recov => 6:6],
        [:mu => ["(Intercept)", "x"], :sd_intercept => ["(Intercept)", "z"], :sd_slope => ["(Intercept)"],
         :recov => ["g:atanh_rho"]], theta, [i == j ? 0.01 : 0.0 for i in 1:6, j in 1:6], -10.0, 10, converged,
        Dict(:mu => fill(1.0, 10)), Dict(:mu => Float64.(0:9)), Dict{Symbol,Vector{Float64}}())
    return DRModels._withnll(fit, t -> 10.0 + sum(abs2, t .- theta) / 2, (g, t) -> (g .= t .- theta))
end

@testset "recov correlation: both sides of the 0.98 cut-off" begin
    at(rho) = atanh(rho / DRModels._Q2_RHO_BOUND)
    for s in (-1, 1)
        inside = _recov_fit(s * at(0.9799))
        @test convergence_status(inside) === :converged
        @test isempty(DRModels._twin_boundary_params(inside))
        outside = _recov_fit(s * at(0.9801))
        @test convergence_status(outside) === :boundary
        @test DRModels._twin_boundary_params(outside) == [("recov:g:atanh_rho", :rho)]
        # An optimiser that did not converge stays :not_converged, whatever the correlation.
        @test convergence_status(_recov_fit(s * at(0.9801); converged = false)) === :not_converged
    end
    # tanh(theta) just above 0.98 with the bounded correlation just below it: not flagged.
    @test convergence_status(_recov_fit(atanh(0.9800005))) === :converged
end

@testset "NB2 spatial q2 sd-z (PR #1511 cell), se = true: status with the recov coordinate" begin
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
    # Whether the optimiser converges on this cell differs by platform (macOS yes, Linux no).
    @test convergence_status(fit) === (fit.converged ? :boundary : :not_converged)
    @test ("recov:g:atanh_rho", :rho) in DRModels._twin_boundary_params(fit)
end
