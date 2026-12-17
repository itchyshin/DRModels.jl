using DRModels, Test, LinearAlgebra
import DelimitedFiles

# Standard errors of the location-only Gaussian phylo-mean route (ML), reached by
# Gaussian() and by LogNormal() through the log-response delegation, against R/drmTMB
# (scorecard row ph_lognormal, DRModels.jl#1689). Data: test/data/
# lognormal_phylo_se_r_parity (the scorecard's simulated phylo table, 120 rows).
# R reference (R 4.6.1, drmTMB 0.9.0, Totoro, 6 Dec 2026):
#   drmTMB(bf(yln ~ x + phylo(1 | species, tree = tree), sigma ~ 1), family = lognormal(), data = d)
#   drmTMB(bf(y   ~ x + phylo(1 | species, tree = tree), sigma ~ 1), family = gaussian(),  data = d)
# The old value-based finite-difference Hessian of the profiled variance block
# (h = _fd_hessian_step(n)) put the LogNormal phylo-SD SE 7.0e-4 (relative) from R;
# central differences of the exact profile gradient match to ~1e-7.
function _lognormal_phylo_se_parity_data()
    dir = joinpath(@__DIR__, "data", "lognormal_phylo_se_r_parity")
    d, hdr = DelimitedFiles.readdlm(joinpath(dir, "data.csv"), ','; header = true)
    col(name) = d[:, findfirst(==(name), vec(hdr))]
    data = (; species = String.(col("species")), x = Float64.(col("x")),
              y = Float64.(col("y")), yln = Float64.(col("yln")))
    tree = strip(read(joinpath(dir, "tree.nwk"), String))
    return data, tree
end

relerr(a, b) = maximum(abs.(a ./ b .- 1))

@testset "location-only phylo SEs match R/drmTMB: LogNormal (ph_lognormal)" begin
    data, tree = _lognormal_phylo_se_parity_data()
    fit = drm(bf(@formula(yln ~ x + phylo(1 | species)), @formula(sigma ~ 1)),
              LogNormal(); data, tree)
    @test fit.converged
    @test fit.loglik ≈ -44.116972752296 atol = 1e-6
    @test coef(fit, :mu) ≈ [0.0154971852779464, 0.157293810464283] atol = 1e-6
    @test coef(fit, :sigma) ≈ [-1.06595400727686] atol = 1e-6
    @test re_sd(fit)[:species] ≈ 0.0284416243500844 rtol = 1e-5
    se = stderror(fit)
    @test relerr(se[1:3], [0.0398870459487049, 0.0312108783664054, 0.0655558852730379]) < 1e-5
    # R reports the phylo SD and its delta-method SE; Julia's coordinate is log SD.
    @test exp(fit.theta[4]) * se[4] ≈ 0.0623386812352373 rtol = 1e-5
end

@testset "location-only phylo SEs match R/drmTMB: Gaussian" begin
    data, tree = _lognormal_phylo_se_parity_data()
    fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)),
              Gaussian(); data, tree)
    @test fit.converged
    @test fit.loglik ≈ -139.529768026233 atol = 1e-6
    @test re_sd(fit)[:species] ≈ 0.474677698019738 rtol = 1e-5
    se = stderror(fit)
    @test relerr(se[1:3], [0.308623026112966, 0.0679346166929446, 0.0677382697686864]) < 1e-5
    @test exp(fit.theta[4]) * se[4] ≈ 0.196379419613969 rtol = 1e-5
end
