# Bivariate Gaussian with an ordinary random intercept pair `(1 | p | g)` on mu1 and mu2:
# agreement with drmTMB on six simulated data sets, ML and REML (twelve fits).
#
# Data: test/fixtures/biv_re_agree/*.csv, written by make_data.R in that folder.
# Reference: reference.tsv, written by make_reference.R (drmTMB 0.9.0, TMB engine, Totoro).
#   a_balanced       40 groups of 6
#   b_unbalanced     36 groups of 2 to 14 rows and 6 groups of one row
#   c_missing        unbalanced, 56 of 373 rows have a missing response (dropped, as drmTMB's default)
#   d_cor_high       group correlation near +1 (drmTMB: 0.9999 ML, 0.997 REML)
#   e_cor_low_cov    group correlation near -1 (-0.95), unbalanced, covariates on sigma1 and rho12
#   f_cor_high_miss  group correlation near +1 (0.97), groups of 3 and 9, missing responses
#
# Bounds, fixed before the Julia numbers were read (the bounds of biv_ordinary_re_helpers.jl):
# |logLik difference| <= 1e-4; every coefficient of mu1, mu2, sigma1, sigma2 and rho12 within 1e-3 of
# the R standard error; standard errors within 1e-3 relative; log group SDs within 5e-3 and their
# standard errors within 1e-3 relative; group correlation within 5e-3.
# The standard error of the group correlation is compared on drmTMB's own scale, eta = atanh(correlation)
# (its `eta_cor_mu`), within 1e-3 relative; Julia's is the delta method from the log-Cholesky block.
using DRModels, ForwardDiff
using Test, DelimitedFiles, LinearAlgebra, Logging

const _AG_FIX = joinpath(@__DIR__, "fixtures", "biv_re_agree")

function _ag_data(name)
    m, h = readdlm(joinpath(_AG_FIX, name * ".csv"), ',', Any; header = true)
    cols = Pair{Symbol,Any}[]
    for (j, n) in enumerate(String.(vec(h)))
        c = m[:, j]
        push!(cols, Symbol(n) => n == "g" ? String.(c) :
            any(x -> x == "NA", c) ? Union{Missing,Float64}[x == "NA" ? missing : Float64(x) for x in c] :
            Float64.(c))
    end
    return (; cols...)
end

function _ag_ref()
    m, _ = readdlm(joinpath(_AG_FIX, "reference.tsv"), '\t', Any; header = true)
    ref = Dict{String,Vector{Tuple{String,Float64,Float64}}}()
    for r in eachrow(m)
        r[2] == "version" && continue
        push!(get!(ref, String(r[1]), Tuple{String,Float64,Float64}[]),
              (String(r[3]), Float64(r[4]), r[5] == "NA" ? NaN : Float64(r[5])))
    end
    return ref
end

const _AG_REF = _ag_ref()
_ag_rows(cell, prefixes...) = [r for r in _AG_REF[cell] if any(p -> startswith(r[1], p), prefixes)]
_ag_one(cell, name) = only(r for r in _AG_REF[cell] if r[1] == name)

const _AG_F0 = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                  sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
const _AG_FC = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                  sigma1 = @formula(sigma1 ~ x1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ x1))

# (log SD1, log SD2, atanh of the group correlation) from the log-Cholesky entries.
function _ag_summ(lc)
    L = DRModels.lc_to_chol(lc, 2).L
    S = L * L'
    return [0.5 * log(S[1, 1]), 0.5 * log(S[2, 2]), atanh(S[1, 2] / sqrt(S[1, 1] * S[2, 2]))]
end

function _ag_check(cell, fit, ncoef)
    @test _ag_one(cell, "pdHess")[2] == 1               # the reference itself is a regular fit
    @test _ag_one(cell, "convergence")[2] == 0
    @test abs(fit.loglik - _ag_one(cell, "logLik")[2]) <= 1e-4
    @test fit.converged
    # `:boundary` is the package's status for a fit whose group correlation is close to +1 or -1
    # (d_cor_high, ML and REML: drmTMB reports 0.9999 and 0.997 with a positive definite Hessian).
    # Never `:not_converged` or `:degenerate`.
    @test DRModels.convergence_status(fit) in (:converged, :boundary)
    @test fit.nobs == Int(_ag_one(cell, "nobs")[2])
    V = fit.vcov
    @test all(isfinite, V)
    coefs = vcat([_ag_rows(cell, p) for p in ("beta_mu1", "beta_mu2", "beta_sigma1", "beta_sigma2", "beta_rho12")]...)
    @test length(coefs) == ncoef
    for (k, (nm, est, se)) in enumerate(coefs)
        @test abs(fit.theta[k] - est) <= 1e-3 * se
        @test isapprox(sqrt(V[k, k]), se; rtol = 1e-3)
    end
    idx = (ncoef + 1):(ncoef + 3)
    lc = fit.theta[idx]
    sm = _ag_summ(lc)
    J = ForwardDiff.jacobian(_ag_summ, lc)
    Vs = J * V[idx, idx] * J'
    sdref = _ag_rows(cell, "log_sd_mu")
    for i in 1:2
        @test abs(sm[i] - sdref[i][2]) <= 5e-3
        @test isapprox(sqrt(Vs[i, i]), sdref[i][3]; rtol = 1e-3)
    end
    Σ = fit.ranef.Sigma_g
    sds = _ag_rows(cell, "sd_mu_re")
    @test isapprox(sqrt(Σ[1, 1]), sds[1][2]; rtol = 5e-3)
    @test isapprox(sqrt(Σ[2, 2]), sds[2][2]; rtol = 5e-3)
    @test abs(Σ[1, 2] / sqrt(Σ[1, 1] * Σ[2, 2]) - _ag_one(cell, "rho_mu_re")[2]) <= 5e-3
    eta = _ag_one(cell, "eta_cor_mu")
    @test isapprox(sqrt(Vs[3, 3]), eta[3]; rtol = 1e-3)
    return nothing
end

@testset "bivariate ordinary (1 | p | g): agreement with drmTMB on six simulated data sets" begin
    with_logger(NullLogger()) do
        for (name, form, ncoef) in (("a_balanced", _AG_F0, 7), ("b_unbalanced", _AG_F0, 7),
                                    ("c_missing", _AG_F0, 7), ("d_cor_high", _AG_F0, 7),
                                    ("e_cor_low_cov", _AG_FC, 9), ("f_cor_high_miss", _AG_F0, 7))
            d = _ag_data(name)
            for method in (:ML, :REML)
                cell = name * (method === :REML ? "_reml" : "_ml")
                @testset "$cell" begin
                    _ag_check(cell, drm(form, Gaussian(); data = d, method = method), ncoef)
                end
            end
        end
    end
    # the premise of the list above: the sets do cover unbalanced groups, missing responses and
    # a group correlation near +1 and near -1
    d = _ag_data("c_missing")
    @test count(i -> ismissing(d.y1[i]) || ismissing(d.y2[i]), eachindex(d.y1)) == 56
    @test Int(_ag_one("c_missing_ml", "nobs")[2]) == length(d.y1) - 56
    @test _ag_one("d_cor_high_ml", "rho_mu_re")[2] > 0.999
    @test _ag_one("e_cor_low_cov_ml", "rho_mu_re")[2] < -0.94
    sizes = values(foldl((c, g) -> (c[g] = get(c, g, 0) + 1; c), _ag_data("b_unbalanced").g; init = Dict{String,Int}()))
    @test minimum(sizes) == 1 && maximum(sizes) >= 12
end
