# Refs #2000 -- Gaussian `y ~ x + (1 | h)` with `sigma ~ 1 + phylo(1 | g)`, ML.
#
# drmTMB fits an ordinary mean random intercept together with a phylogenetic
# log-residual-scale intercept; DRModels.jl used to stop before optimisation with
# "the asymmetric σ-phylo route requires no additional random effects on the mean axis".
# The shape now goes to the dense joint-Laplace engine of `gaussian_sigma_sd_laplace.jl`
# (a constant-SD mean intercept and a constant-SD structured sigma intercept, no
# mean-sigma correlation), which optimises the objective drmTMB reports.
#
# What this file checks
#   1. the fit is admitted, and its blocks / names are the documented ones;
#   2. its log-likelihood is the joint-Laplace value, against an INDEPENDENT dense
#      implementation written in this file (own Newton inner mode, own prior);
#   3. the fitted point is a maximum: nearby parameter values do not beat it, and the
#      gradient of the independent objective is ~0 there;
#   4. with the mean SD at ~0 the objective equals the plain σ-phylo route's (nested models);
#   5. the log-likelihood does not depend on the tree height (start shift for the SD);
#   6. other mean-side random-effect shapes keep their refusal;
#   7. drmTMB reference values (block "R REFERENCE" below): the placeholders are filled from
#      NOTES-r-reference.md; the pins quoted in the issue are checked when the issue data
#      CSV written by that script is present.
#
# The data are deterministic (no RNG), so the file is reproducible on any machine.
using DRModels
using Test, LinearAlgebra, Logging

const _D2000 = DRModels

# Ultrametric, height 1 (0.25 + 0.25 + 0.5), so the raw and the correlation scales coincide.
const _NWK2000 = "(((1:0.25,2:0.25):0.25,(3:0.25,4:0.25):0.25):0.5," *
                 "((5:0.25,6:0.25):0.25,(7:0.25,8:0.25):0.25):0.5);"

# Every branch length multiplied by `s`.
_scale_nwk2000(nwk, s) = replace(nwk, r":[0-9.eE+-]+" =>
    m -> ":" * repr(parse(Float64, m[2:end]) * s))

# Same layout as the issue: 8 tips x 7 mean groups x 4 replicates = 224 rows, `h` crossed with `g`.
# The 8 tip effects on log sigma are fixed numbers instead of a draw from the tree prior.
function _data2000()
    i = collect(1:224)
    g = repeat(1:8, inner = 28)
    h = repeat(repeat(1:7, inner = 4), 8)
    x = sin.(0.73 .* i)
    e = 0.32 .* cos.(0.31 .* i) .+ 0.18 .* sin.(1.13 .* i)
    phy = [0.9, 0.7, -0.2, -0.6, 0.3, 0.5, -0.8, -0.9]
    y = 1.2 .+ 0.47 .* x .+ 0.54 .* cos.(h) .+ exp.(0.8 .* phy[g]) .* e
    k = mod1.(i, 5)                       # an unrelated third grouping, for the refusal check
    return (; y, x, h, g, k)
end

const _FORMULA2000 = bf(@formula(y ~ x + (1 | h)), @formula(sigma ~ 1 + phylo(1 | g)))

_fit2000(d, nwk = _NWK2000) = with_logger(NullLogger()) do
    drm(_FORMULA2000, Gaussian(); data = d, tree = nwk)
end

# ---------------------------------------------------------------------------
# An independent joint-Laplace objective for this model, at θ = [β0, βx, ησ0, log sd_h, log sd_g].
#   y_k ~ N(β0 + βx x_k + sd_h u[h_k],  exp(2 (ησ0 + sd_g b[g_k]))),  u ~ N(0, I_7),  b ~ N(0, C),
# C = raw tip covariance of the tree. nll = F(v̂) + ½ log det H(v̂) + ½ log det C, the quantity TMB
# reports (the ½ m log 2π of the prior and of the Laplace expansion cancel). Inner mode by damped
# Newton from v = 0; the analytic derivatives of the Gaussian kernel are written out here.
# ---------------------------------------------------------------------------
function _ref_nll2000(d, C, θ)
    β0, βx, e0, lsh, lsg = θ
    sh, sg = exp(lsh), exp(lsg)
    Gh, Gg = 7, 8
    m = Gh + Gg
    Cinv = Matrix(Symmetric(inv(Symmetric(C))))
    mu0 = β0 .+ βx .* d.x
    # Joint negative log density in v = (u, b) with its gradient and Hessian.
    function joint(v)
        fv = 0.0; gv = zeros(m); Hv = zeros(m, m)
        for k in eachindex(d.y)
            a = d.h[k]; b = Gh + d.g[k]
            r = d.y[k] - (mu0[k] + sh * v[a])
            eta = e0 + sg * v[b]
            ie = exp(-2 * eta)
            fv += eta + 0.5 * r^2 * ie + 0.5 * log(2π)
            fl = -r * ie; fe = 1 - r^2 * ie
            fll = ie; fle = 2 * r * ie; fee = 2 * r^2 * ie
            gv[a] += sh * fl;  gv[b] += sg * fe
            Hv[a, a] += sh^2 * fll; Hv[b, b] += sg^2 * fee
            Hv[a, b] += sh * sg * fle; Hv[b, a] += sh * sg * fle
        end
        vh = v[1:Gh]; vg = v[(Gh + 1):m]
        fv += 0.5 * dot(vh, vh) + 0.5 * dot(vg, Cinv * vg)
        gv[1:Gh] .+= vh
        gv[(Gh + 1):m] .+= Cinv * vg
        for j in 1:Gh
            Hv[j, j] += 1
        end
        Hv[(Gh + 1):m, (Gh + 1):m] .+= Cinv
        return fv, gv, (Hv .+ Hv') ./ 2
    end
    vmode = zeros(m)
    for _ in 1:200
        f0, g0, H0 = joint(vmode)
        norm(g0, Inf) < 1e-11 && break
        lam = 0.0
        vnext = vmode
        while true
            Hs = Symmetric(H0 + lam * I)
            if isposdef(Hs)
                cand = vmode - Hs \ g0
                fc = joint(cand)[1]
                if isfinite(fc) && fc <= f0 + 1e-12
                    vnext = cand
                    break
                end
            end
            lam = lam == 0 ? 1e-3 : 10 * lam
            lam > 1e10 && error("_ref_nll2000: inner mode failed")
        end
        vmode = vnext
    end
    fm, gm, Hm = joint(vmode)
    norm(gm, Inf) < 1e-8 || error("_ref_nll2000: inner mode not converged")
    return fm + 0.5 * logdet(cholesky(Symmetric(Hm))) + 0.5 * logdet(cholesky(Symmetric(C)))
end

_ctip2000(nwk = _NWK2000) = Matrix(Symmetric(_D2000.sigma_phy_dense(augmented_phy(nwk))))

# ===========================================================================
# R REFERENCE (drmTMB) for the deterministic dataset above -- FILL IN.
# Produce these on Totoro with the script in NOTES-r-reference.md (it writes this very dataset to
# CSV from Julia, fits drmTMB, and prints the constants below). Until they are filled the parity
# testset is skipped; it is NOT a pass. The tree is ultrametric with height 1, so the drmTMB
# correlation-scale `phylo_sd:sigma` is this route's raw-scale SD.
# ===========================================================================
const R_REF_LOGLIK        = -44.0073754703929            # logLik(fit)
const R_REF_BETA_MU       = [1.253289655700967, 0.472263754492969]     # (Intercept), x
const R_REF_BETA_SIGMA    = -1.354296034692902            # (Intercept) of sigma
const R_REF_SD_MU_H       = 0.395185679315926            # sd of (1 | h)
const R_REF_SD_PHYLO_SIGMA = 0.717225098566987           # phylo_sd:sigma
# ===========================================================================

# drmTMB numbers quoted in the issue, for ITS data (R's set.seed(812) draw, not reproducible here).
# Checked only when the CSV written by NOTES-r-reference.md (columns i,g,h,x,y) is available.
const R_ISSUE_LOGLIK       = -1.79736541494
const R_ISSUE_OBJ_SD_SIGMA = 3.72575505253     # objective_at(fit, list("phylo_sd:sigma" = 0.51))
const R_ISSUE_OBJ_SD_MU    = 2.06494325637     # objective_at(fit, list("sd:mu:(1 | h)" = 0.51))
const _ISSUE2000_CSV = get(ENV, "DRM_2000_ISSUE_DATA", joinpath(@__DIR__, "fixtures", "issue2000_data.csv"))
const _ISSUE2000_TREE = "(((1:0.4,2:0.4):0.3,(3:0.4,4:0.4):0.3):0.2,((5:0.4,6:0.4):0.3,(7:0.4,8:0.4):0.3):0.2);"

@testset "#2000: mean (1 | h) + phylo(1 | g) on sigma, ML" begin
    d = _data2000()
    fit = _fit2000(d)
    C = _ctip2000()
    θ̂ = copy(fit.theta)

    @testset "admission and layout" begin
        @test fit isa DrmFit
        @test isfinite(loglik(fit))
        @test fit.converged
        blocks = Dict(fit.blocks)
        @test blocks[:mu] == 1:2
        @test blocks[:sigma] == 3:3
        @test blocks[:resd_mu] == 4:4
        @test blocks[:resd_sigma] == 5:5
        names = Dict(fit.coefnames)
        @test names[:resd_mu] == ["h"]
        @test names[:resd_sigma] == ["g:sd_sigma"]
        @test length(θ̂) == 5
        # Both SDs are interior: a boundary fit would make every check below uninformative.
        @test -8 < θ̂[4] < 2
        @test -8 < θ̂[5] < 2
        @test all(isfinite, fit.vcov)
    end

    @testset "objective is the joint-Laplace value (independent implementation)" begin
        @test -loglik(fit) ≈ _ref_nll2000(d, C, θ̂) rtol = 1e-8
        @test fit.nll(θ̂) ≈ -loglik(fit) rtol = 1e-10
        for δ in ([0.05, 0.0, 0.0, 0.0, 0.0], [0.0, -0.04, 0.03, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 0.2, -0.1], [0.0, 0.0, -0.05, -0.15, 0.25])
            θ = θ̂ .+ δ
            @test fit.nll(θ) ≈ _ref_nll2000(d, C, θ) rtol = 1e-7
        end
    end

    @testset "the fit is a maximum" begin
        for j in 1:5, δ in (-0.2, -0.05, 0.05, 0.2)
            θ = copy(θ̂); θ[j] += δ
            @test -fit.nll(θ) <= loglik(fit) + 1e-7
            @test -_ref_nll2000(d, C, θ) <= loglik(fit) + 1e-7
        end
        # objective_at (public fixef labels) never goes below the fitted value either.
        at(label, δ) = objective_at(fit, Dict(label => coef(fit, :mu)[2] + δ))
        for δ in (-0.05, 0.05)
            @test at("fixef:mu:x", δ) >= -loglik(fit) - 1e-7
        end
        # Gradient of the independent objective at the optimum (central differences).
        h = 1e-5
        gfd = [(_ref_nll2000(d, C, θ̂ .+ h .* (1:5 .== j)) -
                _ref_nll2000(d, C, θ̂ .- h .* (1:5 .== j))) / (2h) for j in 1:5]
        @test maximum(abs, gfd) < 1e-4
    end

    @testset "nested in the plain σ-phylo route (mean SD -> 0)" begin
        plain = with_logger(NullLogger()) do
            drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + phylo(1 | g))), Gaussian();
                data = d, tree = _NWK2000)
        end
        @test length(plain.theta) == 4
        θ0 = vcat(plain.theta[1:3], -12.0, plain.theta[4])
        @test -fit.nll(θ0) ≈ loglik(plain) rtol = 1e-6 atol = 1e-6
        # Adding a random effect cannot lower the maximised likelihood.
        @test loglik(fit) >= loglik(plain) - 1e-6
    end

    @testset "tree height does not change the likelihood" begin
        # Every branch x 4: height 4. Same model, so the same maximum; the phylo SD is on the raw
        # scale and shrinks by sqrt(4) = 2. (The SD start is shifted by -1/2 log 4; see the engine note.)
        fit4 = _fit2000(d, _scale_nwk2000(_NWK2000, 4.0))
        @test loglik(fit4) ≈ loglik(fit) rtol = 1e-6 atol = 1e-6
        @test exp(coef(fit4, :resd_sigma)[1]) ≈ exp(coef(fit, :resd_sigma)[1]) / 2 rtol = 1e-2
        @test exp(coef(fit4, :resd_mu)[1]) ≈ exp(coef(fit, :resd_mu)[1]) rtol = 1e-2
    end

    @testset "other mean-side shapes keep their refusal" begin
        # Two mean random intercepts beside the σ-phylo term are still not fitted here.
        two_ri = bf(@formula(y ~ x + (1 | h) + (1 | k)), @formula(sigma ~ 1 + phylo(1 | g)))
        @test_throws ErrorException drm(two_ri, Gaussian(); data = d, tree = _NWK2000)
    end
end

@testset "#2000: parity with drmTMB (deterministic dataset)" begin
    if any(isnan, vcat(R_REF_LOGLIK, R_REF_BETA_MU, R_REF_BETA_SIGMA, R_REF_SD_MU_H, R_REF_SD_PHYLO_SIGMA))
        @info "#2000: R reference constants are placeholders; run NOTES-r-reference.md on Totoro and fill " *
              "R_REF_* in this file. Parity against drmTMB is NOT checked by this run."
        @test_skip false
    else
        d = _data2000()
        fit = _fit2000(d)
        @test loglik(fit) ≈ R_REF_LOGLIK atol = 1e-5
        @test coef(fit, :mu) ≈ R_REF_BETA_MU atol = 1e-4
        @test coef(fit, :sigma)[1] ≈ R_REF_BETA_SIGMA atol = 1e-4
        @test exp(coef(fit, :resd_mu)[1]) ≈ R_REF_SD_MU_H rtol = 1e-3
        @test exp(coef(fit, :resd_sigma)[1]) ≈ R_REF_SD_PHYLO_SIGMA rtol = 1e-3
    end
end

@testset "#2000: drmTMB values quoted in the issue (issue data)" begin
    if !isfile(_ISSUE2000_CSV)
        @info "#2000: issue data CSV not found ($(_ISSUE2000_CSV)); set DRM_2000_ISSUE_DATA or add " *
              "test/fixtures/issue2000_data.csv (see NOTES-r-reference.md). Issue pins NOT checked by this run."
        @test_skip false
    else
        rows = [split(l, ",") for l in readlines(_ISSUE2000_CSV)[2:end] if !isempty(strip(l))]
        num(r, j) = parse(Float64, strip(r[j], '"'))
        d = (g = [Int(round(num(r, 2))) for r in rows], h = [Int(round(num(r, 3))) for r in rows],
             x = [num(r, 4) for r in rows], y = [num(r, 5) for r in rows])
        @test length(d.y) == 224
        # The issue's tree has height 0.9; dividing every branch by 0.9 puts it at height 1, where this
        # route's raw-scale SD is drmTMB's `vcv(tree, corr = TRUE)`-scale SD (same likelihood, see #952).
        fit = _fit2000(d, _scale_nwk2000(_ISSUE2000_TREE, 1 / 0.9))
        @test fit.converged
        @test loglik(fit) ≈ R_ISSUE_LOGLIK atol = 1e-5
        # drmTMB's objective_at holds every other parameter at ITS optimum; here they are at this
        # fit's, which agree to the optimiser's tolerance, so the pins are checked to 2e-3.
        blocks = Dict(fit.blocks)
        θ = copy(fit.theta); θ[first(blocks[:resd_sigma])] = log(0.51)
        @test fit.nll(θ) ≈ R_ISSUE_OBJ_SD_SIGMA atol = 2e-3
        θ = copy(fit.theta); θ[first(blocks[:resd_mu])] = log(0.51)
        @test fit.nll(θ) ≈ R_ISSUE_OBJ_SD_MU atol = 2e-3
    end
end
