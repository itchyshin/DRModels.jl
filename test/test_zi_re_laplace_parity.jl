# test_zi_re_laplace_parity.jl -- one ordinary random intercept `(1 | g)` with zero inflation,
# a hurdle, zero truncation, or a SkewNormal response: DRModels.jl vs drmTMB 0.8.1.
#
# These cells were refusals ("random effects cannot be combined with zi/hu yet",
# "supports fixed effects only"). They now fit by the Laplace approximation, the integrator
# drmTMB uses, through the shared spine of `src/indep_slopes_laplace.jl` with the new observation
# terms of `src/zi_re_laplace.jl`. References: `test/fixtures/zi_re_parity/<route>/` written by
# `test/parity/gen_zi_re_parity.R` (drmTMB 0.8.1; max|grad| < 1e-6, all SEs finite; numbers and
# simulated data only). The bounds are fixed and are never loosened:
#   logLik 1e-4 (absolute) | fixed effects 1e-3 R SE | log SD 5e-3 | SEs 1e-3 relative.
using DRModels, Test, TOML

const _ZR_DIR = joinpath(@__DIR__, "fixtures", "zi_re_parity")
const _ZR_FITTED_TOL = 1e-6   # the fitted() bound of test_fitted_conditional.jl for Laplace routes

function _zr_data(route)
    L = readlines(joinpath(_ZR_DIR, route, "data.csv"))
    hdr = [strip(c, '"') for c in split(L[1], ',')]
    cols = Dict{Symbol,Any}()
    for (j, h) in enumerate(hdr)
        raw = [strip(split(l, ',')[j], '"') for l in L[2:end]]
        cols[Symbol(h)] = all(s -> tryparse(Float64, s) !== nothing, raw) ? parse.(Float64, raw) : String.(raw)
    end
    return NamedTuple{Tuple(keys(cols))}(Tuple(values(cols)))
end

function _zr_named(fit)
    θ = coef(fit); V = vcov(fit)
    names = Dict(p => ns for (p, ns) in fit.coefnames)
    est = Dict{String,Float64}(); se = Dict{String,Float64}(); i = 0
    for (param, r) in fit.blocks
        haskey(names, param) || continue
        for (nm, v) in zip(names[param], θ[r])
            i += 1
            est["$(param)_$(nm)"] = v
            se["$(param)_$(nm)"] = V[i, i] > 0 ? sqrt(V[i, i]) : NaN
        end
    end
    return est, se
end

function _zr_check(route, fit)
    ref = TOML.parsefile(joinpath(_ZR_DIR, route, "ref.toml"))
    @test ref["max_grad"] < 1e-6 && ref["drmTMB_version"] == "0.8.1"
    est, se = _zr_named(fit)
    @testset "$route" begin
        @test is_converged(fit)
        @test fit.marginal === :Laplace
        @test abs(loglik(fit) - ref["loglik"]) <= 1e-4
        for (k, r, s) in zip(ref["names"], ref["theta"], ref["se"])
            @test haskey(est, k)
            tol = startswith(k, "resd_") ? 5e-3 : 1e-3 * s
            @test abs(est[k] - r) <= tol
            @test isfinite(se[k]) && abs(se[k] / s - 1) <= 1e-3
        end
    end
end

@testset "(1 | g) with zi / hu / truncation / skew-normal vs drmTMB 0.8.1 (Laplace)" begin
    d = _zr_data("zip_g")
    _zr_check("zip_g", drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)), Poisson(); data = d))
    d = _zr_data("zinb_g")
    _zr_check("zinb_g", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(zi ~ 1)),
                            NegBinomial2(); data = d))
    d = _zr_data("tnb_g")
    _zr_check("tnb_g", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)),
                           TruncatedNegBinomial2(); data = d))
    d = _zr_data("hnb_g")
    _zr_check("hnb_g", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1)),
                                              TruncatedNegBinomial2(); data = d))
    # the same model spelled with the NegBinomial2 family (what drmTMB's truncated_nbinom2() + hu is)
    _zr_check("hnb_g", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1)),
                           NegBinomial2(); data = d))
    d = _zr_data("skew_g")
    _zr_check("skew_g", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1)),
                            SkewNormal(); data = d))
end

# Zero-inflated NB2 data on which the fixed-effects start of the Laplace fit sits on the zero-inflation
# boundary (logit about -30, flat likelihood). Before the interior restarts of `zi_re_laplace.jl` the fit
# stalled there with `converged = false`, 8.3 (`zinb_r3`) and 10.3 (`zinb_r6`) log-likelihood units below
# drmTMB. References come from `test/parity/gen_zi_re_parity.R` (routes `zinb_r3`, `zinb_r6`).
@testset "ZINB (1 | g) with the fixed-effects start on the zero-inflation boundary vs drmTMB 0.8.1" begin
    for route in ("zinb_r3", "zinb_r6")
        d = _zr_data(route)
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(zi ~ 1)), NegBinomial2(); data = d)
        _zr_check(route, fit)
        # the zero-inflation coefficient is interior, not parked at the clamp
        @test abs(coef(fit, :zi)[1]) < 5
    end
end

@testset "Binomial with three crossed random intercepts vs drmTMB 0.8.1 (Laplace)" begin
    d = _zr_data("binom3")
    _zr_check("binom3", drm(bf(@formula(y ~ x + (1 | g) + (1 | g2) + (1 | h))), Binomial(); data = d))
    # two components keep their own (sparse) route; AGHQ on three is refused by name
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g) + (1 | g2) + (1 | h))), Binomial();
                                   data = d, marginal = :AGHQ)
end

@testset "CumulativeLogit (1 | g) + (0 + x | g) vs drmTMB 0.8.1 (Laplace)" begin
    d = _zr_data("cumul_gx")
    fit = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g))), CumulativeLogit(); data = d)
    _zr_check("cumul_gx", fit)
end

@testset "post-fit paths and refusals of the new random-effect routes" begin
    using Random, Statistics, StableRNGs
    d = _zr_data("zip_g")
    zf = bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1))
    fit = drm(zf, Poisson(); data = d)
    # same fit through the explicit Laplace request; update repeats it
    @test loglik(drm(zf, Poisson(); data = d, marginal = :Laplace)) ≈ loglik(fit)
    @test loglik(update(fit, fit.formula; data = d)) ≈ loglik(fit)
    # fitted() is conditional by default (the stored random-effect modes are included) and equals drmTMB
    # 0.8.1's value row by row. With `re = :zero` it is the expected response, (1 - pi) * exp(mu) with the
    # random effect at zero, also pinned row by row; predict() is the count-component mean (as for
    # fixed-effects ZIP).
    fref = readlines(joinpath(_ZR_DIR, "zip_g", "fitted_r.csv"))[2:end]
    fcond = [parse(Float64, split(l, ',')[2]) for l in fref]
    fpop = [parse(Float64, split(l, ',')[3]) for l in fref]
    fc = fitted(fit)
    @test length(fc) == length(fcond) == length(d.y)
    @test maximum(abs.(fc .- fcond)) <= _ZR_FITTED_TOL
    fz = fitted(fit; re = :zero)
    @test length(fz) == length(fpop) == length(d.y)
    @test maximum(abs.(fz .- fpop)) <= _ZR_FITTED_TOL
    @test mean(fz) < mean(predict(fit, d))
    # fresh-random-effect simulation reproduces the data's zero share and mean (marginal draw)
    ys = [simulate(fit; data = d, rng = Random.Xoshiro(s)) for s in 1:30]
    @test abs(mean(count(==(0), y) / length(y) for y in ys) - count(==(0), d.y) / length(d.y)) < 0.04
    @test abs(mean(mean.(ys)) - mean(d.y)) < 0.15
    @test size(bootstrap_summary(fit; data = d, B = 2, rng = Random.Xoshiro(1)), 1) == 4
    r = residuals(fit; type = :quantile, rng = Random.Xoshiro(1))
    @test 0.85 < std(r) < 1.15
    # unsupported shapes are refused by name, never fitted as a different model
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)), Poisson(); data = d, marginal = :AGHQ)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)), Poisson(); data = d, marginal = :VA)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)), Poisson(); data = d, method = :REML)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 + x | g)), @formula(zi ~ 1)), Poisson(); data = d)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1 + (1 | g))), Poisson(); data = d)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(hu ~ 1)), Poisson(); data = d)
    # an offset is combined only where drmTMB fits it (zi with `(1 | g)`, below); drmTMB refuses
    # offset() for truncated NB2, so the truncated and hurdle routes refuse it, as does SkewNormal.
    @test_throws r"offset" drm(bf(@formula(y ~ x + offset(x) + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1)),
                               NegBinomial2(); data = _zr_data("hnb_g"))
    @test_throws r"offset" drm(bf(@formula(y ~ x + offset(x) + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1)),
                               TruncatedNegBinomial2(); data = _zr_data("hnb_g"))
    @test_throws ArgumentError drm(bf(@formula(y ~ x + offset(x) + (1 | g)), @formula(sigma ~ 1)),
                                   TruncatedNegBinomial2(); data = _zr_data("tnb_g"))
    @test_throws ArgumentError drm(bf(@formula(y ~ x + offset(x) + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1)),
                                   SkewNormal(); data = _zr_data("skew_g"))
    # `marginal` is accepted only where the route exists
    ds = _zr_data("skew_g")
    @test_throws r"SkewNormal route does not accept the keyword `marginal`" drm(
        bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), SkewNormal(); data = ds, marginal = :Laplace)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1)), SkewNormal();
                                   data = ds, marginal = :AGHQ)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + (1 | g)), @formula(nu ~ 1)),
                                   SkewNormal(); data = ds)
    sk = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1)), SkewNormal(); data = ds)
    @test loglik(update(sk, sk.formula; data = ds)) ≈ loglik(sk)
    # the multi-term fits: refit works, fresh-draw paths are refused by name
    dc = _zr_data("cumul_gx")
    cf = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g))), CumulativeLogit(); data = dc)
    @test loglik(update(cf, cf.formula; data = dc)) ≈ loglik(cf)
    @test_throws ArgumentError bootstrap_summary(cf; data = dc, B = 2, rng = Random.Xoshiro(1))
    @test_throws ArgumentError residuals(cf; type = :quantile)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + offset(x) + (1 | g) + (0 + x | g))), CumulativeLogit(); data = dc)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g))), CumulativeLogit(); data = dc, marginal = :AGHQ)
    db = _zr_data("binom3")
    bf3 = drm(bf(@formula(y ~ x + (1 | g) + (1 | g2) + (1 | h))), Binomial(); data = db)
    # The refusal is gone: a fresh-random-effect simulator for several ordinary random intercepts is
    # on this tree. No R reference exists for this cell (drmTMB has no bootstrap here), so these are
    # checks of the draws, not parity numbers. Fixed StableRNG streams: the same draws on every Julia.
    #
    # Main check 1: the variance of the group means over simulated data sets. With the fitted random
    # effects drawn it is about 3.3 times the binomial-noise-only variance; with the random effects
    # at zero it is 1.0 times (20000 simulated data sets in R from the fitted parameters, no model fitted). The
    # threshold 2 sits between the two; the mean of 100 draws moves by about 2.5% of itself.
    gl = unique(db.g)
    gmv(y) = var([mean(y[db.g .== k]) for k in gl])
    vdata = gmv(db.y)
    vdraw = mean(gmv(simulate(bf3; data = db, rng = StableRNG(k))) for k in 1:100)
    pbar = mean(db.y)
    vnoise = mean(pbar * (1 - pbar) / count(==(k), db.g) for k in gl)
    @test vdraw > 2 * vnoise
    # Smoke check only, not a calibrated test: the data set's own variance is one draw from the same
    # law (relative sd about 0.24), so 0.75 to 1.33 holds for about 77% of simulated data sets; draws at zero give 0.32.
    @test 0.75 < vdraw / vdata < 1.33
    # Main check 2, on the draws `bootstrap_summary` itself makes (it refits on them): the bootstrap
    # standard error of the intercept is the model-based one up to Monte Carlo error. In 1000 refits
    # in R from the fitted parameters the ratio is 1.02; the sd of B = 40 draws lies within 0.73 to
    # 1.28 of the truth (99%), so 1.5 either way is a safe margin; random effects at zero give 0.27.
    bs = bootstrap_summary(bf3; data = db, B = 40, rng = StableRNG(20261114))
    @test size(bs, 1) == 5
    se_boot = only(r.std_error for r in bs if r.param === :mu && r.coef == "(Intercept)")
    se_model = sqrt(vcov(bf3)[1, 1])
    @test 1 / 1.5 < se_boot / se_model < 1.5
    @test_throws ArgumentError residuals(bf3; type = :quantile)
end

@testset "non-constant zi / hu / sigma / nu formulas vs drmTMB 0.8.1 (Laplace)" begin
    d = _zr_data("zip_zix")
    _zr_check("zip_zix", drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ x)), Poisson(); data = d))
    d = _zr_data("zinb_sx_zx")
    _zr_check("zinb_sx_zx", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x), @formula(zi ~ x)),
                                NegBinomial2(); data = d))
    d = _zr_data("tnb_sx")
    _zr_check("tnb_sx", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x)), TruncatedNegBinomial2(); data = d))
    d = _zr_data("hnb_sx_hx")
    _zr_check("hnb_sx_hx", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x), @formula(hu ~ x)),
                               TruncatedNegBinomial2(); data = d))
    d = _zr_data("skew_sx")
    _zr_check("skew_sx", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x), @formula(nu ~ 1)), SkewNormal(); data = d))
    d = _zr_data("skew_nx")
    _zr_check("skew_nx", drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ x)), SkewNormal(); data = d))
end

@testset "hurdle NB2 (1 | g): conditional fitted and response residuals (#1598)" begin
    cases = (("hnb_g", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1)), NegBinomial2()),
             ("hnb_sx_hx", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x), @formula(hu ~ x)),
              TruncatedNegBinomial2()))
    for (route, f, fam) in cases
        d = _zr_data(route)
        fit = drm(f, fam; data = d)
        fc = fitted(fit)
        @test length(fc) == length(d.y)
        @test all(isfinite, fc)
        @test fitted(fit; re = :conditional) == fc
        r = residuals(fit)
        @test r == d.y .- fc
        # drmTMB 0.8.1 fitted() reference (tag v0.8.1 / 6fc0910ede9dff8312bd1bd0cd9ea5dd71d23c94).
        # Required: this parity check must run, not skip when the file is absent (refs #1606).
        fr = joinpath(_ZR_DIR, route, "fitted_r.csv")
        @test isfile(fr)
        prov = TOML.parsefile(joinpath(_ZR_DIR, route, "fitted_r.provenance.toml"))
        @test prov["drmTMB_version"] == "0.8.1"
        @test prov["drmTMB_commit"] == "6fc0910ede9dff8312bd1bd0cd9ea5dd71d23c94"
        fref = readlines(fr)[2:end]
        fcond = [parse(Float64, split(l, ',')[2]) for l in fref]
        @test length(fcond) == length(fc)
        @test maximum(abs.(fc .- fcond)) <= _ZR_FITTED_TOL
    end
end

@testset "fresh-draw simulate for zinb, tnb, hnb, skew; nAGQ and size guards" begin
    using Random, Statistics
    cases = (("zinb_g", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(zi ~ 1)), NegBinomial2()),
             ("tnb_g", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), TruncatedNegBinomial2()),
             ("hnb_g", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1)), NegBinomial2()),
             ("skew_g", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1)), SkewNormal()))
    for (route, f, fam) in cases
        d = _zr_data(route); fit = drm(f, fam; data = d)
        ys = [simulate(fit; data = d, rng = Random.Xoshiro(s)) for s in 1:30]
        zshare(y) = count(==(0), y) / length(y)
        @test abs(mean(zshare.(ys)) - zshare(d.y)) < 0.05
        @test abs(mean(mean.(ys)) - mean(d.y)) < 0.2 * max(1.0, abs(mean(d.y)))
        @test abs(mean(var.(ys)) / var(d.y) - 1) < 0.3
    end
    d = _zr_data("zip_g")
    zf = bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1))
    @test_throws ArgumentError drm(zf, Poisson(); data = d, nAGQ = 5)
    @test_throws ArgumentError drm(zf, Poisson(); data = d, nAGQ = 5, marginal = :Laplace)
    @test loglik(drm(zf, Poisson(); data = d)) ≈ -422.95270749241683 atol = 1e-6
    # dense engine size limit (same limit as the other dense Laplace engines)
    n = 1500
    big = (y = Float64.(rand(Random.Xoshiro(1), 0:1, n)), x = randn(Random.Xoshiro(2), n),
           a = string.("a", rand(Random.Xoshiro(3), 1:300, n)), b = string.("b", rand(Random.Xoshiro(4), 1:300, n)),
           c = string.("c", rand(Random.Xoshiro(5), 1:300, n)))
    err = try drm(bf(@formula(y ~ x + (1 | a) + (1 | b) + (1 | c))), Binomial(); data = big); nothing catch e; e end
    @test err isa ArgumentError && occursin("limited to 600 latent coordinates", sprint(showerror, err))
end

@testset "zero-inflation and hurdle logits are not clipped at +-30 (W7D-zi-re-F1)" begin
    softplus(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
    for ηz in (31.0, 40.0, 200.0, -40.0)
        # y = 1, conditional log mean 0 (mu = 1): ZIP row NLL = softplus(etaz) + 1.
        zip = DRModels._indep_obs_terms(Val(:zip), 1.0, 0.0, 0.0, ηz)[1]
        @test zip ≈ softplus(ηz) + 1 rtol = 1e-12
        # Count rows: the positive-count NLL moves by the same softplus difference.
        zinb = DRModels._indep_obs_terms(Val(:zinb), 1.0, 0.0, 0.0, ηz)[1]
        zinb0 = DRModels._indep_obs_terms(Val(:zinb), 1.0, 0.0, 0.0, 0.0)[1]
        @test zinb - zinb0 ≈ softplus(ηz) - log(2) rtol = 1e-10
        hnb = DRModels._indep_obs_terms(Val(:hnb), 1.0, 0.0, 0.0, ηz)[1]
        hnb0 = DRModels._indep_obs_terms(Val(:hnb), 1.0, 0.0, 0.0, 0.0)[1]
        @test hnb - hnb0 ≈ softplus(ηz) - log(2) rtol = 1e-10
    end
    # Structural zeros keep the raw-logit log pi as well.
    @test DRModels._indep_obs_terms(Val(:hnb), 0.0, 0.0, 0.0, -40.0)[1] ≈ softplus(40.0) rtol = 1e-12
    # Zero rows at logit 40 against a BigFloat reference (mu = 1).
    let ηz = big(40.0), μ = big(1.0)
        π = 1 / (1 + exp(-ηz))
        ref_zip = Float64(-log(π + (1 - π) * exp(-μ)))
        @test DRModels._indep_obs_terms(Val(:zip), 0.0, 0.0, 0.0, 40.0)[1] ≈ ref_zip rtol = 1e-8
        ref_zinb = Float64(-log(π + (1 - π) * big(0.5)))   # NB2 r = 1, mu = 1: P(0) = 1/2
        @test DRModels._indep_obs_terms(Val(:zinb), 0.0, 0.0, 0.0, 40.0)[1] ≈ ref_zinb rtol = 1e-8
    end
    # Smooth logit derivatives, including the tie at zero and the tail at -40.
    FD = DRModels.ForwardDiff
    σ(x) = 1 / (1 + exp(-x))
    for ηz in (0.0, -40.0, 40.0)
        g = FD.derivative(e -> DRModels._indep_obs_terms(Val(:zip), 1.0, 0.0, 0.0, e)[1], ηz)
        @test g ≈ σ(ηz) rtol = 1e-10
        h = FD.derivative(e -> FD.derivative(u -> DRModels._zr_log_logistic(u), e), ηz)
        @test h ≈ -exp(-abs(ηz)) / (1 + exp(-abs(ηz)))^2 rtol = 1e-8
    end
    @test DRModels._zr_log_logistic(Inf) == 0.0
    @test DRModels._zr_log1m_logistic(Inf) == -Inf
    @test isnan(DRModels._zr_log_logistic(NaN))
end

# #940: `offset(z)` in the mean together with `zi` and `(1 | g)` (coefficient fixed at 1).
# fitted() and predict() numbers are printed by `gen_zi_re_parity.R off_fitted` (drmTMB 0.8.1).
@testset "offset(z) with zi and (1 | g) vs drmTMB 0.8.1 (#940)" begin
    for (route, fm, fam, rfit, rpred) in (
        ("zip_off", bf(@formula(y ~ x + offset(z) + (1 | g)), @formula(zi ~ 1)), Poisson(),
         [0.27727447341154215, 1.3550146391173166, 0.59794484290265493, 0.29391699466695576, 0.22681255807442607],
         [0.50505871660359691, 2.4681751125207976, 1.0891635686488801, 0.53537326493863824, 0.4131417439232612]),
        ("zinb_off", bf(@formula(y ~ x + offset(z) + (1 | g)), @formula(sigma ~ 1), @formula(zi ~ x)), NegBinomial2(),
         [0.79968186657651186, 0.69670325447807002, 0.56868388340161447, 1.2223801647930599, 1.0503522430839276],
         [1.6146810817722053, 1.0864584602078238, 0.93769985710273329, 1.8900926175207009, 2.1848153260462864]))
        d = _zr_data(route)
        fit = drm(fm, fam; data = d)
        _zr_check(route, fit)
        @test maximum(abs.(fitted(fit)[1:5] ./ rfit .- 1)) <= 1e-4
        first5 = map(v -> v[1:5], d)
        @test maximum(abs.(predict(fit, first5; type = :response) ./ rpred .- 1)) <= 1e-4
    end
end
