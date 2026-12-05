# Interior spatial NB2 pin for scorecard row sp_nbinom2 (refs #1689).
#
# Verdict (b) on the shared spatial.csv: the fitted spatial SD sits on the zero
# boundary, both fits are non-converged, and coef:sd:site / se:sd:site are not
# identified. That row stays as observed. This is a separate fixture whose true
# spatial SD is interior (fitted SD about 0.925). Tolerance is the scorecard
# rule and is not loosened:
#   |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|)
# logLik is the Laplace objective on both sides. The clamp / convergence policy
# in #959 is unchanged.
using DRModels, Test, DelimitedFiles

const _SPNB_DIR = joinpath(@__DIR__, "fixtures", "parity_1205_sp_nbinom2")

# Scorecard compare.py `close` (rtol 1e-4, atol 1e-6). Do not widen.
_scorecard_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_rel(a, b) = abs(a - b) / max(abs(a), abs(b), 1e-6)

function _load_ref(path)
    m, h = readdlm(path, ',', Any; header = true)
    h = String.(replace.(vec(h), "\"" => ""))
    col(n) = m[:, findfirst(==(n), h)]
    keys = String.(replace.(string.(col("key")), "\"" => ""))
    est = Float64.(col("estimate"))
    se = [x in ("NA", "na", "") ? NaN : Float64(x) for x in col("se")]
    return keys, est, se
end

function _julia_quantities(fit)
    co = coef(fit)
    se = stderror(fit)
    got = Dict{String,Tuple{Float64,Float64}}()
    i = 0
    for (blk, ns) in fit.coefnames
        for n in ns
            i += 1
            name = string(blk) * ":" * string(n)
            e, s = co[i], se[i]
            if blk === :resd
                sd = exp(e)
                got["sd:" * string(n)] = (sd, sd * s)   # scorecard j_params resd branch
            else
                got[name] = (e, s)
            end
        end
    end
    return got
end

@testset "interior spatial NB2 matches drmTMB under the scorecard tolerance" begin
    m, h = readdlm(joinpath(_SPNB_DIR, "data.csv"), ',', Any; header = true)
    h = String.(vec(h))
    col(n) = m[:, findfirst(==(n), h)]
    d = (; ynb = Float64.(col("ynb")), x = Float64.(col("x")), site = String.(col("site")))
    cm = readdlm(joinpath(_SPNB_DIR, "coords.csv"), ',', Any; skipstart = 1)
    coords = Dict(String(cm[i, 1]) => [Float64(cm[i, 2]), Float64(cm[i, 3])] for i in 1:size(cm, 1))

    rkeys, est, se = _load_ref(joinpath(_SPNB_DIR, "reference_drmtmb.csv"))
    ref = Dict(rkeys[i] => (est[i], se[i]) for i in eachindex(rkeys))
    @test ref["converged"][1] == 1
    @test ref["sd:site"][1] > 0.2          # this fixture is interior, not the zero-SD row

    fit = drm(bf(@formula(ynb ~ x + spatial(1 | site)), @formula(sigma ~ 1)), NegBinomial2();
              data = d, coords = coords)
    @test is_converged(fit)
    @test length(fit.theta) == 4           # intercept, x, log sigma, log spatial SD
    got = _julia_quantities(fit)
    @test sort(collect(keys(got))) == ["mu:(Intercept)", "mu:x", "sd:site", "sigma:(Intercept)"]

    worst = 0.0
    for k in ("mu:(Intercept)", "mu:x", "sigma:(Intercept)", "sd:site")
        re, rse = ref[k]
        je, jse = got[k]
        @test _scorecard_close(je, re)
        @test _scorecard_close(jse, rse)
        worst = max(worst, _rel(je, re), _rel(jse, rse))
    end
    @test _scorecard_close(loglik(fit), ref["loglik"][1])
    worst = max(worst, _rel(loglik(fit), ref["loglik"][1]))
    # recorded on this pin: worst relative difference 5.05e-7 (coef:sd:site)
    @test worst < 1e-4
end
