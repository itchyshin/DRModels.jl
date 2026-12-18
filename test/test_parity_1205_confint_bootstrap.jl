# test_parity_1205_confint_bootstrap.jl — scorecard row `ft_confint_bootstrap`
# (DRModels.jl #1689, docs/dev-log/parity-scorecard/DECISIONS.md D2, verdict (c)).
#
# drmTMB takes bootstrap percentile intervals with Hyndman-Fan type 8 quantiles;
# `_bootstrap_summary_rows` uses the `Statistics.quantile` default, type 7. The
# scorecard row cannot separate that from the RNG difference (each side draws
# its own replicates), so this file feeds drmTMB's OWN 40 replicate estimates on
# the scorecard `main` data through both conventions:
#
#   * Julia's percentile path is type 7 (exact);
#   * type 8 on the same draws reproduces drmTMB's endpoints within the
#     scorecard rule |a - b| <= 1e-6 + 1e-4 max(|a|, |b|);
#   * Julia's default endpoints vs drmTMB's are `@test_broken`: adopting type 8
#     is still a pending package decision (D2: "(rec) adopt type 8 in Julia
#     after a package-wide review"). An unexpected pass means the default
#     changed; turn the broken test into `@test` then.
#
# Fixture and provenance: test/fixtures/parity_1205_confint_bootstrap/.

module TestParity1205ConfintBootstrap

using DRModels
using Statistics
using Test

const FX = joinpath(@__DIR__, "fixtures", "parity_1205_confint_bootstrap")

const NAME_MAP = Dict(
    "fixef:mu:(Intercept)" => (:mu, "(Intercept)"),
    "fixef:mu:x" => (:mu, "x"),
    "fixef:mu:fb" => (:mu, "f: b"),
    "fixef:sigma:(Intercept)" => (:sigma, "(Intercept)"),
    "fixef:sigma:z" => (:sigma, "z"),
)

# abs(Inf - x) <= c * Inf is `Inf <= Inf` (true), so a non-finite endpoint
# satisfies a bare absolute tolerance. Require finite inputs first.
within(a, b) = isfinite(a) && isfinite(b) &&
               abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function read_csv(path)
    lines = readlines(path)
    hdr = split(lines[1], ',')
    rows = [split(l, ','; keepempty = true) for l in lines[2:end]]
    return Dict(String(h) => [String(r[j]) for r in rows] for (j, h) in enumerate(hdr))
end

@testset "ft_confint_bootstrap: percentile convention vs drmTMB (#1689 D2)" begin
    raw = read_csv(joinpath(FX, "data.csv"))
    d = (y = parse.(Float64, raw["y"]), x = parse.(Float64, raw["x"]),
         z = parse.(Float64, raw["z"]), f = raw["f"])
    fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = d)

    col = Dict{Tuple{Symbol,String},Int}()
    for ((pp, r), (_, nms)) in zip(fit.blocks, fit.coefnames), (j, c) in enumerate(r)
        col[(pp, nms[j])] = c
    end
    @test sort(collect(values(NAME_MAP))) == sort(collect(keys(col)))

    ep = read_csv(joinpath(FX, "endpoints.csv"))
    dr = read_csv(joinpath(FX, "draws.csv"))
    @test all(==("0.95"), ep["level"])
    @test all(==("linear_predictor"), ep["transformation"])
    @test all(==("TRUE"), dr["draw_used"])

    B = 40
    draws = fill(NaN, B, length(col))
    for (k, parm) in enumerate(dr["parm"])
        draws[parse(Int, dr["bootstrap"][k]), col[NAME_MAP[parm]]] = parse(Float64, dr["estimate"][k])
    end
    @test all(isfinite, draws)

    level = 0.95
    α = (1 - level) / 2
    rows = DRModels._bootstrap_summary_rows(fit, draws, coef(fit), level)
    rowfor = Dict((r.param, r.coef) => r for r in rows)
    @test length(rows) == length(col)

    # One endpoints.csv row per fitted coefficient. A shorter file skips that
    # coefficient's quantile checks, and one retained type-7 mismatch still
    # satisfies @test_broken.
    ep_parms = ep["parm"]
    ep_keys = [NAME_MAP[p] for p in ep_parms]
    @test length(ep_keys) == length(unique(ep_keys)) == length(col)
    @test sort(ep_keys) == sort(collect(keys(col)))

    julia_ends = Float64[]
    drmtmb_ends = Float64[]
    for (i, parm) in enumerate(ep_parms)
        key = NAME_MAP[parm]
        v = draws[:, col[key]]
        r = rowfor[key]
        lo_r = parse(Float64, ep["lower"][i])
        hi_r = parse(Float64, ep["upper"][i])
        lo7 = quantile(v, α)
        hi7 = quantile(v, 1 - α)
        lo8 = quantile(v, α; alpha = 1 / 3, beta = 1 / 3)
        hi8 = quantile(v, 1 - α; alpha = 1 / 3, beta = 1 / 3)

        @test all(isfinite, (r.lower, r.upper, lo7, hi7, lo8, hi8, lo_r, hi_r))
        @test isfinite(r.lower) && isfinite(lo7) && r.lower == lo7
        @test isfinite(r.upper) && isfinite(hi7) && r.upper == hi7
        @test within(lo8, lo_r)
        @test within(hi8, hi_r)

        append!(julia_ends, (r.lower, r.upper))
        append!(drmtmb_ends, (lo_r, hi_r))
    end

    # Pending decision (#1689 DECISIONS.md D2): Julia's default is type 7.
    @test_broken all(within.(julia_ends, drmtmb_ends))
end

end # module
