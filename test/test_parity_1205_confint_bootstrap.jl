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

within(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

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

    julia_ends = Float64[]
    drmtmb_ends = Float64[]
    for (i, parm) in enumerate(ep["parm"])
        key = NAME_MAP[parm]
        v = draws[:, col[key]]
        r = rowfor[key]
        lo_r = parse(Float64, ep["lower"][i])
        hi_r = parse(Float64, ep["upper"][i])

        @test r.lower == quantile(v, α)
        @test r.upper == quantile(v, 1 - α)

        @test within(quantile(v, α; alpha = 1 / 3, beta = 1 / 3), lo_r)
        @test within(quantile(v, 1 - α; alpha = 1 / 3, beta = 1 / 3), hi_r)

        append!(julia_ends, (r.lower, r.upper))
        append!(drmtmb_ends, (lo_r, hi_r))
    end

    # Pending decision (#1689 DECISIONS.md D2): Julia's default is type 7.
    @test_broken all(within.(julia_ends, drmtmb_ends))
end

end # module
