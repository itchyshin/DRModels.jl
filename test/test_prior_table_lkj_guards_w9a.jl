module TestPriorTableLkjGuardsW9a

using Test
using Random
using Tables
using DRModels
using ForwardDiff

const D = DRModels
const rng = Random.Xoshiro(0x9a17)
const parse_table = D._parse_prior_table
const expand_table = D._expand_prior_table
const norm_lkj = D._lkj_log_normalizer
const logprior = D._lkj_log_prior
const penalty = D._lkj_negative_log_prior
const random_penalty = D._random_effect_correlation_prior_value

fixed(text="normal(0,1)") = (prior=[text], class=["fixef"], coef=["x"])
const pair = (prior=["lkj(2)"], class=["correlation"], coef=[""],
              dpar=["mu"], group=["site"], from_coef=["x"],
              to_coef=["(Intercept)"], scale=["natural_correlation"])

struct BadColumnsW9a{T}
    names::T
    cells::Any
end
Tables.istable(::Type{<:BadColumnsW9a}) = true
Tables.columnaccess(::Type{<:BadColumnsW9a}) = true
Tables.columns(t::BadColumnsW9a) = t
Tables.columnnames(t::BadColumnsW9a) = t.names
Tables.getcolumn(t::BadColumnsW9a, name::Symbol) = getproperty(t.cells, name)

@testset "literal prior table guards W9a" begin
    @test only(parse_table(fixed("\t normal ( +.5e1 , 2. ) \r\n"))).arguments == (5.0, 2.0)
    @test only(parse_table(fixed("ridge(-0.0e+9)"))).arguments == (-0.0,)
    @test only(parse_table(fixed("student_t(-1e-2, .25, 4)"))).arguments == (-0.01, 0.25, 4.0)
    @test only(parse_table(fixed("normal(0e-999, 1)"))).arguments == (0.0, 1.0)
    @test only(parse_table(merge(fixed(), (coef=["a b"],)))).coef == "a b"
    @test only(parse_table(merge(fixed(), (coef=[""], dpar=[""],)))).dpar == "mu"
    for text in ("", "  ", "normal()", "normal(0,)", "normal(,1)",
                 "normal(0,,1)", "normal(0,1,)", "normal(0,1,2)",
                 "normal(0,1)xyz", "normal(0,1)\n;", "normal(0,1)\0",
                 "normal(true,1)", "normal(0,NaN)", "normal(0,-Inf)",
                 "normal(1e-999,1)", "normal(-1e-999,1)", "normal(0,1e309)",
                 "normal(0,1e-200)", "normal(0,1e200)", "normal(0,-1)",
                 "ridge(1e-999)", "ridge(-1e-999)", "ridge(1,2)",
                 "student_t(0,1,5e-324)", "student_t(0,1,-2)",
                 "student_t(0,1e-200,4)", "student_t(0,1,0)",
                 "student_t(0,1,2,3)", "student_t(0,1,2,)")
        @test_throws ArgumentError parse_table(fixed(text))
    end
    for name in keys(pair), bad in (true, false, missing, nothing, 1, :x)
        @test_throws ArgumentError parse_table(merge(pair, NamedTuple{(name,)}(([bad],))))
    end
    for name in (:class, :coef, :group, :from_coef, :to_coef, :dpar, :scale)
        for bad in (" ", "\t", " x", "x ", "x\0y")
            @test_throws ArgumentError parse_table(merge(pair, NamedTuple{(name,)}(([bad],))))
        end
    end
    @test_throws ArgumentError parse_table(merge(fixed(), (coef=[" "],)))
    @test_throws ArgumentError parse_table(merge(fixed(), (dpar=[" mu"],)))
    @test_throws ArgumentError parse_table((prior=String[], class=String[], coef=String[]))
    @test_throws ArgumentError parse_table(merge(fixed(), (coef=["x", "y"],)))
    @test_throws ArgumentError parse_table(BadColumnsW9a((:prior, :class, :coef, :coef), fixed()))
    @test_throws ArgumentError parse_table(BadColumnsW9a((:prior, :class, "coef"), fixed()))
    for bad in (nothing, missing, true, "x", reshape(["x"], 1, 1), Dict(2 => "x"))
        @test_throws ArgumentError parse_table(BadColumnsW9a(keys(fixed()), merge(fixed(), (coef=bad,))))
    end
    @test only(parse_table(BadColumnsW9a(keys(fixed()), fixed()))).kind === :normal
    nullable = (prior=Union{Missing,String}["normal(0,1)"],
                class=Union{Missing,String}["fixef"],
                coef=Union{Missing,String}["x"])
    @test only(parse_table(nullable)).coef == "x"
    @test only(parse_table([(prior="normal(0,1)", class="fixef", coef="x")])).coef == "x"
    @test_throws ArgumentError parse_table(merge(nullable, (coef=Union{Missing,String}[missing],)))
end

@testset "target identity and expansion W9a" begin
    fx = only(parse_table(fixed()))
    ridge = only(parse_table(fixed("ridge(1)")))
    @test_throws ArgumentError expand_table([fx, fx], String[])
    @test_throws ArgumentError expand_table([fx, ridge], String[])
    @test length(expand_table([fx, merge(fx, (dpar="sigma",))], String[])) == 2
    @test length(expand_table([fx, merge(fx, (coef="",))], String[])) == 2
    @test_throws ArgumentError expand_table([merge(fx, (class="bogus",))], ["x"])
    @test_throws ArgumentError D._prior_table_specs([merge(fx, (kind=:bogus,))], String[])
    sd = only(parse_table((prior=["gamma(1,2)"], class=["ranef_sd"], coef=[""])))
    @test getproperty.(expand_table([sd], ["site", "person"]), :group) == ["site", "person"]
    @test_throws ArgumentError expand_table([sd], ["site", "site"])
    @test_throws ArgumentError expand_table([sd, merge(sd, (coef="site",))], ["site"])
    @test_throws ArgumentError expand_table([merge(sd, (group="site", coef="other"))], ["site"])
    residual = only(parse_table((prior=["gamma(1,2)"], class=["residual_sd"],
        coef=["(Intercept)"], dpar=["sigma"], scale=["natural_sd"])))
    @test_throws ArgumentError expand_table([residual, residual], String[])
    corr = only(parse_table(pair))
    @test corr.from_coef == "(Intercept)" && corr.to_coef == "x"
    reversed = only(parse_table(merge(pair, (from_coef=["(Intercept)"], to_coef=["x"]))))
    @test_throws ArgumentError expand_table([corr, reversed], ["site"])
    @test length(D._prior_table_specs([sd, corr], ["site"])) == 2
    @test length(expand_table([residual, sd, corr, fx], ["site"])) == 4
    for text in ("gamma(0,2)", "gamma(-1,2)", "gamma(1,1)", "gamma(1e-320,2)")
        @test_throws ArgumentError parse_table((prior=[text], class=["ranef_sd"], coef=["site"]))
    end
    native = (class=:random_effect_correlation, scale=:natural_correlation,
              group="site", block=1, from_coef="(Intercept)", to_coef="x")
    preview = D._prior_table_preview_row(native)
    @test preview.class === :correlation && !hasproperty(preview, :block)
    @test D._prior_table_preview_row((class=:random_effect_sd, scale=:sd)).scale === :natural_sd
    @test D._prior_table_preview_row((coef="x",)) == (coef="x",)
end

@testset "LKJ constructor validation W9a" begin
    residual = D.drm_prior_lkj(dpar="rho12", eta=2, scale="natural_correlation")
    @test residual.coef == "(Intercept)" && residual.eta === 2.0
    args = (dpar=:mu, eta=2, group=:site, from_coef=:x,
            to_coef=Symbol("(Intercept)"), scale=:natural_correlation)
    spec = D.drm_prior_lkj(; args...)
    @test (spec.group, spec.from_coef, spec.to_coef) == ("site", "(Intercept)", "x")
    @test D.drm_prior_lkj(; merge(args, (group="site one",))...).group == "site one"
    for key in (:dpar, :group, :from_coef, :to_coef, :scale, :coef)
        for bad in (true, 1, missing, " ", " x", "x ", "x\0y")
            kw = merge(args, NamedTuple{(key,)}((bad,)))
            @test_throws ArgumentError D.drm_prior_lkj(; kw...)
        end
    end
    for key in (:dpar, :group, :from_coef, :to_coef, :scale)
        kw = merge(args, NamedTuple{(key,)}((nothing,)))
        @test_throws ArgumentError D.drm_prior_lkj(; kw...)
    end
    @test_throws ArgumentError D.drm_prior_lkj(dpar=:rho12, eta=2, coef=false)
    @test_throws ArgumentError D.drm_prior_lkj(dpar=:rho12, eta=2, group=" ")
    @test_throws ArgumentError D.drm_prior_lkj(; merge(args, (from_coef="(Intercept)",))...)
    @test_throws ArgumentError D.drm_prior_lkj(; merge(args, (scale=:link,))...)
    for e in (true, false, 1, 0, -1, Inf, -Inf, NaN, nothing, missing,
              big"1e400", big"1.000000000000000000001")
        @test_throws ArgumentError D.drm_prior_lkj(dpar=:rho12, eta=e)
        @test_throws ArgumentError norm_lkj(e, 1.0)
        @test_throws ArgumentError penalty(e, 2.0, 1.0)
    end
end

@testset "LKJ normalization and support W9a" begin
    for g in (true, false, 0, -0.1, nextfloat(1.0), Inf, NaN, nothing, missing, big"1e-400")
        @test_throws ArgumentError norm_lkj(2, g)
        @test_throws ArgumentError logprior(2, 0.0, g)
        @test_throws ArgumentError penalty(2, 2.0, g)
    end
    for g in (nextfloat(0.0), 1e-250, 1e-160, 1e-10, 0.01, 0.2, 0.7, prevfloat(1.0), 1.0)
        @test norm_lkj(2, g) ≈ log(2g) + log1p(-g^2 / 3) atol=2e-14
        @test norm_lkj(3, g) ≈ log(2g) + log1p(-2g^2 / 3 + g^4 / 5) atol=3e-13
        @test norm_lkj(nextfloat(1.0), g) ≈ log(2g) atol=3e-13
    end
    for e in (1.5, 2.5, 17.0, 1.65e6, 1e8, 1e16, 1e200, floatmax(Float64))
        full = norm_lkj(e, 1.0)
        @test isfinite(full)
        @test isfinite(norm_lkj(e, prevfloat(1.0)))
        @test norm_lkj(e, nextfloat(0.0)) ≈ log(2 * nextfloat(0.0)) atol=1e-12
        @test norm_lkj(e, 0.1 / sqrt(e)) < full
        @test norm_lkj(e, 0.9 / sqrt(e)) < full
        if e >= 1e8
            @test full ≈ (log(pi) - log(e)) / 2 + 0.125 / e atol=1e-13
            @test norm_lkj(e, 1 / sqrt(e)) - full ≈ log(0.8427007929497149) atol=3e-9
        end
    end
    @test norm_lkj(1.65e6, 0.9999) ≈ norm_lkj(1.65e6, 1.0) atol=1e-12
    @test norm_lkj(2.5, 1e-200) ≈ log(2e-200) atol=1e-12
    for _ in 1:12
        g = 0.1 + 0.9 * rand(rng)
        r = g * (1.8 * rand(rng) - 0.9)
        expected = log1p(-r^2) - log(2 * (g - g^3 / 3))
        @test logprior(2, r, g) ≈ expected atol=1e-13
        @test penalty(2, r, g) ≈ -expected atol=1e-13
        @test logprior(2, r, g) ≈ logprior(2, -r, g) atol=1e-14
    end
    for r in (NaN, Inf, -Inf, 1.0, -1.0, 0.9, -0.9)
        @test_throws ArgumentError logprior(2, r, 0.9)
        @test penalty(2, r, 0.9) == 1e18
    end
    for r in (true, false, nothing, missing, "0")
        @test_throws ArgumentError logprior(2, r, 1.0)
        @test_throws ArgumentError penalty(2, r, 1.0)
    end
    @test penalty(2, Int8(2), 1.0) == 1e18
    @test penalty(2, Float16(2), 1.0) == 1e18
    @test penalty(2, Int8(2) // Int8(1), 1.0) == 1e18
    @test penalty(2, Float32(2), 1.0) == 1e18
    for r in (Float16(1e-4), Float32(1e-25), Int8(1) // Int8(100),
              1 // 10_000_000_000)
        e = inv(Float64(r)^2)
        @test logprior(e, r, 1.0) ≈ logprior(e, Float64(r), 1.0) atol=1e-12
    end
    @test isfinite(logprior(2, prevfloat(1.0), 1.0))
    @test isfinite(logprior(2, 0, 1))
    @test logprior(1e308, 1e-160, 1.0) + norm_lkj(1e308, 1.0) ≈ -1e-12 atol=5e-14
end

@testset "random correlation arithmetic and differentiation W9a" begin
    row = (index=1, eta=2.5, guard=0.99999999)
    center = penalty(row.eta, 0.0, row.guard)
    for s in (710.0, 1000.0, Inf)
        @test random_penalty(row, [0.0, s, 1.0]) ≈ center
    end
    for s in (-Inf, -1000.0)
        @test random_penalty(row, [0.0, s, 0.0]) ≈ center
        @test random_penalty(row, [0.0, s, 1.0]) == 1e18
        @test random_penalty(row, [0.0, s, -1.0]) == 1e18
    end
    # exp(710) overflows, but a large finite loading still has nonzero rho.
    scaled = 1e308 * exp(-710.0)
    @test random_penalty(row, [0.0, 710.0, 1e308]) ≈
          penalty(row.eta, scaled / hypot(scaled, 1.0), row.guard) atol=1e-13
    @test random_penalty(row, (0, 0, 1)) ≈ penalty(row.eta, inv(sqrt(2.0)), row.guard)
    @test random_penalty(row, Float32[0, 100, 1e38]) ≈
          random_penalty(row, Float64.(Float32[0, 100, 1e38])) atol=1e-13
    # exp(-750) rounds to zero, but the scaled loading and its LKJ
    # contribution are representable for this concentration.
    concentrated = merge(row, (eta=1e40,))
    scaled750 = Float64(big"1e308" * exp(big"-750"))
    @test random_penalty(concentrated, [0.0, 750.0, 1e308]) ≈
          penalty(concentrated.eta, scaled750, row.guard) rtol=1e-12
    tiny = nextfloat(0.0)
    for s in (-744.0, -746.0)
        ratio = BigFloat(tiny) / exp(BigFloat(s))
        expected_rho = Float64(ratio / sqrt(1 + ratio^2))
        @test random_penalty(row, [0.0, s, tiny]) ≈
              penalty(row.eta, expected_rho, row.guard) atol=1e-11
    end
    @test random_penalty(merge(row, (index=UInt8(1),)), [0.0, 0.0, 0.0]) ≈ center
    @test random_penalty(row, [0.0, NaN, 1.0]) == 1e18
    @test random_penalty(row, [0.0, 1.0, NaN]) == 1e18
    for i in (0, -1, 2, true, false, 1.5, missing, nothing, typemax(Int), typemax(UInt))
        @test_throws ArgumentError random_penalty(merge(row, (index=i,)), zeros(3))
    end
    @test_throws ArgumentError random_penalty((eta=2, guard=1.0), zeros(3))
    for theta in (Float64[], zeros(2), zeros(1, 3), nothing, 1, (0, true, 1), (0, 1, false), (0, missing, 1))
        @test_throws ArgumentError random_penalty(row, theta)
    end
    for r in (-0.8, -0.2, 0.0, 0.2, 0.8)
        derivative = ForwardDiff.derivative(x -> logprior(2.5, x, 1.0), r)
        @test derivative ≈ -3r / (1 - r^2) atol=1e-12
        @test ForwardDiff.derivative(x -> penalty(2.5, x, 1.0), r) ≈ -derivative atol=1e-12
    end
    @test ForwardDiff.derivative(x -> penalty(2, x, 0.9), 1.0) == 0
    for sign in (-1.0, 1.0)
        @test ForwardDiff.derivative(x -> penalty(2, sign * x, 0.9), 0.9) == 0
        @test ForwardDiff.derivative(x -> penalty(2, sign * x, 0.9), -0.9) == 0
        @test_throws ArgumentError ForwardDiff.derivative(x -> logprior(2, sign * x, 0.9), -0.9)
    end
    objective(t) = random_penalty(row, t)
    for s in (-2.0, 0.0, 2.0, 710.0)
        t = [0.0, s, 0.3]
        grad = ForwardDiff.gradient(objective, t)
        @test all(isfinite, grad)
        @test grad[1] == 0
        if s < 700
            denom = exp(2s) + t[3]^2
            @test grad[2] ≈ -3 * t[3]^2 / denom atol=1e-11
            @test grad[3] ≈ 3 * t[3] / denom atol=1e-11
        else
            @test grad ≈ zeros(3) atol=1e-14
        end
    end
    @test all(isfinite, ForwardDiff.gradient(objective, [0.0, -1000.0, 0.0]))
end

end # module
