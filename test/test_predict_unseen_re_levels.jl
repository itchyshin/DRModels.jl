# predict(newdata) with a random-effect grouping level the fit never saw
# (#1564, #1648). The prediction is population-level (random effect 0) for those
# rows, with a warning naming the column and levels; it is not an error. This
# matches drmTMB (`predict(newdata)` gives the population-level prediction).
# Fixed-effect factor levels stay an error. No RNG: closed-form pseudo-noise.
using DRModels
using StatsModels
using Test

_u(i) = mod(sin(12.9898i) * 43758.5453, 1.0)
const _UN = 45
const _UX = [round(2.0 * _u(i) - 1.0; digits = 4) for i in 1:_UN]
const _US = repeat(["A", "B", "C"], inner = 15)
const _UG = repeat(1:5, inner = 9)
const _UY = [0.5 + 0.7 * _UX[i] + 0.4 * (_u(i + 50) - 0.5) + 0.3 * (mod1(i, 3) - 2) for i in 1:_UN]
const _UF = bf(@formula(y ~ x + (1 | site)), @formula(sigma ~ 1))
const _UFG = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))

@testset "predict: unseen random-effect levels warn, give population prediction" begin
    fit = drm(_UF, Gaussian(); data = (; y = _UY, x = _UX, site = _US))
    base = predict(fit, (; x = [0.0, 0.3], site = ["A", "B"]))
    p = @test_logs (:warn, r"site.*D") predict(fit, (; x = [0.0], site = ["D"]))
    @test p[1] ≈ base[1]                       # same population-level value
    # mixed seen / unseen rows: warns once, every row finite
    pm = @test_logs (:warn, r"site.*D") predict(fit, (; x = [0.0, 0.3], site = ["A", "D"]))
    @test pm ≈ base
    # seen levels: no warning
    @test_logs predict(fit, (; x = [0.0], site = ["B"]))
    # other predict routes warn too
    @test_logs (:warn, r"site.*D") predict(fit, (; x = [0.0], site = ["D"]); type = :link)
    @test_logs (:warn, r"site.*D") predict_parameters(fit, (; x = [0.0], site = ["D"]))
    # a grouping column absent from newdata is not an error and not a warning
    @test_logs predict(fit, (; x = [0.0]))

    fit2 = drm(_UFG, Gaussian(); data = (; y = _UY, x = _UX, g = _UG))
    p2 = @test_logs (:warn, r"g.*999") predict(fit2, (; x = [0.0], g = [999]))
    @test p2[1] ≈ predict(fit2, (; x = [0.0], g = [1]))[1]
    @test_logs predict(fit2, (; x = [0.0], g = [3]))
end

# The level check is one hashed lookup per `newdata` row, not a scan of every fitted
# level per row (a grouping with many levels made `predict` quadratic). Counted, not
# timed: `isequal` calls on a level type that counts them.
struct _CountedLevel
    id::Int
end
const _EQ_CALLS = Ref(0)
Base.isequal(a::_CountedLevel, b::_CountedLevel) = (_EQ_CALLS[] += 1; a.id == b.id)
Base.hash(a::_CountedLevel, h::UInt) = hash(a.id, h)
Base.show(io::IO, a::_CountedLevel) = print(io, "L", a.id)

@testset "predict: unseen-level check is linear in rows and levels" begin
    fit = drm(_UF, Gaussian(); data = (; y = _UY, x = _UX, site = _US))
    G = 400
    levs = fit.formula.schema_cache[][DRModels._GROUP_LEVELS_KEY]
    saved = levs[:site]
    levs[:site] = Any[_CountedLevel(i) for i in 1:G]
    try
        nd = (; x = zeros(G + 2), site = [_CountedLevel(i) for i in 1:(G + 2)])   # 400 seen, 2 unseen
        _EQ_CALLS[] = 0
        @test_logs (:warn, r"site.*L401, L402") DRModels._warn_unseen_group_levels(fit, nd, "predict")
        @test _EQ_CALLS[] <= 5 * (2G + 2)        # a per-row scan of the levels needs about G^2 / 2 = 80000
        # same answer as `isequal` on mixed number types
        levs[:site] = Any[1, 2, 3]
        @test_logs DRModels._warn_unseen_group_levels(fit, (; x = [0.0], site = [2.0]), "predict")
        @test_logs (:warn, r"site.*2\.5") DRModels._warn_unseen_group_levels(fit, (; x = [0.0], site = [2.5]), "predict")
    finally
        levs[:site] = saved
    end
end
