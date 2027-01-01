module TestCentileDrmtmb
using Test, DRModels

# Totoro, drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, pkgload::load_all().
# centile_chart(drmTMB(bf(y ~ x), family, data, control=drm_control(se=FALSE)),
#               "x", prob=c(.95,.05,.55), n=2)$data$value
const x = repeat([-1.0, 1.0]; inner=48)
const k = repeat(1:12, 8)
const a = [-1.6,-1,-.8,-.3,-.2,-.1,0,.2,.4,.6,1,2.1][k]
const y = @. .25 + .35*x + .45*a
const prob = [.95, .05, .55]

function check(fit, data, expected; dpar=nothing, atol=1e-6)
    rows = centile_data(fit, data; covariate="x", prob, n=2, dpar, rule=:drmtmb)
    @test rows.x == repeat([-1., 1.], 3)
    @test rows.prob == repeat(prob; inner=2)
    @test maximum(abs.(rows.value .- expected)) <= atol
    curves = DRModels._centile_curves(rows)
    @test getproperty.(curves, :prob) == sort(prob)
    @test first(curves).value == rows.value[3:4]
    return rows
end

@testset "drmTMB centiles use the response distribution" begin
    data = (; x, y=exp.(y))
    fit = drm(bf(@formula(y ~ x)), DRModels.Gamma(); data, se=false)
    @test_throws ArgumentError centile_data(fit, data; covariate=:x)
    rows = check(fit, data, [1.78844072152446, 3.6014773451205, .420751535464719,
                            .847289543714479, .996679698366288, 2.00706644106607])
    @test_throws ArgumentError centile_data(fit, data; covariate=:x, rule=:other)
    @test_throws ArgumentError centile_data(fit, data; covariate="", rule=:drmtmb)
    @test_throws ArgumentError centile_data(fit, data; covariate=:x, dpar=2, rule=:drmtmb)
    @test_throws ArgumentError centile_data(fit, data; covariate=:x, rule=:drmtmb, dpar=:zi)
    @test_throws ArgumentError centile_data(fit, (; x=reverse(x)); covariate=:x, rule=:drmtmb)
    for bad in ([], [.5, .5], [0., .5], [1.], [NaN])
        @test_throws ArgumentError centile_data(fit, data; covariate=:x, prob=bad, rule=:drmtmb)
    end

    # Replay the shared ledger's retained predictor record without changing
    # the fitter. Explicit calls must not silently create one.
    cache = fit.formula.schema_cache[]
    key = :__r_prediction_grid_reference__
    @test !haskey(cache, key)
    @test_throws "fitted data" centile_data(fit; covariate=:x, rule=:drmtmb)
    cache[key] = (; reference=(; x=copy(x)), n_source=length(x))
    @test centile_data(fit; covariate=:x, prob) == rows
    @test centile_data(fit; covariate=:x, prob=.55).value == rows.value[5:6]
    @test_throws ArgumentError centile_data(fit; covariate=:x, rule=:native)
    if Base.get_extension(DRModels, :DRModelsMakieExt) === nothing
        # A MethodError in the keyword dispatch itself must not pass as a
        # successful trip through the chart to the optional renderer.
        for draw in (() -> centile_chart(fit, data; covariate=:x, prob, rule=:drmtmb),
                     () -> centile_chart(fit, "x", prob))
            err = try
                draw()
            catch e
                e
            end
            @test err isa MethodError && (err.f === drm_figure ||
                (err.f === Core.kwcall && err.args[2] === drm_figure))
        end
    end
end

function fitted_case(family, response, form=bf(@formula(y ~ x)))
    data = (; x, y=response)
    return drm(form, family; data, control=DRMControl(se=false)), data
end

@testset "centile tables and plotted values (Refs #2138)" begin
    prop = @. 1 / (1 + exp(-y))
    count = [0,0,0,0,0,1,1,2,3,4,6,10][k]
    b = ifelse.(x .< 0, 1, 2)
    pos = (count .+ 1) .* b
    cnt = count .* b
    zi = bf(@formula(y ~ x), @formula(zi ~ 1))
    hu = bf(@formula(y ~ x), @formula(hu ~ 1))
    @testset "count and ordinal" begin
        check(fitted_case(Poisson(), cnt)..., [5,8,0,1,2,5]; atol=0)
        check(fitted_case(NegBinomial2(), cnt)..., [10,18,0,0,1,2]; atol=0)
        tp, tpdata = fitted_case(TruncatedPoisson(), pos)
        check(tp, tpdata, [6,11,1,3,3,7]; atol=0)
        # Main refuses hu on this fitter. Check only the inverse CDF at the
        # R coefficients for truncated_poisson(), bf(cnt ~ x, hu ~ 1).
        hp = Dict(:mu => exp.(1.6845923491246944 .+ .3580334985468356 .* [-1, 1]),
                  :hu => fill(1 / (1 + exp(.3364722366212141)), 2))
        q = [DRModels._centile_quantile(tp, hp, i)(p) for i in 1:2, p in prob]
        @test vec(q) == [7,12,0,0,2,6]
        check(fitted_case(TruncatedNegBinomial2(), pos)..., [9,19,1,1,3,5]; atol=0)
        check(fitted_case(Poisson(), cnt, zi)..., [7,12,0,0,2,6]; atol=0)
        check(fitted_case(NegBinomial2(), cnt, zi)..., [8,17,0,0,1,3]; atol=0)
        # R uses truncated_nbinom2() with hu ~ 1 for Julia's hurdle NB2.
        check(fitted_case(NegBinomial2(), cnt, hu)..., [8,17,0,0,2,3]; atol=0)
        ord = @. ifelse(k <= 5-2*x, 1, ifelse(k <= 8-2*x, 2, 3))
        check(fitted_case(CumulativeLogit(), ord)..., [3,3,1,1,1,3]; atol=0)
    end
    @testset "continuous and mixed" begin
        check(fitted_case(LogNormal(), exp.(y))..., [1.81681739518192, 3.65862094852704,
              .460894419855502, .928127385842051, .964298496541099, 1.94185870821935])
        check(fitted_case(Beta(), prop)..., [.640550328312326, .789979273795978,
              .318801733093707, .481777580223508, .490758771674507, .658274554722592])
        zo = @. ifelse(k <= 2, 0, ifelse(k == 12, 1, prop))
        check(fitted_case(ZeroOneBeta(), zo)..., [1,1,0,0,.48659482230015,.655588084451846])
        check(fitted_case(Student(), y)..., [.575869138143398, 1.2758691381434,
              -.784069107557469, -.0840691075574693, -.0563965100172204, .643603489982779])
        sk = @. .35*x + a + .1*a^2
        check(fitted_case(SkewNormal(), sk)..., [1.550524414383, 2.250524414383,
              -1.55437971043669, -.854379710436693, -.235991059533502, .4640089404665])
        tw = @. ifelse(k <= 3, 0, exp(.25 + .35*x + .95*a))
        check(fitted_case(Tweedie(), tw)..., [4.53565605202599, 7.50057933120117,
              0, 0, 1.11993561280052, 2.52737221248548])
    end
    @testset "Gaussian margins" begin
        first_margin = [.597086286390146, 1.29708628639015, -.774586286390147,
                        -.0745862863901466, -.0363543885864801, .66364561141352]
        check(fitted_case(Gaussian(), y)..., first_margin)
        data = (; x, y, y2=(@. .2 - .6*x + sin(k)))
        fit = drm(bf(mu1=@formula(y ~ x), mu2=@formula(y2 ~ x)), Gaussian(); data)
        check(fit, data, first_margin)
        check(fit, data, [1.98022728816803, .780227288168032, -.40112308039022,
              -1.60112308039022, .880515728172444, -.319484271827556]; dpar="mu2")
        @test_throws ArgumentError centile_data(fit, data; covariate=:x, dpar=:rho12, rule=:drmtmb)
    end
    @testset "grid must supply trials" for family in (Binomial(), BetaBinomial())
        data = (; x, s=count, fl=12 .- count)
        fit = drm(bf(@formula(cbind(s, fl) ~ x)), family; data)
        @test_throws "trials" centile_data(fit, data; covariate=:x, rule=:drmtmb)
    end
end
end
