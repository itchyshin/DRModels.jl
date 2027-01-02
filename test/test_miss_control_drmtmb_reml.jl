using DRModels, Test

# #2069: `miss_control(rule = :drmtmb)` follows drmTMB's Gaussian REML admission. The case
# table is the output of drmTMB itself (admission and nobs per row) for y ~ x on these data.
@testset "miss_control(rule = :drmtmb): Gaussian REML admission (#2069)" begin
    n = 48
    base() = (; x = Union{Missing,Float64}[(i - 24.5) / 24 for i in 1:n],
              y = Union{Missing,Float64}[0.6 + 0.04i + 0.6sin(i) for i in 1:n],
              unused = Union{Missing,Int}[1:n;])
    function case(name)
        d = base()
        name === :missing_response && (d.y[4] = missing)
        name === :missing_predictor && (d.x[4] = missing)
        name === :missing_unused && (d.unused[4] = missing)
        return d
    end
    form = bf(@formula(y ~ x))
    fit(d, method, response; rule = :drmtmb) =
        drm(form, Gaussian(); data = d, method, missing = miss_control(; response, rule))

    for name in (:complete, :missing_unused), method in (:ML, :REML), response in ("drop", "include")
        @test nobs(fit(case(name), method, response)) == 48
    end
    for method in (:ML, :REML)
        @test nobs(fit(case(:missing_response), method, "drop")) == 47
    end
    @test nobs(fit(case(:missing_response), :ML, "include")) == 47
    @test_throws r"rule = :drmtmb.*REML" fit(case(:missing_response), :REML, "include")
    @test nobs(fit(case(:missing_predictor), :ML, "drop")) == 47
    @test nobs(fit(case(:missing_predictor), :REML, "drop")) == 47
    @test_throws r"does not accept" fit(case(:missing_predictor), :ML, "include")
    @test_throws r"rule = :drmtmb.*REML" fit(case(:missing_predictor), :REML, "include")

    # The native rule is unchanged: REML with `include` fits the observed rows.
    d = case(:missing_response)
    native = fit(d, :REML, "include"; rule = :native)
    plain = drm(form, Gaussian(); data = d, method = :REML,
                missing = miss_control(response = "include"))
    @test nobs(native) == nobs(plain) == 47
    @test loglik(native) == loglik(plain)
    @test miss_control().rule === :native
    @test_throws ArgumentError miss_control(rule = :other)
end
