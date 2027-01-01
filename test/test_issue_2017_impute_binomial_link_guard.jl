# Issue #2017: joint imputation refuses non-logit Binomial predictor links instead of
# silently fitting logit.
using DRModels, Test

function _issue_2017_argmsg(f)
    try
        f()
        error("expected ArgumentError")
    catch err
        err isa ArgumentError || rethrow()
        return err.msg
    end
end

@testset "Issue #2017: impute_model refuses non-logit Binomial links" begin
    predictor = @formula(x ~ z)

    for link in (:probit, :cloglog)
        msg_kw = _issue_2017_argmsg(() -> impute_model(predictor; family = DRModels.Binomial(link)))
        @test occursin("impute_model", msg_kw)
        @test occursin(":logit", msg_kw)
        @test occursin(":$(link)", msg_kw)

        msg_named = _issue_2017_argmsg(() -> impute_model(predictor; family = DRModels.Binomial(link = link)))
        @test occursin(":logit", msg_named)
        @test occursin(":$(link)", msg_named)

        msg_ctor2 = _issue_2017_argmsg(() -> JointImputeModel(predictor, DRModels.Binomial(link)))
        @test occursin("JointImputeModel", msg_ctor2)
        @test occursin(":logit", msg_ctor2)
        @test occursin(":$(link)", msg_ctor2)

        msg_ctor3 = _issue_2017_argmsg(() -> JointImputeModel(predictor, DRModels.Binomial(link), nothing))
        @test occursin(":logit", msg_ctor3)
        @test occursin(":$(link)", msg_ctor3)
    end

    # Default and explicit :logit remain admitted at construction and in joint fits.
    default_spec = impute_model(predictor; family = DRModels.Binomial())
    logit_spec = impute_model(predictor; family = DRModels.Binomial(:logit))
    logit_kw_spec = impute_model(predictor; family = DRModels.Binomial(link = :logit))
    direct_spec = JointImputeModel(predictor, DRModels.Binomial(:logit))
    @test default_spec.family.link === :logit
    @test logit_spec.family.link === :logit
    @test logit_kw_spec.family.link === :logit
    @test direct_spec.family.link === :logit

    i = 1:64
    z = collect(range(-1.0, 1.0; length = length(i)))
    state = Int.(mod.(7 .* i, 17) .< 8 .+ z)
    y = 0.25 .+ 0.3 .* z .+ 0.7 .* state .+ 0.18 .* cos.(i) .+ 0.12 .* sin.(i ./ 2)
    x = Vector{Union{Missing,Int}}(state)
    x[[6, 17, 30]] .= missing
    form = bf(@formula(y ~ z + mi(x)), @formula(sigma ~ 1))
    ctl = miss_control(predictor = "model")

    fit_default = drm(form, Gaussian(); data = (; x, y, z), impute = (; x = default_spec), missing = ctl)
    fit_logit = drm(form, Gaussian(); data = (; x, y, z), impute = (; x = logit_spec), missing = ctl)
    @test is_converged(fit_logit)
    @test coef(fit_logit) == coef(fit_default)
    @test loglik(fit_logit) == loglik(fit_default)

    # Ordinary Binomial response models keep non-logit links untouched.
    resp_data = (; y = Float64.(state), z)
    resp_logit = drm(bf(@formula(y ~ z)), DRModels.Binomial(:logit); data = resp_data)
    resp_probit = drm(bf(@formula(y ~ z)), DRModels.Binomial(:probit); data = resp_data)
    @test is_converged(resp_probit)
    @test family(resp_probit).link === :probit
    @test coef(resp_probit) != coef(resp_logit)
end
