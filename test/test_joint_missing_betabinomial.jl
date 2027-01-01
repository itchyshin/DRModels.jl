# impute_model(...; family = BetaBinomial(), trials = ...): one missing beta-binomial
# (success / trials) predictor in a Gaussian joint model, as drmTMB's
# `impute_model(success ~ z, family = beta_binomial(), trials = trials)`.
#
# Three layers of evidence:
#   1. constructor / argument guards (no fit needed);
#   2. an INDEPENDENT finite-sum log-likelihood written below with Distributions.jl
#      (BetaBinomial pmf + Normal density, log-sum-exp over k = 0:trials), compared with
#      the joint log-likelihood at the fitted parameters AND at a perturbed parameter
#      vector, row by row; plus the conditional success-proportion means;
#   3. drmTMB 0.9.0 reference checks computed on Totoro (drmTMB main 58d51ecda9,
#      R 4.6.1): all 86 responses observed, 83 observed responses (rows 11, 36, 64
#      masked, with row 36 missing both response and count), and `trials` used as a
#      predictor inside the imputation formula (`success ~ z + trials`).
using DRModels, Test
import Distributions

function _bbmi_argmsg(f)
    try
        f()
    catch err
        err isa ArgumentError || rethrow()
        return err.msg
    end
    error("expected ArgumentError")
end

# Deterministic data (no RNG), reproduced EXACTLY by the R script in NOTES-r-reference.md.
function _bbmi_data(; n::Int = 86, miss_x = (8, 20, 36, 55, 73), miss_y = ())
    i = collect(1:n)
    z = collect(range(-1.8, 1.8; length = n))
    trials = [8 + mod(j - 1, 9) for j in i]                 # rep(8:16, length.out = n)
    p = 1 ./ (1 .+ exp.(-(-0.25 .+ 0.85 .* z)))
    q = clamp.(p .+ 0.30 .* sin.(1.7 .* i), 0.02, 0.98)
    k_full = Int.(floor.(trials .* q .+ 0.5))
    cover_full = k_full ./ trials
    y_full = 0.30 .+ 1.15 .* cover_full .- 0.24 .* z .+ 0.05 .* cos.(i ./ 6)
    success = Union{Missing,Int}[k_full[j] for j in i]
    cover = Union{Missing,Float64}[cover_full[j] for j in i]
    y = Union{Missing,Float64}[y_full[j] for j in i]
    for j in miss_x
        success[j] = missing
        cover[j] = missing
    end
    for j in miss_y
        y[j] = missing
    end
    return (; y, z, cover, success, trials)
end

const _BBMI_FORM = bf(@formula(y ~ z + mi(cover)), @formula(sigma ~ 1))

_bbmi_spec() = DRModels.impute_model(@formula(success ~ z);
                                     family = DRModels.BetaBinomial(), trials = :trials)

function _bbmi_fit(data; spec = _bbmi_spec(), response = "fail")
    return drm(_BBMI_FORM, DRModels.Gaussian(); data = data, impute = (cover = spec,),
               missing = DRModels.miss_control(response = response, predictor = "model"))
end

# --- independent finite-sum reference ---------------------------------------
# theta = (a0, a1, b | log sigma | alpha0, alpha1 | log sigma_bb); a_i = a0 + a1 z_i.
function _bbmi_direct_rows(data, theta)
    β = theta[1:3]
    σ = exp(theta[4])
    α = theta[5:6]
    φ = 1 / exp(theta[7])^2
    out = zeros(length(data.z))
    for i in eachindex(out)
        ntr = data.trials[i]
        a = β[1] + β[2] * data.z[i]
        μx = 1 / (1 + exp(-(α[1] + α[2] * data.z[i])))
        pmf(k) = Distributions.logpdf(Distributions.BetaBinomial(ntr, μx * φ, (1 - μx) * φ), k)
        dens(k) = Distributions.logpdf(Distributions.Normal(a + β[3] * (k / ntr), σ), data.y[i])
        if !ismissing(data.success[i])
            k = data.success[i]
            out[i] = pmf(k) + (ismissing(data.y[i]) ? 0.0 : dens(k))
        elseif !ismissing(data.y[i])
            terms = [pmf(k) + dens(k) for k in 0:ntr]
            m = maximum(terms)
            out[i] = m + log(sum(exp.(terms .- m)))
        end                                                    # both missing: contributes 0
    end
    return out
end

# Posterior mean of x = k / n given the row data, by direct summation.
function _bbmi_direct_xhat(data, theta)
    β = theta[1:3]
    σ = exp(theta[4])
    α = theta[5:6]
    φ = 1 / exp(theta[7])^2
    out = zeros(length(data.z))
    for i in eachindex(out)
        ntr = data.trials[i]
        a = β[1] + β[2] * data.z[i]
        μx = 1 / (1 + exp(-(α[1] + α[2] * data.z[i])))
        if !ismissing(data.success[i])
            out[i] = data.success[i] / ntr
        elseif ismissing(data.y[i])
            out[i] = μx                                         # prior mean of k / n
        else
            lw = [Distributions.logpdf(Distributions.BetaBinomial(ntr, μx * φ, (1 - μx) * φ), k) +
                  Distributions.logpdf(Distributions.Normal(a + β[3] * (k / ntr), σ), data.y[i]) for k in 0:ntr]
            w = exp.(lw .- maximum(lw))
            out[i] = sum(w .* ((0:ntr) ./ ntr)) / sum(w)
        end
    end
    return out
end

# --- drmTMB 0.9.0 references (computed on Totoro, drmTMB main 58d51ecda9, R 4.6.1) ----
# Case 1: _bbmi_data() with all 86 responses observed and five missing success counts.
const R_REF_NOBS = 86
const R_REF_SUM_SUCCESS = 449
const R_REF_SUM_Y = 71.274410607473584
const R_REF_LOGLIK = -19.806190202562796
const R_REF_COEF_MU = [0.29751787099138421, -0.23706319259520733, 1.1612546111215891]
const R_REF_COEF_SIGMA = [-3.3664291188189202]
const R_REF_COEF_MI_COVER = [-0.21834111256438526, 0.8498298272591025]
const R_REF_SIGMA_MI_COVER = 0.40338727113774248
const R_REF_IMPUTED = [0.47134216062594009, 0.42216395848633992, 0.11269841270291686, 0.36842455195356694, 0.3788593135758539]
const R_REF_IMPUTED_SE = [0.025559642827704336, 0.04448877616180888, 0.028749687983614911, 0.027905266778231144, 0.021622595672229895]

# Case 2: _bbmi_data(; miss_y = (11, 36, 64)), 83 observed responses (row 36 missing both y and success).
const R_REF_MASK_NOBS = 83
const R_REF_MASK_LOGLIK = -24.340881341684813
const R_REF_MASK_COEF_MU = [0.29738420900803397, -0.23724885596309894, 1.1626996670734551]
const R_REF_MASK_COEF_SIGMA = [-3.3577017048119444]
const R_REF_MASK_COEF_MI_COVER = [-0.20082922481726415, 0.84345775281433222]
const R_REF_MASK_SIGMA_MI_COVER = 0.39912880600614042
const R_REF_MASK_IMPUTED = [0.4708251427304217, 0.42058193607000333, 0.38491188423348499, 0.36806785657129371, 0.37901267474723843]
const R_REF_MASK_IMPUTED_SE = [0.025737127520202737, 0.045629365695951239, 0.21283115043872017, 0.028608999183097301, 0.02203414668514822]

# Case 3: trials used as a predictor in the imputation model (`success ~ z + trials`).
const R_REF_TRIALS_NOBS = 86
const R_REF_TRIALS_LOGLIK = -19.751482052087354
const R_REF_TRIALS_COEF_MU = [0.29752527735260903, -0.23706127762832241, 1.1612355695976566]
const R_REF_TRIALS_COEF_SIGMA = [-3.3664690257318699]
const R_REF_TRIALS_COEF_MI_COVER = [-0.048597742683526915, 0.85064315151840775, -0.014042979290576432]
const R_REF_TRIALS_SIGMA_MI_COVER = 0.40347763381251378
const R_REF_TRIALS_IMPUTED = [0.47126778509793704, 0.42245814944893273, 0.11232246404077725, 0.36859242136783832, 0.37894421067871187]
const R_REF_TRIALS_IMPUTED_SE = [0.025534783897033331, 0.044267225759383695, 0.02889518624583878, 0.027566282828453567, 0.021851450602459268]

@testset "impute_model BetaBinomial: constructor" begin
    f = @formula(success ~ z)
    spec = DRModels.impute_model(f; family = DRModels.BetaBinomial(), trials = :trials)
    @test spec isa JointImputeModel
    @test spec.family isa DRModels.BetaBinomial
    @test spec.trials === :trials
    @test spec.levels === nothing
    @test DRModels.impute_model(f; family = DRModels.BetaBinomial(), trials = "trials").trials === :trials

    # As drmTMB, a BetaBinomial() model without `trials` is refused at construction,
    # through impute_model() and through every JointImputeModel constructor.
    @test_throws ArgumentError DRModels.impute_model(f; family = DRModels.BetaBinomial())
    @test occursin("require a trials column", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.BetaBinomial())))
    @test occursin("trials", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.BetaBinomial(), trials = nothing)))
    @test occursin("trials", _bbmi_argmsg(() -> JointImputeModel(f, DRModels.BetaBinomial())))
    @test occursin("trials", _bbmi_argmsg(() -> JointImputeModel(f, DRModels.BetaBinomial(), nothing)))
    @test occursin("trials", _bbmi_argmsg(() -> JointImputeModel(f, DRModels.BetaBinomial(), nothing, nothing)))
    # The family itself stays valid without trials.
    @test DRModels.BetaBinomial() isa DRModels.BetaBinomial

    # Argument guards.
    @test occursin("trials", _bbmi_argmsg(() -> DRModels.impute_model(f; trials = :trials)))
    @test occursin("trials", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.Binomial(), trials = :trials)))
    @test occursin("trials", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.BetaBinomial(), trials = 8)))
    @test occursin("trials", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.BetaBinomial(), trials = "")))
    @test occursin("levels", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.BetaBinomial(),
                                                                       trials = :trials, levels = ["a", "b", "c"])))
    @test occursin("trials", _bbmi_argmsg(() -> JointImputeModel(f, DRModels.Gaussian(), nothing, :trials)))

    # The family list in the refusal now names BetaBinomial(); other families are still refused.
    msg = _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.NegBinomial2()))
    @test occursin("BetaBinomial()", msg)

    # Existing constructors are unchanged: two-/three-argument wrappers, logit-only Binomial.
    @test JointImputeModel(f, DRModels.Gaussian()).trials === nothing
    @test JointImputeModel(f, DRModels.Binomial(:logit), nothing).trials === nothing
    @test DRModels.impute_model(f).trials === nothing
    for link in (:probit, :cloglog)
        @test occursin(":logit", _bbmi_argmsg(() -> DRModels.impute_model(f; family = DRModels.Binomial(link))))
    end
end

@testset "impute_model BetaBinomial: prepared kernel guards" begin
    X = ones(3, 1)
    mk(k, n) = DRModels.prepared_joint_betabinomial_model([0.1, 0.2, 0.3], k, n, X, X, X)
    @test mk([1, missing, 2], [4, 4, 4]) isa DRModels.PreparedJointBetaBinomialModel
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> mk([1, 5, 2], [4, 4, 4])))
    # Both bounds are checked on the raw count before rounding (matching drmTMB).
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> mk([-1e-10, missing, 2.0], [4, 4, 4])))
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> mk([4.0 + 1e-10, missing, 2.0], [4, 4, 4])))
    @test isequal(mk([1e-10, missing, 4.0 - 1e-10], [4, 4, 4]).successes, Union{Missing,Int}[0, missing, 4])
    @test occursin("positive integers", _bbmi_argmsg(() -> mk([1, 2, 2], [4, 0, 4])))
    @test occursin("positive integers", _bbmi_argmsg(() -> mk([1, 2, 2], [4, 2.5, 4])))
    @test occursin("at most", _bbmi_argmsg(() -> mk([1, 2, 2], [4, 2001, 4])))
end

@testset "impute_model BetaBinomial: formula-route admission errors" begin
    d = _bbmi_data()
    # (A BetaBinomial() model with no `trials` column never reaches the fit; see the constructor tests.)
    # Named column absent.
    msg = _bbmi_argmsg(() -> _bbmi_fit(d; spec = DRModels.impute_model(@formula(success ~ z);
        family = DRModels.BetaBinomial(), trials = :nope)))
    @test occursin("nope", msg)
    # The lhs must be the success column, not the `mi()` variable.
    msg = _bbmi_argmsg(() -> _bbmi_fit(d; spec = DRModels.impute_model(@formula(cover ~ z);
        family = DRModels.BetaBinomial(), trials = :trials)))
    @test occursin("success-count", msg)
    # Observed success above its trial count or outside raw [0, trials] before rounding.
    bad = Union{Missing,Int}[d.success...]; bad[1] = d.trials[1] + 1
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; success = bad)))))
    neg_k = Union{Missing,Float64}[ismissing(v) ? missing : Float64(v) for v in d.success]
    neg_k[1] = -1e-10
    neg_cv = Union{Missing,Float64}[d.cover...]; neg_cv[1] = 0.0
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; success = neg_k, cover = neg_cv)))))
    hi_k = Union{Missing,Float64}[ismissing(v) ? missing : Float64(v) for v in d.success]
    hi_k[1] = d.trials[1] + 1e-10
    hi_cv = Union{Missing,Float64}[d.cover...]; hi_cv[1] = 1.0
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; success = hi_k, cover = hi_cv)))))
    # Success count cannot be its own predictor (trials IS allowed as a predictor; tested below).
    msg = _bbmi_argmsg(() -> _bbmi_fit(d; spec = DRModels.impute_model(@formula(success ~ z + success);
        family = DRModels.BetaBinomial(), trials = :trials)))
    @test occursin("success", msg)
    # Non-integer trials.
    @test occursin("trial column", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; trials = d.trials .+ 0.5)))))
    # Observed proportion that disagrees with success / trials.
    cv = Union{Missing,Float64}[d.cover...]; cv[1] = cv[1] > 0.5 ? cv[1] - 0.2 : cv[1] + 0.2
    @test occursin("must equal", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; cover = cv)))))
    # Proportion observed where the success count is missing.
    cv = Union{Missing,Float64}[d.cover...]; cv[8] = 0.5
    @test occursin("success count", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; cover = cv)))))
    # No missing success count at all.
    full = _bbmi_data(; miss_x = ())
    @test occursin("at least one missing", _bbmi_argmsg(() -> _bbmi_fit(full)))
end

@testset "impute_model BetaBinomial: joint likelihood equals an independent finite sum" begin
    for (label, data, response) in (
            ("y observed", _bbmi_data(), "fail"),
            ("y partly missing, incl. a row missing both", _bbmi_data(; miss_y = (11, 36, 64)), "include"))
        fit = _bbmi_fit(data; response = response)
        @test fit isa DRModels.JointBetaBinomialDrmFit
        @test all(isfinite, coef(fit))
        @test isfinite(loglik(fit))
        @test is_converged(fit)
        @test nobs(fit) == count(!ismissing, data.y)
        @test coef(fit, :sigma_mi_cover) ≈ exp.(coef(fit, :logsd_mi_cover))

        theta = coef(fit)
        @test length(theta) == 7
        # Raw order: beta (Intercept, z), b, delta, alpha (Intercept, z), kappa = log sigma_bb.
        @test theta[1:3] == coef(fit, :mu)
        @test theta[4:4] == coef(fit, :sigma)
        @test theta[5:6] == coef(fit, :mi_cover)
        @test theta[7] == coef(fit, :logsd_mi_cover)[1]

        model = fit.prepared.prepared
        # (a) at the fitted optimum
        direct = _bbmi_direct_rows(data, theta)
        @test DRModels.prepared_joint_betabinomial_rowloglik(model, theta) ≈ direct atol = 1e-8 rtol = 1e-10
        @test loglik(fit) ≈ sum(direct) atol = 1e-8 rtol = 1e-10
        # (b) away from the optimum, so agreement is not an artefact of the optimiser
        shifted = theta .+ [0.05, -0.04, 0.12, 0.10, -0.15, 0.20, 0.25]
        @test DRModels.prepared_joint_betabinomial_rowloglik(model, shifted) ≈
              _bbmi_direct_rows(data, shifted) atol = 1e-8 rtol = 1e-10
        # The optimiser did not stop above its own start.
        @test loglik(fit) >= -DRModels.prepared_joint_betabinomial_nll(model, DRModels.prepared_joint_betabinomial_initial(model)) - 1e-8
        @test loglik(fit) >= -DRModels.prepared_joint_betabinomial_nll(model, shifted) - 1e-8

        # Conditional success proportions (missing rows) and predict() agree with direct summation.
        xhat = _bbmi_direct_xhat(data, theta)
        imp = imputed(fit; se = false)
        miss_rows = findall(ismissing, data.success)
        @test imp.model_row == miss_rows
        @test imp.estimate ≈ xhat[miss_rows] atol = 1e-9
        @test all(==("conditional_proportion_mean"), imp.source)
        @test all(0 .<= imp.estimate .<= 1)
        all_rows = imputed(fit; rows = :all, se = false)
        @test all_rows.estimate ≈ xhat atol = 1e-9
        @test predict(fit) ≈ theta[1] .+ theta[2] .* data.z .+ theta[3] .* xhat atol = 1e-9

        # Route-conditional SDs: finite, positive for missing rows, missing for observed rows.
        with_se = imputed(fit; rows = :all)
        @test all(ismissing, with_se.std_error[with_se.observed])
        @test all(isfinite, with_se.std_error[.!with_se.observed])
        @test all(>(0), with_se.std_error[.!with_se.observed])

        summary = joint_missing_summary(fit)
        @test summary.predictor === :betabinomial
        @test summary.all_rows == length(data.y)
        @test count(==(:x_missing_y_observed), summary.row_state) ==
              count(i -> ismissing(data.success[i]) && !ismissing(data.y[i]), eachindex(data.y))
    end
end

@testset "impute_model BetaBinomial: drmTMB 0.9.0 (58d51ecda9) references on Totoro" begin
    @testset "all 86 responses observed" begin
        data = _bbmi_data()
        fit = _bbmi_fit(data)
        imp = imputed(fit)
        # Data identity first: a mismatch here means the R and Julia datasets differ.
        @test sum(skipmissing(data.success)) == R_REF_SUM_SUCCESS
        @test sum(data.y) ≈ R_REF_SUM_Y rtol = 1e-12
        @test nobs(fit) == R_REF_NOBS
        @test loglik(fit) ≈ R_REF_LOGLIK atol = 1e-6
        @test coef(fit, :mu) ≈ R_REF_COEF_MU atol = 1e-5
        @test coef(fit, :sigma) ≈ R_REF_COEF_SIGMA atol = 1e-5
        @test coef(fit, :mi_cover) ≈ R_REF_COEF_MI_COVER atol = 1e-5
        @test only(coef(fit, :sigma_mi_cover)) ≈ R_REF_SIGMA_MI_COVER atol = 1e-5
        @test imp.model_row == [8, 20, 36, 55, 73]
        @test imp.estimate ≈ R_REF_IMPUTED atol = 1e-5
        @test Float64.(imp.std_error) ≈ R_REF_IMPUTED_SE atol = 1e-5
    end

    @testset "83 responses observed (rows 11, 36 and 64 missing)" begin
        data = _bbmi_data(; miss_y = (11, 36, 64))
        fit = _bbmi_fit(data; response = "include")
        imp = imputed(fit)
        @test nobs(fit) == R_REF_MASK_NOBS
        @test loglik(fit) ≈ R_REF_MASK_LOGLIK atol = 1e-6
        @test coef(fit, :mu) ≈ R_REF_MASK_COEF_MU atol = 1e-5
        @test coef(fit, :sigma) ≈ R_REF_MASK_COEF_SIGMA atol = 1e-5
        @test coef(fit, :mi_cover) ≈ R_REF_MASK_COEF_MI_COVER atol = 1e-5
        @test only(coef(fit, :sigma_mi_cover)) ≈ R_REF_MASK_SIGMA_MI_COVER atol = 1e-5
        @test imp.model_row == [8, 20, 36, 55, 73]
        @test imp.estimate ≈ R_REF_MASK_IMPUTED atol = 1e-5
        @test Float64.(imp.std_error) ≈ R_REF_MASK_IMPUTED_SE atol = 1e-5
    end

    @testset "trials used as a predictor in impute_model (success ~ z + trials)" begin
        data = _bbmi_data()
        spec = DRModels.impute_model(@formula(success ~ z + trials);
                                     family = DRModels.BetaBinomial(), trials = :trials)
        fit = _bbmi_fit(data; spec = spec)
        imp = imputed(fit)
        @test is_converged(fit)
        @test nobs(fit) == R_REF_TRIALS_NOBS
        @test loglik(fit) ≈ R_REF_TRIALS_LOGLIK atol = 1e-6
        @test coef(fit, :mu) ≈ R_REF_TRIALS_COEF_MU atol = 1e-5
        @test coef(fit, :sigma) ≈ R_REF_TRIALS_COEF_SIGMA atol = 1e-5
        @test coef(fit, :mi_cover) ≈ R_REF_TRIALS_COEF_MI_COVER atol = 1e-5
        @test only(coef(fit, :sigma_mi_cover)) ≈ R_REF_TRIALS_SIGMA_MI_COVER atol = 1e-5
        @test imp.model_row == [8, 20, 36, 55, 73]
        @test imp.estimate ≈ R_REF_TRIALS_IMPUTED atol = 1e-5
        @test Float64.(imp.std_error) ≈ R_REF_TRIALS_IMPUTED_SE atol = 1e-5
    end
end
