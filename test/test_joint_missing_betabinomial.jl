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
#   3. a drmTMB reference block.  The R_REF_* constants are PLACEHOLDERS (NaN) until the
#      script in NOTES-r-reference.md has been run on Totoro; until then the R
#      comparisons are reported as skipped, never silently passed.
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

# --- drmTMB reference (PLACEHOLDERS: fill from NOTES-r-reference.md, run on Totoro) ----
# Dataset: _bbmi_data() with the default five missing success counts, `miss_control(predictor = "model")`.
const R_REF_NOBS = 86                                  # nobs(fit)
const R_REF_SUM_SUCCESS = 449                           # sum(dat$success, na.rm = TRUE): data identity check
const R_REF_SUM_Y = 71.2744106074736                                 # sum(dat$y): data identity check
const R_REF_LOGLIK = -19.8061902025628                                # as.numeric(logLik(fit))
const R_REF_COEF_MU = [0.297517870991384, -0.237063192595207, 1.16125461112159]                      # coef(fit, "mu"): (Intercept), z, mi(cover)
const R_REF_COEF_SIGMA = [-3.36642911881892]                   # coef(fit, "sigma"): log residual SD
const R_REF_COEF_MI_COVER = [-0.218341112564385, 0.849829827259102]                # coef(fit, "mi_cover"): logit-mean (Intercept), z
const R_REF_SIGMA_MI_COVER = 0.403387271137742                        # coef(fit, "sigma_mi_cover"): beta-binomial SD (phi = 1 / sigma^2)
const R_REF_IMPUTED = [0.471342160625940, 0.422163958486340, 0.112698412702917, 0.368424551953567, 0.378859313575854]                      # imputed(fit)$estimate, rows 8, 20, 36, 55, 73
const _BBMI_R_READY = !any(isnan, vcat(R_REF_NOBS, R_REF_SUM_SUCCESS, R_REF_SUM_Y, R_REF_LOGLIK, R_REF_COEF_MU,
                                       R_REF_COEF_SIGMA, R_REF_COEF_MI_COVER, R_REF_SIGMA_MI_COVER, R_REF_IMPUTED))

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
    # Observed success above its trial count.
    bad = Union{Missing,Int}[d.success...]; bad[1] = d.trials[1] + 1
    @test occursin("between 0 and the trial count", _bbmi_argmsg(() -> _bbmi_fit(merge(d, (; success = bad)))))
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

@testset "impute_model BetaBinomial: drmTMB reference (R_REF_* placeholders)" begin
    data = _bbmi_data()
    fit = _bbmi_fit(data)
    if _BBMI_R_READY
        # Data identity first: a mismatch here means the R and Julia datasets differ.
        @test sum(skipmissing(data.success)) == R_REF_SUM_SUCCESS
        @test sum(data.y) ≈ R_REF_SUM_Y rtol = 1e-12
        @test nobs(fit) == R_REF_NOBS
        # Both optimisers stop at the same maximum; allow for their different stopping rules.
        @test loglik(fit) ≈ R_REF_LOGLIK rtol = 1e-5
        @test coef(fit, :mu) ≈ R_REF_COEF_MU atol = 5e-3
        @test coef(fit, :sigma) ≈ R_REF_COEF_SIGMA atol = 5e-3
        @test coef(fit, :mi_cover) ≈ R_REF_COEF_MI_COVER atol = 2e-2
        @test coef(fit, :sigma_mi_cover)[1] ≈ R_REF_SIGMA_MI_COVER atol = 2e-2
        @test imputed(fit; se = false).estimate ≈ R_REF_IMPUTED atol = 5e-3
    else
        @info "impute_model BetaBinomial: R_REF_* are placeholders; run the script in NOTES-r-reference.md on Totoro and fill them in"
        @test_skip loglik(fit) ≈ R_REF_LOGLIK
        @test_skip coef(fit, :mu) ≈ R_REF_COEF_MU
        @test_skip coef(fit, :mi_cover) ≈ R_REF_COEF_MI_COVER
        @test_skip imputed(fit; se = false).estimate ≈ R_REF_IMPUTED
    end
end
