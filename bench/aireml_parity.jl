# Shared whole-fit measurements for the Gaussian benchmarks (#2065).
# Keep the requested algorithm separate from the route that actually finished.
using DRModels, LinearAlgebra, Random, Statistics

function measure_fit(f, algorithm)
    # Routes fitted without an `algorithm` keyword also take the fast engine by default, so ask here.
    state = DRModels._REMLEngine(algorithm === :lbfgs ? :lbfgs : :fast)
    total = @elapsed fit = DRModels._with_reml_engine(f, state)
    # A call with its own `algorithm = :lbfgs` leaves `state` untouched.
    engine = state.finished === :none && algorithm === :lbfgs ? :lbfgs : state.finished
    return (; total, fit, engine)
end

fastest(trials) = argmin(r -> r.total, trials)

function compare_reml(old, new, expected)
    a, b = fastest(old), fastest(new)
    da, db = diag(a.fit.vcov), diag(b.fit.vcov)
    usable(v) = all(x -> isfinite(x) && x > 0, v)
    se_gap = usable(da) && usable(db) ? maximum(abs, sqrt.(da ./ db) .- 1) : NaN
    ll_gap = b.fit.reml_loglik - a.fit.reml_loglik
    theta_gap = maximum(abs, a.fit.theta .- b.fit.theta)
    # A failed repeat, a fallback or a different optimum is evidence, but
    # cannot support a speed comparison. Keep those rows in the CSV.
    # Require agreement on this native parameterisation in every repeat,
    # including the uncertainty reported to the user.
    function valid(r, engine)
        r.engine === engine && r.fit.converged && isfinite(r.total) && r.total > 0 &&
            usable(diag(r.fit.vcov)) && all(isfinite, r.fit.theta) &&
            abs(r.fit.reml_loglik - a.fit.reml_loglik) <= 1e-6 &&
            maximum(abs, r.fit.theta .- a.fit.theta) <= 1e-6 &&
            maximum(abs, sqrt.(da ./ diag(r.fit.vcov)) .- 1) <= 1e-5
    end
    comparable = usable(da) && all(r -> valid(r, :lbfgs), old) && all(r -> valid(r, expected), new)
    ratio = comparable ? a.total / b.total : NaN
    return (; a, b, ll_gap, theta_gap, se_gap, ratio)
end

# All three methods use exactly the same data. Only the two REML likelihoods
# are comparable. Randomise order within repeats, including the ML control.
function paired_trials(f, expected, repeats, rng)
    modes = ((:REML, :lbfgs), (:REML, :auto), (:ML, :lbfgs))
    runs = [NamedTuple[] for _ in modes]
    for rep in 1:repeats, i in randperm(rng, length(modes))
        method, algorithm = modes[i]
        result = measure_fit(() -> f(method, algorithm), algorithm)
        push!(runs[i], (; result..., rep))
    end
    return (; compare_reml(runs[1], runs[2], expected)..., ml=fastest(runs[3]))
end

function report_ratios(ratios)
    n = count(isfinite, ratios)
    if n != length(ratios)
        println("No aggregate speed ratio. $n of $(length(ratios)) data sets were comparable.")
        return
    end
    l = log.(ratios)
    println("Geometric mean ratio ", round(exp(mean(l)); digits=2))
    if n == 10
        # t quantile for 9 degrees of freedom
        println("Lower 95% limit ", round(exp(mean(l) - 2.262 * std(l) / sqrt(n)); digits=2))
    end
end

# The speed scripts fit constant scales and, for two responses, a shared
# 2x2 covariance. Compare log SDs and *correlations* in both packages.
# The last three native coordinates are log L11, L21 and log L22 of its
# Cholesky factor. Propagate the full covariance, including cov(L21,log L22).
function parity_parameters(fit, predictors, two)
    terms = ["(Intercept)"; predictors]
    labels = two ? ["mu1:" .* terms; "mu2:" .* terms; "sigma1:(Intercept)";
                    "sigma2:(Intercept)"; "rho12"; "log_sd1"; "log_sd2"; "group_cor"] :
                   ["mu:" .* terms; "sigma:(Intercept)"; "log_sd1"]
    theta = fit.theta
    length(theta) == length(labels) || error("unexpected coefficient count for the benchmark formula")
    estimates = copy(theta)
    vars = diag(fit.vcov)
    if two
        i = length(theta) - 3
        rho = tanh(theta[i])
        estimates[i] = rho
        vars[i] *= (1 - rho^2)^2
        b, c = theta[end-1], exp(theta[end])
        sd = hypot(b, c)
        r, t = b / sd, c / sd
        estimates[end-1:end] .= (log(sd), r)
        J = [r/sd t^2; t^2/sd -r*t^2]
        vars[end-1:end] .= diag(J * fit.vcov[end-1:end, end-1:end] * J')
    end
    se = [isfinite(v) && v > 0 ? sqrt(v) : NaN for v in vars]
    return (; labels, estimates, se)
end

function save_parameters(path, result, predictors, two)
    open(path, "w") do io
        println(io, "method,algorithm,term,loglik,estimate,se,finished,converged")
        for (method, algorithm, run) in ((:ML, :lbfgs, result.ml), (:REML, :lbfgs, result.a),
                                         (:REML, :auto, result.b))
            p = parity_parameters(run.fit, predictors, two)
            ll = method === :ML ? loglikelihood(run.fit) : run.fit.reml_loglik
            for j in eachindex(p.labels)
                println(io, join((method, algorithm, p.labels[j], ll, p.estimates[j], p.se[j], run.engine, run.fit.converged), ","))
            end
        end
    end
end
