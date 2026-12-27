# Standalone: julia --project=. test/test_w39_numerical_parity_intervals.jl
module W39NumericalParity
using DRModels, LinearAlgebra, Logging, Random, Statistics, Test
import Distributions: Normal, Chisq
import ForwardDiff

function fixture(sd, seed=2096)
    rng = MersenneTwister(seed)
    g = repeat(1:10; inner=10)
    x = randn(rng, length(g))
    z = randn(rng, length(g))
    y = 0.4 .+ 0.5 .* x .+ sd .* randn(rng, 10)[g] .+
        exp.(-0.7 .+ 0.2 .* z) .* randn(rng, length(g))
    (; y, x, z, g)
end

const FORM = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ z))
const FIXED = bf(@formula(y ~ x), @formula(sigma ~ z))
const CUTOFF = quantile(Chisq(1), 0.95)
const LR_TOL = 1e-8
const B = 79

# Boundary fits routinely warn about the singular log-SD axis. Check the
# actual status and covariance below, without printing one warning per draw.
mixed(data, method) = with_logger(NullLogger()) do
    drm(FORM, Gaussian(); data, method)
end

function lr(free, constrained)
    delta = 2 * (free - constrained)
    isfinite(delta) && delta >= -LR_TOL || throw(DomainError(delta, "invalid profile LR"))
    max(0.0, delta)
end

# Independent reference. Whiten the data, then solve for the mean at THIS
# covariance. Include the normalising constant for the two mean coefficients in REML.
function dense(data, sd, gamma, method)
    X = hcat(ones(length(data.y)), data.x)
    V = Diagonal(exp.(2 .* (gamma[1] .+ gamma[2] .* data.z))) +
        sd^2 .* (data.g .== data.g')
    C = cholesky(Symmetric(V))
    Xw, yw = C.L \ X, C.L \ data.y
    beta = Xw \ yw
    value = length(yw)*log(2π) + logdet(C) + sum(abs2, yw - Xw*beta)
    if method == :REML
        value += logdet(cholesky(Symmetric(Xw' * Xw))) - size(X, 2)*log(2π)
    end
    (; ll=-value/2, beta, gamma, sd)
end

# A second route to the constrained fit. Each group adds one rank-one
# covariance. Eliminate beta by GLS and solve for the two log-scale terms.
# There is no public fixed-SD REML profile on this route.
function grouped(data, sd, gamma, method)
    X = hcat(ones(length(data.y)), data.x)
    Z = Float64.(data.g .== (1:10)')
    eta = gamma[1] .+ gamma[2] .* data.z
    w = exp.(-2 .* eta)
    denom = 1 .+ sd^2 .* (Z' * w)
    precision(A) = w .* (A - Z * ((sd^2 ./ denom) .* (Z' * (w .* A))))
    info = Symmetric(X' * precision(X))
    beta = info \ (X' * precision(data.y))
    r = data.y - X*beta
    value = length(r)*log(2π) + 2 * sum(eta) + sum(log, denom) + dot(r, precision(r))
    if method == :REML
        value += logdet(info) - size(X, 2)*log(2π)
    end
    (; ll=-value/2, beta, gamma, sd)
end

function constrained(data, sd, method, start)
    loss(g) = -grouped(data, sd, g, method).ll
    g = copy(start)
    for _ in 1:25
        score = ForwardDiff.gradient(loss, g)
        norm(score, Inf) < 1e-7 && return grouped(data, sd, g, method)
        H = cholesky(Symmetric(ForwardDiff.hessian(loss, g)); check=false)
        issuccess(H) || return missing
        step = H \ score
        g -= step / max(1.0, 2 * norm(step))
    end
    missing
end

# Refit the scale independently from a common starting value by central
# differences on the dense objective. Neither fit supplies the other's start.
function dense_profile(data, sd, method)
    g = [-0.7, 0.0]
    f(t) = -dense(data, sd, t, method).ll
    h = 2e-5
    a, b = [h, 0.0], [0.0, h]
    for _ in 1:20
        d = [(f(g+u) - f(g-u))/(2h) for u in (a, b)]
        norm(d, Inf) < 1e-6 && return dense(data, sd, g, method)
        diag = [(f(g+u) - 2 * f(g) + f(g-u))/h^2 for u in (a, b)]
        off = (f(g+a+b) - f(g+a-b) - f(g-a+b) + f(g-a-b))/(4h^2)
        g -= [diag[1] off; off diag[2]] \ d
    end
    error("dense profile did not converge at SD $sd ($method)")
end

# profile_curve takes a symmetric span in standard errors on the log scale.
# At a boundary the plotting code falls back to max(abs(estimate), 1).
function public_ml(fit, sd)
    center = only(coef(fit, :resd))
    se = stderror(fit)[end]
    unit = isfinite(se) && se > 0 ? se : max(abs(center), 1.0)
    span = abs(log(sd) - center) / unit
    curve = profile_curve(fit, length(coef(fit)); npoints=3, span)
    k = log(sd) < center ? 1 : 3
    @test curve.param == :resd
    @test curve.x[k] ≈ log(sd) atol=1e-10
    @test curve.cutoff ≈ CUTOFF
    loglik(fit) - curve.deviance[k]/2
end

function check_likelihood(fit, data, truth, method)
    @test estimation_method(fit) == method
    @test convergence_status(fit) == (truth == 0 ? :boundary : :converged)
    sdhat = re_sd(fit)[:g]
    @test sdhat ≈ exp(only(coef(fit, :resd)))
    zero_fit = drm(FIXED, Gaussian(); data, method)
    @test is_converged(zero_fit)
    ref = dense_profile(data, sdhat, method)
    @test abs(loglik(fit) - ref.ll) <= 1e-6
    @test abs(loglik(fit) - ref.ll)*2 <= LR_TOL
    @test norm(coef(fit, :mu) - ref.beta, Inf) <= 1e-6
    @test norm(coef(fit, :sigma) - ref.gamma, Inf) <= 1e-6
    @test abs(ml_loglik(fit) - dense(data, sdhat, coef(fit, :sigma), :ML).ll) <= 1e-6
    for (i, sd) in enumerate((0.0, 0.05, 0.1, 0.3, sdhat))
        target = dense_profile(data, sd, method)
        fit0 = constrained(data, sd, method, coef(fit, :sigma))
        @test abs(fit0.ll - target.ll) <= 1e-6
        @test norm(fit0.beta - target.beta, Inf) <= 1e-6
        @test norm(fit0.gamma - target.gamma, Inf) <= 1e-6
        ll = if sd == 0
            loglik(zero_fit)
        elseif method == :ML
            public_ml(fit, sd)
        else
            fit0.ll
        end
        if i <= 4
            @test abs(ll - R_LL[(truth, method)][i]) <= 1e-6
        end
        @test abs(ll - target.ll) <= 1e-6
        @test abs((loglik(fit) - ll) - (ref.ll - target.ll)) <= 1e-6
        stat = lr(loglik(fit), fit0.ll)
        if sd == sdhat || (truth == 0 && sd == 0)
            @test stat <= LR_TOL
        end
    end
end

function tail(observed, draws)
    failed = count(ismissing, draws)
    all(isfinite, skipmissing(draws)) || throw(DomainError(draws, "invalid LR draw"))
    hits = count(t -> t >= observed - LR_TOL, skipmissing(draws))
    lo = (1 + hits)/(length(draws) + 1)
    hi = (1 + hits + failed)/(length(draws) + 1)
    decision = lo > 0.05 ? :accept : hi <= 0.05 ? :reject : :unresolved
    (; lo, hi, failed, decision)
end

function invert(grid, decisions)
    components = Tuple{eltype(grid),eltype(grid)}[]
    gaps = grid[findall(==(:unresolved), decisions)]
    for i in eachindex(grid)
        decisions[i] == :accept || continue
        if i == firstindex(grid) || decisions[i-1] != :accept
            push!(components, (grid[i], grid[i]))
        else
            components[end] = (first(components[end]), grid[i])
        end
    end
    (; components, gaps)
end

function responses(data, model, seed)
    rng = MersenneTwister(seed)
    mu = model.beta[1] .+ model.beta[2] .* data.x
    sigma = exp.(model.gamma[1] .+ model.gamma[2] .* data.z)
    mu .+ model.sd .* randn(rng, 10, B)[data.g, :] .+
        sigma .* randn(rng, length(mu), B)
end

function draw_stat(data, sd)
    fit = mixed(data, :ML)
    status = convergence_status(fit)
    status in (:converged, :boundary) && isfinite(loglik(fit)) || return missing
    if isnothing(sd)
        return status == :boundary ? 0.0 : re_sd(fit)[:g]
    end
    null = constrained(data, sd, :ML, coef(fit, :sigma))
    ismissing(null) && return missing
    lr(loglik(fit), null.ll)
end

function check_intervals(fit, data, truth)
    sdhat = re_sd(fit)[:g]
    wald = only(confint(fit; method=:wald, parm=:resd))
    @test wald.scale == :log_sd
    if truth == 0
        @test isnan(wald.lower) && isnan(wald.upper)
    else
        radius = quantile(Normal(), 0.975)*sqrt(vcov(fit)[end,end])
        @test exp(wald.lower) ≈ sdhat*exp(-radius)
        @test exp(wald.upper) ≈ sdhat*exp(radius)
    end
    profile = only(confint(fit; method=:profile, parm=:resd))
    @test profile.scale == :sd
    @test profile.lower == 0 < sdhat < profile.upper
    @test lr(loglik(fit), dense_profile(data, 0.0, :ML).ll) < CUTOFF
    @test abs(lr(loglik(fit), dense_profile(data, profile.upper, :ML).ll) - CUTOFF) <= 1e-6

    free = (; beta=coef(fit, :mu), gamma=coef(fit, :sigma), sd=sdhat)
    Y = responses(data, free, 1970)
    @test Y == responses(data, free, 1970)
    samples = [draw_stat(merge(data, (; y=copy(y))), nothing) for y in eachcol(Y)]
    @test count(ismissing, samples) == 0
    draws = collect(skipmissing(samples))
    percentile = quantile(draws, [0.025, 0.975])
    @test percentile[1] == 0 < percentile[2]
    sorted = sort(draws)
    @test percentile[2] ≈ 0.95 * sorted[77] + 0.05 * sorted[78]
    @test abs(percentile[2] - (truth == 0 ? 0.15346990559 : 0.22033193073)) <= 1e-6

    # Use common innovations but simulate each null from its own nuisance fit.
    grid = sort!(unique([0.0:0.05:0.6; sdhat]))
    results = map(grid) do sd
        null = constrained(data, sd, :ML, free.gamma)
        observed = lr(loglik(fit), null.ll)
        ys = responses(data, null, 2018)
        stats = [draw_stat(merge(data, (; y=copy(y))), sd) for y in eachcol(ys)]
        tail(observed, stats)
    end
    @test all(r -> r.failed == 0, results)
    @test results[findfirst(==(sdhat), grid)].lo == 1.0
    @test last(results).decision == :reject
    inverted = invert(grid, getproperty.(results, :decision))
    @test isempty(inverted.gaps)
    @test any(c -> c[1] <= sdhat <= c[2], inverted.components)
    @test inverted.components == (truth == 0 ? [(0.0, 0.15)] : [(0.05, 0.35)])
    intervals = (; wald=exp.((wald.lower, wald.upper)), profile=(profile.lower, profile.upper),
                 percentile=Tuple(percentile), calibrated=inverted.components)
    @info "W39 ML intervals" truth sdhat intervals
end

# R 4.6.2, stats::optim on the dense Cholesky likelihood. See the design
# note for the calculation. Order is SD = 0, 0.05, 0.1, 0.3.
const R_LL = Dict(
    (0.0, :ML)   => [-69.983897752903, -70.160811907869, -70.738767054120, -75.173837949955],
    (0.0, :REML) => [-74.171506478690, -74.298169996711, -74.744705439484, -78.536800365866],
    (0.1, :ML)   => [-76.073580795587, -75.784426285851, -75.254312620977, -76.546832963207],
    (0.1, :REML) => [-80.123865244637, -79.808156175460, -79.192604053259, -79.904412308208],
)

function check_invariants(truth, method)
    data = fixture(truth)
    fit = mixed(data, method)
    again = mixed(fixture(truth), method)
    @test coef(fit) == coef(again)
    @test loglik(fit) == loglik(again)
    @test convergence_status(fit) == convergence_status(again)
    @test isequal(vcov(fit), vcov(again))
    @test gradient(fit) == gradient(again)
    @test all(isfinite, gradient(fit))
    @test convergence_info(fit).max_gradient <= 0.001
    # On this route gradient(fit) evaluates ML even for a restricted fit.
    # Check the actual optimized scale and log-SD score in both cases.
    score = ForwardDiff.gradient([coef(fit, :sigma); coef(fit, :resd)]) do v
        -grouped(data, exp(v[3]), v[1:2], method).ll
    end
    @test norm(score, Inf) <= 1e-6
    if truth == 0
        # The log-SD gradient vanishes at zero even for a spurious solution.
        # Check the sign of the one-sided derivative in variance units.
        g = coef(fit, :sigma)
        ll0 = grouped(data, 0.0, g, method).ll
        @test (grouped(data, 1e-4, g, method).ll - ll0) / 1e-8 < 0
    end
    if method == :ML
        @test norm(gradient(fit), Inf) <= 1e-6
    end

    sd = re_sd(fit)[:g]
    gamma = coef(fit, :sigma)
    variances = exp.(2 .* (gamma[1] .+ gamma[2] .* data.z))
    V = Diagonal(variances) + sd^2 .* (data.g .== data.g')
    @test isposdef(V)
    active = truth == 0 ? (1:4) : (1:5)
    cov = vcov(fit)[active, active]
    @test all(isfinite, cov)
    @test cov ≈ cov'
    @test isposdef(Symmetric(cov))

    # #1992 motivates comparing dimensionless variance shares after changing
    # units. A response rescaling shifts the ML and REML constants differently.
    c = 3.0
    scaled = mixed(merge(data, (; y=c .* data.y)), method)
    @test convergence_status(scaled) == convergence_status(fit)
    df = length(data.y) - (method == :REML ? 2 : 0)
    @test abs(loglik(scaled) + df*log(c) - loglik(fit)) <= 1e-6
    @test norm(coef(scaled, :mu)/c - coef(fit, :mu), Inf) <= 1e-6
    @test norm(coef(scaled, :sigma) - gamma - [log(c), 0.0], Inf) <= 1e-6
    @test abs(re_sd(scaled)[:g]/c - sd) <= 1e-6
    share(f) = re_sd(f)[:g]^2 / (re_sd(f)[:g]^2 + exp(2coef(f, :sigma)[1]))
    @test abs(share(scaled) - share(fit)) <= 1e-6
    for s in (0.0, 0.05, 0.1, 0.3)
        a = constrained(data, s, method, gamma)
        b = constrained(merge(data, (; y=c .* data.y)), c*s, method, coef(scaled, :sigma))
        @test abs(lr(loglik(fit), a.ll) - lr(loglik(scaled), b.ll)) <= 1e-6
    end
end

function check_fresh_predictions()
    # #2018. The fixed-effect Gaussian with no known variance supplies the
    # zero-variance reference. Extra fresh columns cannot change its predictions.
    i = 1:60
    x = cos.(0.41 .* i)
    z = sin.(0.27 .* i)
    y = 0.4 .+ 0.27 .* x .+ exp.(0.25 .* z) .*
        (0.31 .* sin.(1.2 .* i) .+ 0.29 .* cos.(0.71 .* i))
    fit = drm(FIXED, Gaussian(); data=(; y, x, z))
    known = drm(bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ z)),
                Gaussian(); data=(; y, x, z, v=zeros(length(y))))
    @test is_converged(known)
    @test abs(loglik(known) - loglik(fit)) <= 1e-6
    @test norm(coef(known) - coef(fit), Inf) <= 1e-6
    grid = (; x=[0.25, -0.4, 0.6], z=[-0.1, 0.7, 0.2])
    extra = merge(grid, (; V=[0.01, 0.07, 0.0]))
    @test fitted_distribution(fit, grid).params == fitted_distribution(fit, extra).params
    @test abs(loglik(fit) + 15.855358514797) <= 1e-6
    expected = [0.46587930772280, 0.27821836587907, 0.59596089601456]
    for fresh in (grid, extra)
        @test norm(exceedance(fit, 0.5, fresh) - expected, Inf) <= 1e-6
    end
end

function check_pair_order()
    # #1970. Permute both margins together. The association must not depend on
    # which complete row came first. Keep the row IDs alongside each response.
    d = fixture(0.1)
    b = Int.(d.y .+ randn(MersenneTwister(1970), length(d.y)) .> 0.4)
    function paired(rows)
        data = (; id=collect(rows), x=d.x[rows], y=d.y[rows], b=b[rows])
        gauss = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
        binary = drm(bf(@formula(b ~ x)), DRModels.Binomial(); data)
        association(associate_pairs(gauss, binary; kernel=latent_normal()))
    end
    rows = eachindex(d.y)
    a, bpair = paired(rows), paired(reverse(rows))
    @test a.nobs == bpair.nobs == length(rows)
    @test abs(a.eta - bpair.eta) <= 1e-6
    @test 0 < a.eta < 1
end

@testset "W39 numerical parity and near-zero group SD" begin
    @testset "Calibration decisions and disconnected sets" begin
        # The observed statistic is itself one of 20 ranks. Equality at 0.05 rejects.
        @test tail(1.0, zeros(19)) == (; lo=0.05, hi=0.05, failed=0, decision=:reject)
        @test tail(1.0, [zeros(17); 1.0; prevfloat(1.0)]).lo == 3/20
        @test tail(0.0, zeros(19)).lo == 1
        @test tail(1.0, [zeros(18); missing]) ==
            (; lo=0.05, hi=0.10, failed=1, decision=:unresolved)
        @test tail(1.0, [zeros(38); missing]).decision == :reject
        @test tail(1.0, [ones(18); missing]).decision == :accept
        @test_throws DomainError tail(1.0, [NaN])
        @test_throws DomainError lr(-80.0, -79.999)
        @test lr(-80.0, -80.0 + 1e-12) == 0
        @test invert(0:5, [:accept, :accept, :reject, :accept, :unresolved, :accept]) ==
            (components=[(0,1), (3,3), (5,5)], gaps=[4])
    end
    @testset "A. True SD $truth" for truth in (0.1, 0.0)
        data = fixture(truth)
        @test data == fixture(truth)
        @test length(unique(data.g)) == 10
        for method in (:ML, :REML)
            fit = mixed(data, method)
            check_likelihood(fit, data, truth, method)
            method == :ML && check_intervals(fit, data, truth)
        end
    end
    @testset "B. Response units, row alignment and reproducibility" begin
        for truth in (0.1, 0.0), method in (:ML, :REML)
            check_invariants(truth, method)
        end
        check_fresh_predictions()
        check_pair_order()
    end
end
end
