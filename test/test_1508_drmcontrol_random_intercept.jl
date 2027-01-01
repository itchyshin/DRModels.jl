# #1508 / #1219: `DRMControl(maxit, start, multi_start)` on a model with one ordinary random
# intercept `(1 | g)` on the mean (Gaussian ML and REML, Poisson ML, NegBinomial2, Gamma, Beta,
# LogNormal, Student and Binomial).
# The owner's conditions (22 Dec 2026): the first start of `multi_start` is exactly the default
# fit, an unsupported route refuses before fitting, and a converged start is kept over one
# that did not converge (#1669, #1470).
using DRModels, Test, Random, Statistics, Logging
import Distributions
const _C1508_D = Distributions
const _C1508_O = DRModels.Optim

_c1508_quiet(f) = Logging.with_logger(f, Logging.NullLogger())
_c1508_msg(f) = try
    _c1508_quiet(f); "no error"
catch e
    e isa InterruptException && rethrow()
    (e isa ArgumentError ? "" : "not an ArgumentError: ") * sprint(showerror, e)
end
_c1508_ll(fit) = _c1508_quiet(() -> loglikelihood(fit))
# The fields belong to the L-BFGS search. A REML fit without them uses AI-REML (#2065), which reaches the
# same optimum by other steps, so "the default fit" here is the L-BFGS one.
_c1508_base(kw) = get(kw, :method, :ML) === :REML ? (; kw..., algorithm = :lbfgs) : kw

const _C1508 = let rng = MersenneTwister(20261031)
    G = 14; g = repeat(1:G, inner = 6); n = length(g)
    age = (collect(1:n) .- n / 2) ./ 10
    u = randn(rng, G)
    y = 4.5 .+ 0.3 .* age .+ 0.02 .* age .^ 2 .+ 0.8 .* u[g] .+ exp.(-0.3 .+ 0.1 .* age) .* randn(rng, n)
    x = randn(rng, n); lb = log.(1 .+ rand(rng, n))
    eta = 0.2 .+ 0.25 .* x .+ lb .+ 0.6 .* u[g]
    yp = Float64.([rand(rng, _C1508_D.Poisson(exp(e))) for e in eta])
    yn = Float64.([rand(rng, _C1508_D.NegativeBinomial(2.0, 2.0 / (2.0 + exp(e + 0.3)))) for e in eta])
    w = 0.5 .+ rand(rng, n)
    mu = exp.(eta); p = 1 ./ (1 .+ exp.(-(eta .- 0.5)))
    ypos = [rand(rng, _C1508_D.Gamma(4.0, m / 4.0)) for m in mu]
    yprop = clamp.([rand(rng, _C1508_D.Beta(8q, 8(1 - q))) for q in p], 1e-4, 1 - 1e-4)
    ytail = 1.0 .+ 0.4 .* x .+ 0.7 .* u[g] .+ 0.5 .* rand(rng, _C1508_D.TDist(3.0), n)
    succ = Float64.([rand(rng, _C1508_D.Binomial(6, q)) for q in p]); fail = 6 .- succ
    (; y, age, x, lb, yp, yn, Seed = string.(g), w, ypos, yprop, ytail, succ, fail)
end

# (label, family, formula, extra keywords): the routes that honour the fields
_c1508_routes() = [
    ("Gaussian ML", Gaussian(), bf(@formula(y ~ age + age^2 + (1 | Seed)), @formula(sigma ~ age)), (;)),
    ("Gaussian REML", Gaussian(), bf(@formula(y ~ age + age^2 + (1 | Seed)), @formula(sigma ~ age)), (; method = :REML)),
    ("Gaussian ML with weights", Gaussian(), bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ 1)), (; weights = _C1508.w)),
    ("Poisson", Poisson(), bf(@formula(yp ~ 1 + x + offset(lb) + (1 | Seed))), (;)),
    ("Poisson with weights", Poisson(), bf(@formula(yp ~ 1 + x + (1 | Seed))), (; weights = _C1508.w)),
    ("NegBinomial2", NegBinomial2(), bf(@formula(yn ~ 1 + x + offset(lb) + (1 | Seed)), @formula(sigma ~ 1)), (;)),
    # no overdispersion: the default fit runs its interior refit (#1069), and so must start 1
    ("NegBinomial2 at the Poisson limit", NegBinomial2(), bf(@formula(yp ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1)), (;)),
    ("Gamma", Gamma(), bf(@formula(ypos ~ 1 + x + (1 | Seed)), @formula(sigma ~ x)), (;)),
    ("Beta", Beta(), bf(@formula(yprop ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1)), (;)),
    ("LogNormal", LogNormal(), bf(@formula(ypos ~ 1 + x + offset(lb) + (1 | Seed)), @formula(sigma ~ 1)), (;)),
    ("Student", Student(), bf(@formula(ytail ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1), @formula(nu ~ 1)), (;)),
    ("Binomial", Binomial(), bf(@formula(cbind(succ, fail) ~ 1 + x + (1 | Seed))), (;)),
    ("Binomial probit", Binomial(link = :probit), bf(@formula(cbind(succ, fail) ~ 1 + x + (1 | Seed))), (;)),
]

@testset "#1508 DRMControl on one random intercept" begin
    @testset "multi_start: start 1 is the default fit ($lab)" for (lab, fam, f, kw) in _c1508_routes()
        base = _c1508_quiet(() -> drm(f, fam; data = _C1508, _c1508_base(kw)...))
        ms = _c1508_quiet(() -> drm(f, fam; data = _C1508, control = DRMControl(multi_start = 4), kw...))
        info = control_info(ms)
        @test length(info.start_logliks) == 4 && all(isfinite, info.start_logliks)
        @test length(info.optimizer_runs) == 4
        @test all(r -> r.stage === :start && r.method === :lbfgs, info.optimizer_runs)
        @test info.actual_optimizer === :lbfgs
        # The first start is the default fit, restart or refit included. On the Gaussian routes
        # its recorded log-likelihood equals the default fit's to the last bit. On the other
        # routes that score is evaluated once more at the minimiser, with the
        # quadrature's warm-start cache in another state, so the last digits can differ; the
        # exact checks for those routes are the `kept_start == 1` block below and the
        # `maxit = 5000` check in the next testset.
        if fam isa Gaussian
            @test info.start_logliks[1] == _c1508_ll(base)
        else
            @test isapprox(info.start_logliks[1], _c1508_ll(base); atol = 1e-9)
        end
        @test 1 <= info.kept_start <= 4
        # a converged default fit is replaced only by a start that is at least as good
        @test base.converged && ms.converged
        @test _c1508_ll(ms) >= _c1508_ll(base)
        @test info.start_logliks[info.kept_start] == maximum(info.start_logliks)
        if info.kept_start == 1          # then nothing at all differs from the default fit
            @test ms.theta == base.theta
            @test isequal(ms.vcov, base.vcov)
            @test ms.loglik == base.loglik
        end
        # same seed, same fit
        ms2 = _c1508_quiet(() -> drm(f, fam; data = _C1508, control = DRMControl(multi_start = 4), kw...))
        @test ms2.theta == ms.theta && control_info(ms2).start_logliks == info.start_logliks
        @test info.weights == get(kw, :weights, nothing)
    end

    @testset "maxit and start ($lab)" for (lab, fam, f, kw) in _c1508_routes()
        base = _c1508_quiet(() -> drm(f, fam; data = _C1508, _c1508_base(kw)...))
        capped = _c1508_quiet(() -> drm(f, fam; data = _C1508, control = DRMControl(maxit = 1), kw...))
        @test !capped.converged
        @test only(control_info(capped).optimizer_runs).iterations <= 1
        @test only(control_info(capped).optimizer_runs).maxit == 1
        @test _c1508_ll(capped) < _c1508_ll(base)
        # a cap that does not bind changes nothing (at the Poisson limit a requested cap
        # skips the interior refit, as on the fixed-effect route, so that case is left out)
        if !occursin("Poisson limit", lab)
            roomy = _c1508_quiet(() -> drm(f, fam; data = _C1508, control = DRMControl(maxit = 5000), kw...))
            @test roomy.theta == base.theta
        end
        # started at the optimum, the fit stays there
        st = _c1508_quiet(() -> drm(f, fam; data = _C1508, control = DRMControl(start = base.theta), kw...))
        @test only(control_info(st).optimizer_runs).start == Tuple(base.theta)
        @test isapprox(_c1508_ll(st), _c1508_ll(base); atol = 1e-8)
        # a `start` of the wrong length is named
        @test occursin("`start` has 1 values", _c1508_msg(() ->
            drm(f, fam; data = _C1508, control = DRMControl(start = [1.0]), kw...)))
    end

    @testset "Student: start 1 includes the second start of the default fit (#937)" begin
        # lme4's sleepstudy: the first run slides to the normal limit (logLik -891.91) and the second
        # start finds the heavy-tailed optimum (-887.51), so leaving it out of start 1 shows here.
        lines = [replace.(split(l, ','), '"' => "") for l in
                 readlines(joinpath(@__DIR__, "fixtures", "lme4", "sleepstudy.csv"))]
        col(name) = (j = findfirst(==(name), lines[1]); [String(l[j]) for l in lines[2:end]])
        sleep = (; Reaction = parse.(Float64, col("Reaction")), Days = parse.(Float64, col("Days")),
                   Subject = col("Subject"))
        f = bf(@formula(Reaction ~ Days + (1 | Subject)), @formula(sigma ~ Days), @formula(nu ~ 1))
        base = _c1508_quiet(() -> drm(f, Student(); data = sleep))
        @test _c1508_ll(base) > -887.6
        ms = _c1508_quiet(() -> drm(f, Student(); data = sleep, control = DRMControl(multi_start = 2)))
        @test isapprox(control_info(ms).start_logliks[1], _c1508_ll(base); atol = 1e-9)
        @test control_info(ms).kept_start != 1 || ms.theta == base.theta
        # a requested cap is honoured: one run, no second start
        capped = _c1508_quiet(() -> drm(f, Student(); data = sleep, control = DRMControl(maxit = 2)))
        @test only(control_info(capped).optimizer_runs).iterations <= 2
        @test _c1508_ll(capped) < _c1508_ll(base)
    end

    @testset "rows with a missing response" begin
        y = Vector{Union{Missing,Float64}}(_C1508.ypos); y[[4, 20]] .= missing
        d = merge(_C1508, (; ypos = y))
        f = bf(@formula(ypos ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1))
        base = _c1508_quiet(() -> drm(f, Gamma(); data = d))
        ms = _c1508_quiet(() -> drm(f, Gamma(); data = d, control = DRMControl(multi_start = 2)))
        @test ms.nobs == base.nobs == length(y) - 2
        @test length(control_info(ms).start_logliks) == 2
        @test isapprox(control_info(ms).start_logliks[1], _c1508_ll(base); atol = 1e-9)
    end

    # The default Gaussian ML fit of a response with SD outside 0.01 to 100 runs on y / sd(y)
    # and is mapped back (#936). The fields run on the same rescaled response, so start 1 is
    # still the default fit. REML is not rescaled, by default or with the fields.
    @testset "response far from unit scale: y * $sc, $meth" for sc in (1e6, 1e-6), meth in (:ML, :REML)
        d = merge(_C1508, (; y = _C1508.y .* sc))
        # No `age^2` here: a function term takes the default fit off the rescaled route.
        f = bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ age))
        kw = meth === :ML ? (;) : (; method = :REML)
        # the ML default call of this model is on the rescaled route, so the checks below bite
        @test (DRModels._y_rescale_plan(f, Gaussian(), (; data = d, kw...), (:data, :g_tol)) !== nothing) ==
              (meth === :ML)
        fit(; c...) = _c1508_quiet(() -> drm(f, Gaussian(); data = d, kw..., c...))
        base = _c1508_quiet(() -> drm(f, Gaussian(); data = d, _c1508_base(kw)...))
        @test base.converged
        # multi_start: start 1 is the default fit
        ms = fit(control = DRMControl(multi_start = 4))
        info = control_info(ms)
        @test length(info.start_logliks) == 4 && length(info.optimizer_runs) == 4
        @test info.start_logliks[1] == _c1508_ll(base)
        @test ms.converged && _c1508_ll(ms) >= _c1508_ll(base)
        @test _c1508_ll(ms) == info.start_logliks[info.kept_start] == maximum(info.start_logliks)
        @test all(r -> -r.objective == info.start_logliks[r.start_index], info.optimizer_runs)
        if info.kept_start == 1
            @test ms.theta == base.theta && isequal(ms.vcov, base.vcov) && ms.loglik == base.loglik
        end
        # the recorded starts are on the scale of the data: start 1 is the fitter's own
        # start, whose intercept is close to the fitted one
        @test isapprox(info.optimizer_runs[1].start[1], base.theta[1]; rtol = 0.5)
        @test info.optimizer_runs[2].start != info.optimizer_runs[1].start
        # one start with a cap that does not bind is start 1 alone: the default fit, bit for bit
        roomy = fit(control = DRMControl(maxit = 5000))
        @test roomy.theta == base.theta && isequal(roomy.vcov, base.vcov) && roomy.loglik == base.loglik
        @test roomy.converged
        @test isequal(roomy.means, base.means) && isequal(roomy.ranef, base.ranef)
        # a user `start` is on the scale of the data and is recorded as given
        st = fit(control = DRMControl(start = base.theta))
        @test only(control_info(st).optimizer_runs).start == Tuple(base.theta)
        @test isapprox(_c1508_ll(st), _c1508_ll(base); atol = 1e-8)
        @test isapprox(st.theta, base.theta; rtol = 1e-6)
        # one step from the optimum stays there, so `start` was read on the right scale
        st1 = fit(control = DRMControl(start = base.theta, maxit = 1))
        @test isapprox(_c1508_ll(st1), _c1508_ll(base); atol = 1e-6)
        # and a start away from the optimum, given on the scale of the data, reaches it
        far = copy(base.theta); far[1] *= 0.8; far[end] += 0.3
        st2 = fit(control = DRMControl(start = far))
        @test only(control_info(st2).optimizer_runs).start == Tuple(far)
        @test st2.converged && isapprox(_c1508_ll(st2), _c1508_ll(base); atol = 1e-6)
    end

    @testset "response far from unit scale: a fit that cannot be mapped back" begin
        # Without a sigma intercept the default call fits y / sd(y), cannot map the result
        # back, and fits the original response. The fields follow the same two steps, and the
        # record holds the second fit only.
        d = merge(_C1508, (; y = _C1508.y .* 1e6))
        f = bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ 0 + age))
        base = _c1508_quiet(() -> drm(f, Gaussian(); data = d))
        ms = _c1508_quiet(() -> drm(f, Gaussian(); data = d, control = DRMControl(multi_start = 3)))
        info = control_info(ms)
        @test length(info.start_logliks) == 3 && length(info.optimizer_runs) == 3
        @test info.start_logliks[1] == _c1508_ll(base)
        roomy = _c1508_quiet(() -> drm(f, Gaussian(); data = d, control = DRMControl(maxit = 5000)))
        @test roomy.theta == base.theta
        st = _c1508_quiet(() -> drm(f, Gaussian(); data = d, control = DRMControl(start = base.theta)))
        @test only(control_info(st).optimizer_runs).start == Tuple(base.theta)
        @test isapprox(_c1508_ll(st), _c1508_ll(base); atol = 1e-6 * (1 + abs(_c1508_ll(base))))
    end

    @testset "a converged start is kept over one that did not converge (#1669)" begin
        # Two basins: the global minimum 0 at -2 and a local minimum 1 at +2. Start 1 (the
        # route's own procedure) stops unconverged at -1.5, objective 0.25. The other start
        # converges in the local basin, objective 1. Lowest-objective alone would keep start 1.
        f(x) = x[1] < 0 ? (x[1] + 2)^2 : (x[1] - 2)^2 + 1
        low = _C1508_O.optimize(f, [-1.5], _C1508_O.LBFGS(), _C1508_O.Options(iterations = 0))
        @test !_C1508_O.converged(low) && f(_C1508_O.minimizer(low)) == 0.25
        pick(; converged) = begin
            scope = DRModels._ControlScope(DRMControl(multi_start = 2, jitter = 0.01), nothing, nothing,
                                           false, false, false, Float64[], 0, NamedTuple[], :none)
            res = task_local_storage(DRModels._CTL_KEY, scope) do
                DRModels._ctl_optimize_nll(f, [2.0]; g_tol = 1e-8, converged = converged,
                                           first_run = (x0, opts, method) -> low)
            end
            scope, res
        end
        for rule in (nothing, _C1508_O.converged)      # the unit-free rule, and a route's own
            scope, res = pick(converged = rule)
            @test scope.start_nll[1] == 0.25 && isapprox(scope.start_nll[2], 1.0; atol = 1e-10)
            @test scope.kept == 2
            @test scope.used_optim
            @test isapprox(only(_C1508_O.minimizer(res)), 2.0; atol = 1e-6)
        end
        # a real fit: no start converges under `maxit = 1`, so the lowest objective is kept
        fam, frm = Gaussian(), bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ 1))
        m = _c1508_quiet(() -> drm(frm, fam; data = _C1508, control = DRMControl(multi_start = 3, maxit = 1)))
        info = control_info(m)
        @test !m.converged
        @test info.start_logliks[info.kept_start] == maximum(filter(isfinite, info.start_logliks))
    end

    @testset "the warm-start cache of a quadrature route" begin
        # An objective that, like the adaptive-quadrature marginal, keeps state between calls:
        # `cache[1]` counts the evaluations since it was last zeroed.
        cache = zeros(1, 1); total = Ref(0); begins = Int[]
        nll(x) = (cache[1] == 0 && push!(begins, total[]); total[] += 1; cache[1] += 1; (x[1] - 3)^2)
        scope = DRModels._ControlScope(DRMControl(multi_start = 3), nothing, nothing, false,
                                       false, false, Float64[], 0, NamedTuple[], :none)
        left1 = Ref(-1.0)
        task_local_storage(DRModels._CTL_KEY, scope) do
            DRModels._ctl_optimize_nll(nll, [3.0]; g_tol = 1e-8, cache = cache,
                first_run = (x0, opts, method) -> begin
                    r = _C1508_O.optimize(nll, x0, method, opts; autodiff = :forward)
                    left1[] = cache[1]
                    r
                end)
        end
        @test scope.kept == 1                 # start 1 sits on the minimum, objective exactly 0
        @test length(begins) == 3             # each of the three starts began from a zeroed cache
        @test cache[1] == left1[] > 0         # and the cache is back to what the kept start left
        @test total[] > left1[]
        # without the fields, the call is the route's original one and the cache is not touched
        cache .= 7.0
        plain = DRModels._ctl_optimize_nll(x -> (x[1] - 3)^2, [0.0]; g_tol = 1e-8, cache = cache)
        @test all(==(7.0), cache)
        @test isapprox(only(_C1508_O.minimizer(plain)), 3.0; atol = 1e-6)
    end

    @testset "refused before fitting" begin
        c2 = DRMControl(multi_start = 2)
        # a response no route can fit: reaching the fitter would raise another error
        n = length(_C1508.y)
        bad = merge(_C1508, (; yp = fill(-1.5, n), yn = fill(-1.5, n), y = fill(NaN, n),
                             ypos = fill(-1.5, n), yprop = fill(-1.5, n), ytail = fill(NaN, n),
                             succ = fill(-1.5, n)))
        fg = bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ 1))
        fp = bf(@formula(yp ~ 1 + x + (1 | Seed)))
        fn = bf(@formula(yn ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1))
        @testset "shapes without the fields" begin
            for (fam, f) in (
                    (Gaussian(), bf(@formula(y ~ age + (1 + age | Seed)), @formula(sigma ~ 1))),
                    (Gaussian(), bf(@formula(y ~ age + (0 + age | Seed)), @formula(sigma ~ 1))),
                    (Gaussian(), bf(@formula(y ~ age + (1 | Seed) + (1 | x)), @formula(sigma ~ 1))),
                    (Gaussian(), bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ 1 + (1 | Seed)))),
                    (Gaussian(), bf(@formula(y ~ age + meta_V(w)), @formula(sigma ~ 1))),
                    (Poisson(), bf(@formula(yp ~ 1 + x + (1 + x | Seed)))),
                    (NegBinomial2(), bf(@formula(yn ~ 1 + x + (1 | Seed) + (1 | age)), @formula(sigma ~ 1))),
                    (Gamma(), bf(@formula(ypos ~ 1 + x + (1 + x | Seed)), @formula(sigma ~ 1))),
                    (LogNormal(), bf(@formula(ypos ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1 + (1 | Seed)))),
                    (Student(), bf(@formula(ytail ~ 1 + x + (0 + x | Seed)), @formula(sigma ~ 1))),
                    (Binomial(), bf(@formula(cbind(succ, fail) ~ 1 + x + (1 | Seed) + (1 | age)))),
                    (BetaBinomial(), bf(@formula(cbind(succ, fail) ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1))),
                    (Tweedie(), bf(@formula(ypos ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1), @formula(nu ~ 1))))
                for ctl in (c2, DRMControl(maxit = 10), DRMControl(start = [0.0]))
                    m = _c1508_msg(() -> drm(f, fam; data = bad, control = ctl))
                    @test occursin("refused before it started", m)
                    @test occursin("#1219", m) && occursin("one random intercept `(1 | g)`", m)
                    @test occursin("drm_control(multi_start", m)
                end
            end
        end
        @testset "keywords that select another fitter" begin
            for (fam, f, kw) in (
                    (Poisson(), fp, (; marginal = :AGHQ)), (Poisson(), fp, (; marginal = :VA)),
                    (Poisson(), fp, (; marginal = :Laplace)), (Poisson(), fp, (; nAGQ = 7)),
                    (Poisson(), fp, (; method = :REML)),
                    (NegBinomial2(), fn, (; marginal = :Laplace)), (NegBinomial2(), fn, (; marginal = :VA)),
                    ((fam, f, (; marginal = m)) for (fam, f, ms) in (
                        (Gamma(), bf(@formula(ypos ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1)), (:Laplace, :VA)),
                        (Beta(), bf(@formula(yprop ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1)), (:Laplace, :VA)),
                        (LogNormal(), bf(@formula(ypos ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1)), (:Laplace,)),
                        (Student(), bf(@formula(ytail ~ 1 + x + (1 | Seed)), @formula(sigma ~ 1)), (:Laplace,)),
                        (Binomial(), bf(@formula(cbind(succ, fail) ~ 1 + x + (1 | Seed))), (:Laplace, :VA)))
                        for m in ms)...,
                    (Gaussian(), fg, (; algorithm = :sparse)), (Gaussian(), fg, (; algorithm = :em)),
                    (Gaussian(), fg, (; sparse = true)))
                for ctl in (c2, DRMControl(maxit = 10))
                    m = _c1508_msg(() -> drm(f, fam; data = bad, control = ctl, kw...))
                    @test occursin("refused before it started", m)
                    @test occursin("default fitting route only (#1219)", m)
                end
                # the same keyword without the fields is not this refusal
                @test !occursin("default fitting route only", _c1508_msg(() -> drm(f, fam; data = bad, kw...)))
            end
        end
        @testset "an explicit optimizer with the fields, and weights on a shape without them" begin
            good = _C1508
            @test occursin("refused before it started", _c1508_msg(() ->
                drm(fg, Gaussian(); data = bad, control = DRMControl(optimizer = :bfgs, multi_start = 2))))
            @test occursin("refused before it started", _c1508_msg(() ->
                drm(fn, NegBinomial2(); data = bad, weights = good.w, control = c2)))
            @test occursin("refused before it started", _c1508_msg(() ->
                drm(fg, Gaussian(); data = bad, control = DRMControl(maxit = 10, seed = 3))))
            # `priors` on the same `(1 | g)` model: the fields stay refused there
            pr = drm_priors(drm_prior_normal(dpar = "mu", coef = "age", mean = 0.2, sd = 2))
            for ctl in (c2, DRMControl(maxit = 10), DRMControl(start = zeros(4)))
                @test occursin("default fitting route only (#1219)", _c1508_msg(() ->
                    drm(fg, Gaussian(); data = good, priors = pr, control = ctl)))
            end
        end
    end

    @testset "fixed-effect routes and the default control are untouched" begin
        f = bf(@formula(y ~ age + (1 | Seed)), @formula(sigma ~ 1))
        base = drm(f, Gaussian(); data = _C1508)
        dflt = drm(f, Gaussian(); data = _C1508, control = DRMControl())
        @test dflt.theta == base.theta && isequal(dflt.vcov, base.vcov)
        @test isempty(control_info(dflt).start_logliks) && control_info(dflt).kept_start == 0
        ff = bf(@formula(yp ~ 1 + x))
        @test length(control_info(drm(ff, Poisson(); data = _C1508, marginal = :LA,
                                      control = DRMControl(multi_start = 2))).start_logliks) == 2
    end
end
