# Shared by test_drm2230_zeroonebeta_correlated_slope.jl and
# test_drm2230_gamma_correlated_slope_sd.jl. The reference numbers are the output of
# fixtures/drm2230/generate.R, run with drmTMB at the merge of itchyshin/drmTMB#2230 (a16ca173).
using DRModels, Test, DelimitedFiles, LinearAlgebra, Random, Statistics
import ForwardDiff

module DRM2230
using DRModels, DelimitedFiles
const DIR = joinpath(@__DIR__, "fixtures", "drm2230")
const REF = first(readdlm(joinpath(DIR, "r_reference.csv"), ','; header = true))

ref(case, quantity) = Float64[r[4] for r in eachrow(REF) if r[1] == case && r[2] == quantity]

function data(name, size)
    d = first(readdlm(joinpath(DIR, "$(name)_$size.csv"), ','; header = true))
    return (; y = Float64.(d[:, 1]), x = Float64.(d[:, 2]), w = Float64.(d[:, 3]), id = Int.(d[:, 4]))
end

const MU = @formula(y ~ x + (1 + x | id))
const SD0 = @formula(sd(id, coef(intercept)) ~ w)
const SD1 = @formula(sd(id, coef(x)) ~ w)
form(kind) = kind == "plain" ? bf(MU, @formula(sigma ~ 1)) :
             kind == "slope" ? bf(MU, @formula(sigma ~ 1), SD1) : bf(MU, @formula(sigma ~ 1), SD0, SD1)

# R's parameter vector in the Julia order. With only a slope formula the intercept keeps `log_sd_mu`.
function theta(case, tag)
    r(q) = ref(case, "$tag:$q")
    modelled, constant = r("beta_sd_mu"), r("log_sd_mu")
    return [r("beta_mu"); r("beta_sigma"); r("beta_zoi"); r("beta_coi"); constant; modelled; r("eta_cor_mu")[1]]
end

# Penalised negative log joint at given u (2 x G), with the normal constants R's `dnorm` keeps.
function joint(nll, theta, u)
    eta0, aux, sds, rho = DRModels._cslope_unpack(nll, theta)
    G = length(nll.members)
    return G * log(2pi) + sum(1:G) do g
        first(DRModels._cslope_group(nll.fam, nll.y, nll.x, eta0, aux, nll.members[g],
                                     sds[1][g], sds[2][g], rho, u[1, g], u[2, g]))
    end
end

# The Laplace value with the Fisher weights in place of the observed ones.
function fisher_laplace(nll, theta)
    eta0, aux, sds, rho = DRModels._cslope_unpack(nll, theta)
    _, _, u = DRModels._cslope_evaluate(nll, theta)
    return sum(eachindex(nll.members)) do g
        f, _, _, _, hE = DRModels._cslope_group(nll.fam, nll.y, nll.x, eta0, aux, nll.members[g],
                                                sds[1][g], sds[2][g], rho, u[1, g], u[2, g])
        f + log(DRModels._cslope_det(hE)) / 2
    end
end
end

function drm2230_parity(name, fam)
    @testset "logLik parity with drmTMB at one node: $kind" for kind in ("plain", "slope", "both")
        case = "$name-small-$kind"
        fit = drm(DRM2230.form(kind), fam; data = DRM2230.data(name, "small"), marginal = :Laplace, se = false)
        at_opt, at_off = DRM2230.theta(case, "opt"), DRM2230.theta(case, "off")
        @test fit.nll(at_opt) ≈ only(DRM2230.ref(case, "opt:nll")) atol = 1e-8 rtol = 0
        @test fit.nll(at_off) ≈ only(DRM2230.ref(case, "off:nll")) atol = 1e-8 rtol = 0
        @test fit.loglik ≈ only(DRM2230.ref(case, "opt:logLik")) atol = 1e-8 rtol = 0
        @test fit.marginal === :Laplace
        @test all(iszero, fit.scales[:inner_status])

        # The comparison sees a dropped and a sign-flipped correlation, in the Laplace value ...
        target = only(DRM2230.ref(case, "off:nll"))
        @test abs(fit.nll([at_off[1:end-1]; 0.0]) - target) > 1e-3
        @test abs(fit.nll([at_off[1:end-1]; -at_off[end]]) - target) > 1e-3
        # ... and in the joint density at fixed u.
        G = length(fit.nll.members)
        u = permutedims(reshape(DRM2230.ref(case, "joint:u_mu"), G, 2))
        joint_r = only(DRM2230.ref(case, "joint:nll"))
        @test DRM2230.joint(fit.nll, at_off, u) ≈ joint_r atol = 1e-8 rtol = 0
        @test abs(DRM2230.joint(fit.nll, [at_off[1:end-1]; 0.0], u) - joint_r) > 1e-3
        @test abs(DRM2230.joint(fit.nll, [at_off[1:end-1]; -at_off[end]], u) - joint_r) > 1e-3

        # Fisher weights are a different objective, so parity needs the observed ones.
        @test abs(DRM2230.fisher_laplace(fit.nll, at_off) - target) > 1e-4

        # The gradient the optimiser uses is the derivative of the objective.
        g = ForwardDiff.gradient(fit.nll, at_off)
        fd = map(eachindex(at_off)) do k
            e = zeros(length(at_off)); e[k] = 1e-5
            (fit.nll(at_off .+ e) - fit.nll(at_off .- e)) / 2e-5
        end
        @test g ≈ fd atol = 1e-6
    end
end

function drm2230_recovery(name, fam)
    @testset "recovery at true rho = 0.45 and agreement with drmTMB" begin
        case = "$name-large-slope"
        dat = DRM2230.data(name, "large")
        fit = drm(DRM2230.form("slope"), fam; data = dat)
        rho = only(fit.scales[:rho_mu_re])
        @test fit.converged
        @test 0.40 <= rho <= 0.48
        @test rho ≈ only(DRM2230.ref(case, "opt:rho_mu_re")) atol = 1e-6
        @test only(fit.scales[:eta_cor_mu]) ≈ DRM2230.ref(case, "opt:eta_cor_mu")[1] atol = 1e-6
        @test rho == 0.99999999 * tanh(only(fit.scales[:eta_cor_mu]))
        @test fit.loglik ≈ only(DRM2230.ref(case, "opt:logLik")) atol = 1e-8 rtol = 0
        @test fit.theta ≈ DRM2230.theta(case, "opt") atol = 1e-6
        @test all(isfinite, stderror(fit))

        # The slope SD formula, truth exp(log(0.45) + 0.4 w), predicted at new group values.
        slope_block = only(p for (p, _) in fit.blocks if startswith(String(p), "sdtarget_"))
        a = coef(fit, slope_block)
        @test abs(a[1] - log(0.45)) < 0.3
        @test abs(a[2] - 0.4) < 0.25
        new = (; y = [0.5, 0.5], x = [0.0, 0.0], w = [-1.0, 1.0], id = [1, 2])
        @test predict_parameters(fit, new)[slope_block] ≈ exp.(a[1] .+ [-1.0, 1.0] .* a[2]) atol = 1e-10
        # The per-group SDs vary, so no single SD or covariance is reported.
        @test_throws ArgumentError re_sd(fit)
        @test_throws ArgumentError vc(fit)
        # sigma() stays the residual scale: none of the new records leaks into it.
        intercept_only = drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1)), fam; data = dat, se = false)
        shape(s) = s isa AbstractDict ? Set(keys(s)) : size(s)
        @test shape(sigma(fit)) == shape(sigma(intercept_only))

        # Conditional fitted values use the modes and are closer to the data than the population ones.
        @test sum(abs2, residuals(fit)) < sum(abs2, residuals(fit; re = :zero))

        # New random effects carry the fitted correlation: per-group least squares over many draws.
        rng = MersenneTwister(5)
        sim = DRModels._marginal_simulator(fit, dat)
        rows = [findall(==(g), dat.id) for g in unique(dat.id) if dat.w[findfirst(==(g), dat.id)] > 0]
        lines = reduce(hcat, map(1:20) do _
            y = sim(rng)
            reduce(hcat, map(rows) do i
                keep = name == "gamma" ? i : filter(k -> 0 < y[k] < 1, i)
                z = name == "gamma" ? log.(y[keep]) : log.(y[keep] ./ (1 .- y[keep]))
                hcat(ones(length(keep)), dat.x[keep]) \ z
            end)
        end)
        @test cor(lines[1, :], lines[2, :]) > 0.2
    end
end

function drm2230_layout(name, fam)
    @testset "constant SDs, accessors and row order" begin
        dat = DRM2230.data(name, "small")
        plain = drm(DRM2230.form("plain"), fam; data = dat, marginal = :Laplace)
        constant = drm(bf(DRM2230.MU, @formula(sigma ~ 1), @formula(sd(id, coef(intercept)) ~ 1),
                          @formula(sd(id, coef(x)) ~ 1)), fam; data = dat)
        @test constant.loglik ≈ plain.loglik atol = 1e-6
        sds, rho = exp.(plain.theta[end-2:end-1]), only(plain.scales[:rho_mu_re])
        @test vc(plain)[:id] ≈ [sds[1]^2 rho*prod(sds); rho*prod(sds) sds[2]^2]
        @test re_sd(plain)[:id_intercept] ≈ sds[1]
        @test re_sd(plain)[:id_slope] ≈ sds[2]
        if name == "gamma"     # `sd(.) ~ 1` twice is still one covariance matrix
            @test vc(constant)[:id] ≈ vc(plain)[:id] atol = 1e-5
        end

        # Shuffled rows and text labels: same objective, so groups and SD rows stay aligned.
        p = randperm(MersenneTwister(1), length(dat.y))
        shuffled = (; y = dat.y[p], x = dat.x[p], w = dat.w[p], id = string.("g", dat.id[p]))
        fit = drm(DRM2230.form("both"), fam; data = shuffled, se = false)
        at_off = DRM2230.theta("$name-small-both", "off")
        @test fit.nll(at_off) ≈ only(DRM2230.ref("$name-small-both", "off:nll")) atol = 1e-8 rtol = 0
    end
end

function drm2230_refusals(name, fam)
    @testset "refusals" begin
        d = DRM2230.data(name, "small")
        n = length(d.y)
        dat = merge(d, (; x2 = d.x .^ 2, h = repeat(1:4, n ÷ 4), line = d.id))
        s1 = @formula(sigma ~ 1)
        K = Matrix(1.0I, 8, 8)
        refused(what, f; data = dat, kw...) = begin
            err = try
                drm(f, fam; data, marginal = :Laplace, kw...); nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin(what, sprint(showerror, err))
        end
        refused("covariance label", bf(@formula(y ~ x + (1 + x | p | id)), s1))
        refused("exactly one slope", bf(@formula(y ~ x + (1 + x + x2 | id)), s1))
        refused("only random-effect term", bf(@formula(y ~ x + (1 + x | id) + (1 | h)), s1))
        refused("structured random effect", bf(@formula(y ~ x + (1 + x | id) + relmat(1 | line)), s1); K)
        refused("random effect on `sigma`", bf(DRM2230.MU, @formula(sigma ~ 1 + (1 | h))))
        if fam isa ZeroOneBeta
            refused("random effect on `zoi`", bf(DRM2230.MU, s1, @formula(zoi ~ 1 + (1 | h))))
            refused("random effect on `coi`", bf(DRM2230.MU, s1, @formula(coi ~ 1 + (1 | h))))
        end
        refused("REML", DRM2230.form("plain"); method = :REML)
        refused("REML", DRM2230.form("both"); method = :REML)
        missing_y = merge(dat, (; y = [missing; dat.y[2:end]]))
        refused("missing responses", DRM2230.form("plain"); data = missing_y)
        refused("missing responses", DRM2230.form("both"); data = missing_y)
        refused("within-group variation in the slope predictor", DRM2230.form("plain");
                data = merge(dat, (; x = Float64.(dat.id))))
        refused("varies within a level", bf(DRM2230.MU, s1, @formula(sd(id, coef(x)) ~ x2)))
        refused("does not say which coefficient", bf(DRM2230.MU, s1, @formula(sd(id) ~ w)))
        refused("not a coefficient", bf(DRM2230.MU, s1, @formula(sd(id, coef(x2)) ~ w)))
        refused("offset", bf(@formula(y ~ x + offset(x2) + (1 + x | id)), s1))
    end
end
