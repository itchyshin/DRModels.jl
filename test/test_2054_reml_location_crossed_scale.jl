# #2054: Gaussian REML for `y ~ x + (1 | h)` with log-sigma intercepts `phylo(1 | g)`,
# `(1 | j) + phylo(1 | g)` or `(1 | g) + (1 | j)`.
#
# (1) drmTMB 0.9.0 at 99bb72f653ab9517475752b94b8da2b4022c4bb3 (`REML = TRUE`): the numbers in `R_REF` come
#     from test/fixtures/reml_location_crossed_scale_2054.R on the same 224 rows.
# (2) A dense oracle that uses no DRModels code: the restricted objective (betas integrated) and the ML
#     objective (betas held fixed) are evaluated separately at the fitted coordinates.
module Test2054RemlLocationCrossedScale

using DRModels
using Test, LinearAlgebra, Statistics, ForwardDiff, StableRNGs

const ROW = 0:223
const BLK = ROW .÷ 8
const GI = ROW .% 8 .+ 1
const HI = BLK .% 14 .+ 1
const JI = (GI .- 1 .+ BLK) .% 7 .+ 1

function make_data()
    frac(z) = z - floor(z)
    u1 = frac.((ROW .+ 1) .* 0.7548776662466927)
    u2 = frac.((ROW .+ 1) .* 0.5698402909980532)
    e = sqrt.(-2 .* log.(u1)) .* cos.(2π .* u2)
    x = sin.(0.73 .* (ROW .+ 1))
    bh = 0.6 .* cos.(1.7 .* (1:14))
    ug = [0.7, 0.55, 0.3, 0.1, -0.2, -0.35, -0.6, -0.5]
    wj = 0.45 .* sin.(2.1 .* (1:7))
    y = 0.4 .+ 0.5 .* x .+ bh[HI] .+ exp.(-0.5 .+ ug[GI] .+ wj[JI]) .* e
    return (; y, x, g = string.("t", GI), h = string.("h", HI), j = string.("j", JI))
end
const DATA = make_data()

newick(s) = "(((t1:$(0.3s),t2:$(0.3s)):$(0.3s),(t3:$(0.4s),t4:$(0.4s)):$(0.2s)):$(0.4s)," *
            "((t5:$(0.25s),t6:$(0.25s)):$(0.45s),(t7:$(0.5s),t8:$(0.5s)):$(0.2s)):$(0.3s));"
const TREE = newick(1.0)
# Tip correlation of that tree, by hand: 1 minus the depth of the most recent common ancestor.
const C_TIP = let C = Matrix(1.0I, 8, 8)
    for (a, b, c) in ((1, 2, 0.7), (3, 4, 0.6), (5, 6, 0.75), (7, 8, 0.5),
                      (1, 3, 0.4), (1, 4, 0.4), (2, 3, 0.4), (2, 4, 0.4),
                      (5, 7, 0.3), (5, 8, 0.3), (6, 7, 0.3), (6, 8, 0.3))
        C[a, b] = C[b, a] = c
    end
    C
end

const MU = @formula(y ~ x + (1 | h))
# `fields` lists (level index, correlation) of the sigma terms in the order of `re_sd`.
const CELLS = (
    phylo = (sigma = @formula(sigma ~ 1 + phylo(1 | g)), fields = [(GI, C_TIP)],
             names = ["h", "g_logsigma"], sx = false),
    both = (sigma = @formula(sigma ~ 1 + (1 | j) + phylo(1 | g)), fields = [(JI, Matrix(1.0I, 7, 7)), (GI, C_TIP)],
            names = ["h", "j_logsigma", "g_logsigma"], sx = false),
    crossed = (sigma = @formula(sigma ~ 1 + (1 | g) + (1 | j)),
               fields = [(GI, Matrix(1.0I, 8, 8)), (JI, Matrix(1.0I, 7, 7))],
               names = ["h", "g_logsigma", "j_logsigma"], sx = false),
    crossed_x = (sigma = @formula(sigma ~ x + (1 | g) + (1 | j)),
                 fields = [(GI, Matrix(1.0I, 8, 8)), (JI, Matrix(1.0I, 7, 7))],
                 names = ["h", "g_logsigma", "j_logsigma"], sx = true),
)

# logLik; (mu, sigma, log SDs); their standard errors; logLik at log SDs moved by (0.1, -0.2, 0.15).
const R_REF = (
    phylo = (ll = -266.653018185478,
             est = [0.344619653836, 0.497726293943, -0.418885041404, -0.898285220064, -0.887935281056],
             se = [0.115318893255, 0.0611121354909, 0.226923010659, 0.222942138605, 0.307755820781],
             moved = -266.979827314802),
    both = (ll = -255.412380453587,
            est = [0.36727409911, 0.493911005791, -0.50945775767, -0.901994431327, -1.14231020594, -0.979638298315],
            se = [0.120060294633, 0.0529127903333, 0.240442771357, 0.217184969489, 0.339319391416, 0.311976961113],
            moved = -255.796126220039),
    crossed = (ll = -258.174992730386,
               est = [0.36441929049, 0.494978869461, -0.48420179284, -0.903109170129, -0.791062829023, -1.14516995104],
               se = [0.119118415297, 0.0526070153646, 0.206038858077, 0.217040579087, 0.2936133599, 0.33962519839],
               moved = -258.617358896949),
    crossed_x = (ll = -259.724942190511,
                 est = [0.364110152219, 0.493316549484, -0.485663950833, 0.0489622941291,
                        -0.902836172599, -0.790919095909, -1.13732236595],
                 se = [0.118995866958, 0.0524843067204, 0.206615630114, 0.0738401541741,
                       0.217082421026, 0.293467934405, 0.339089248039],
                 moved = -260.167213437684),
)

fit_cell(c; method = :REML, data = DATA, tree = TREE, kw...) =
    any(f -> f[2] === C_TIP, c.fields) ?
        drm(bf(MU, c.sigma), Gaussian(); data, tree, method, kw...) :
        drm(bf(MU, c.sigma), Gaussian(); data, method, kw...)

# Dense Laplace log-likelihood. `reml = true` integrates beta = (mu, sigma coefficients) with a flat prior;
# `reml = false` holds it at the value given.
function oracle(c, beta, logsd; reml::Bool)
    y, x = DATA.y, DATA.x
    n = length(y)
    Xs = c.sx ? hcat(ones(n), x) : ones(n, 1)
    fields = vcat([(HI, Matrix(1.0I, 14, 14))], c.fields)
    ends = cumsum([size(f[2], 1) for f in fields])
    rng(k) = (k == 1 ? 1 : ends[k-1] + 1):ends[k]
    m = ends[end]; p = length(beta)
    Kinv = [inv(Symmetric(f[2])) for f in fields]
    function F(w)
        b = reml ? w[(m+1):end] : beta
        u = [exp(logsd[k]) .* w[rng(k)][fields[k][1]] for k in eachindex(fields)]
        eta = Xs * b[3:end] .+ sum(u[2:end])
        r = y .- b[1] .- b[2] .* x .- u[1]
        return sum(0.5 * log(2π) .+ eta .+ 0.5 .* r .^ 2 .* exp.(-2 .* eta)) +
               0.5 * sum(dot(w[rng(k)], Kinv[k] * w[rng(k)]) for k in eachindex(fields))
    end
    w = reml ? vcat(zeros(m), beta) : zeros(m)
    for _ in 1:100
        g = ForwardDiff.gradient(F, w)
        maximum(abs, g) < 1e-9 && break
        H = ForwardDiff.hessian(F, w)
        lam = 0.0
        while !isposdef(Symmetric(H + lam * I)); lam = max(2lam, 1e-3); end
        step = Symmetric(H + lam * I) \ g
        t = 1.0
        if maximum(abs, g) >= 1e-4      # full Newton steps inside the quadratic basin
            f0 = F(w)
            while t > 1e-12 && F(w .- t .* step) > f0; t /= 2; end
        end
        w = w .- t .* step
    end
    @assert maximum(abs, ForwardDiff.gradient(F, w)) < 1e-8
    H = ForwardDiff.hessian(F, w)
    ldK = sum(logdet(cholesky(Symmetric(f[2]))) for f in fields)
    return -(F(w) + 0.5 * logdet(cholesky(Symmetric(H))) + 0.5 * ldK - (reml ? 0.5 * p * log(2π) : 0.0))
end

@testset "REML with a mean intercept and crossed / phylogenetic sigma intercepts" begin
    fits = Dict(k => fit_cell(CELLS[k]) for k in keys(CELLS))

    @testset "$k" for k in keys(CELLS)
        c = CELLS[k]; R = R_REF[k]; fit = fits[k]
        nb = length(coef(fit, :mu)) + length(coef(fit, :sigma))
        beta, logsd = fit.theta[1:nb], fit.theta[(nb+1):end]
        @test fit.converged
        @test convergence_status(fit) === :converged
        @test estimation_method(fit) === :REML
        @test last(only(cn for cn in fit.coefnames if first(cn) === :resd)) == c.names
        # drmTMB
        @test loglik(fit) ≈ R.ll atol = 1e-7
        @test reml_loglik(fit) == loglik(fit)
        @test maximum(abs.(fit.theta .- R.est) ./ R.se) < 1e-4
        @test maximum(abs.(sqrt.(diag(fit.vcov)) ./ R.se .- 1)) < 1e-3
        # the restricted objective, at the fitted coordinates and away from them
        restricted = oracle(c, beta, logsd; reml = true)
        @test reml_loglik(fit) ≈ restricted atol = 1e-8
        @test oracle(c, beta, R.est[(nb+1):end] .+ [0.1, -0.2, 0.15][1:length(logsd)]; reml = true) ≈ R.moved atol = 1e-7
        for i in eachindex(logsd), d in (-0.05, 0.05)
            @test oracle(c, beta, [logsd[l] + (l == i) * d for l in eachindex(logsd)]; reml = true) < restricted
        end
        # the ML likelihood at the same coordinates is another number
        @test ml_loglik(fit) ≈ oracle(c, beta, logsd; reml = false) atol = 1e-8
        @test abs(ml_loglik(fit) - reml_loglik(fit)) > 1
    end

    @testset "stored objectives" begin
        fit = fits[:both]
        moved = fit.theta .+ [zeros(3); 0.1; -0.2; 0.15]
        # the restricted objective and its score do not depend on the coefficients
        obj, score! = fit.nll.objective, fit.nll.gradient!
        @test -obj(moved) ≈ oracle(CELLS.both, moved[1:3], moved[4:6]; reml = true) atol = 1e-8
        @test obj(moved .+ [0.3; 0.2; -0.1; zeros(3)]) ≈ obj(moved) atol = 1e-10
        fd = [(obj(moved .+ 1e-5 .* (eachindex(moved) .== i)) - obj(moved .- 1e-5 .* (eachindex(moved) .== i))) / 2e-5
              for i in eachindex(moved)]
        @test score!(zeros(6), moved) ≈ fd atol = 1e-6
        # calling the stored objective gives the ML likelihood, at any coefficients
        shifted = moved .+ [0.05; -0.02; 0.04; zeros(3)]
        @test -fit.nll(shifted) ≈ oracle(CELLS.both, shifted[1:3], shifted[4:6]; reml = false) atol = 1e-8
        @test_throws "integrated out" objective_at(fit; at = Dict("fixef:sigma:(Intercept)" => 0.1))
    end

    @testset "variance ratios are refused, as in drmTMB" begin
        for k in (:phylo, :both, :crossed), ratio in (icc, repeatability, heritability), method in (:delta, :profile)
            @test_throws "could not locate a single residual scale parameter" ratio(fits[k]; method)
            @test_throws "could not locate a single residual scale parameter" ratio(fits[k]; component = :h, method)
        end
        @test_throws "σ predictor" icc(fits[:crossed_x])
    end

    @testset "the phylogenetic SD is on the tip-correlation scale" begin
        tall = fit_cell(CELLS.both; tree = newick(3.0))
        @test loglik(tall) ≈ loglik(fits[:both]) atol = 1e-8
        @test tall.theta ≈ fits[:both].theta atol = 1e-6
    end

    @testset "fresh random effects in simulate" begin
        for k in (:both, :crossed)
            fit = fits[k]
            kw = k === :both ? (; data = DATA, tree = TREE) : (; data = DATA)
            Y = simulate(fit; nsim = 4000, rng = StableRNG(2054), kw...)      # rows × draws
            sds = exp.(fit.theta[4:end])
            total = sds[1]^2 + exp(2 * fit.theta[3] + 2 * sum(abs2, sds[2:end]))
            @test mean(vec(var(Y; dims = 2))) ≈ total rtol = 0.05
            # rows 1 and 2 share `h` only
            @test cov(Y[1, :], Y[2, :]) ≈ sds[1]^2 rtol = 0.25
        end
        @test_throws ArgumentError simulate(fits[:both]; data = DATA)      # needs `tree`
    end

    @testset "what stays refused" begin
        c = CELLS.both
        @test_throws ArgumentError fit_cell(c; algorithm = :lbfgs)
        @test_throws ArgumentError fit_cell(c; profile_ci = true)
        ym = Vector{Union{Missing,Float64}}(DATA.y); ym[3] = missing
        @test_throws "observed responses" fit_cell(c; data = merge(DATA, (; y = ym)))
        # a grouping factor used twice, and a sigma slope
        @test_throws ArgumentError drm(bf(MU, @formula(sigma ~ 1 + (1 | h) + (1 | j))), Gaussian(); data = DATA, method = :REML)
        @test_throws ArgumentError drm(bf(MU, @formula(sigma ~ 1 + (0 + x | g) + (1 | j))), Gaussian(); data = DATA, method = :REML)
    end

    @testset "ML with one sigma intercept is unchanged" begin
        ml = drm(bf(MU, @formula(sigma ~ 1 + (1 | g))), Gaussian(); data = DATA)
        one = (fields = [(GI, Matrix(1.0I, 8, 8))], sx = false)
        @test ml.converged && estimation_method(ml) === :ML
        @test loglik(ml) ≈ oracle(one, ml.theta[1:3], ml.theta[4:5]; reml = false) atol = 1e-8
        @test 0 < icc(ml).estimate < 1
    end
end

end # module
