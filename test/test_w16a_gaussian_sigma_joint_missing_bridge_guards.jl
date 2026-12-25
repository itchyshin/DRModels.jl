module TestW16aGaussianSigmaJointMissingBridgeGuards

using Test, Random, LinearAlgebra, SparseArrays, DRModels
using StatsModels: @formula, Term, ConstantTerm
import ForwardDiff

const D = DRModels
const rng = Random.Xoshiro(160303)
const n = 12
const G = 3
const y = randn(rng, n)
const Xμ = hcat(ones(n), collect(range(-1.0, 1.0; length = n)))
const Xσ = ones(n, 1)
const groups = repeat(1:G; inner = 4)
const eyeG = Matrix{Float64}(I, G, G)
const Z = ones(G, 1)
const nmμ = ["(Intercept)", "x"]
const nmσ = ["(Intercept)"]
const fam = D.Gaussian()

badfirst(x, value) = (v = copy(x); v[1] = value; v)

function joint(; family = fam, response = y, mu = zeros(n), eta = zeros(n),
               ga = groups, c = fill(0.3, n), gb = groups, d = fill(0.2, n),
               P = nothing, va = zeros(G), vb = zeros(G), A = G, B = G,
               deriv = true, rho = nothing, cor_eta = nothing)
    D._gsl_joint(family, response, mu, eta, ga, c, gb, d, P, va, vb, A, B;
                 deriv = deriv, rho = rho, cor_eta = cor_eta)
end

function reml(; response = y, X = Xμ, S = Xσ, g = groups, d = fill(0.2, n),
              P = eyeG, w = zeros(G + 3), count = G, deriv = true)
    D._gsl_joint_reml(fam, response, X, S, g, d, P, w, count; deriv = deriv)
end

function paired(; prior = false, response = y, X = Xμ, S = Xσ, g = groups,
                count = G, c = 0.3, d = 0.2, corr = 0.0,
                w = zeros(2G + 3), deriv = true)
    f = prior ? D._gmsc_joint_reml_prior : D._gmsc_joint_reml
    f(response, X, S, g, count, c, d, corr, w; deriv = deriv)
end

@testset "Gaussian sigma joint density and indexing" begin
    F, g, H = joint()
    @test F ≈ 0.5 * (sum(abs2, y) + n * log(2π))
    @test length(g) == 2G
    @test size(H) == (2G, 2G)
    @test issymmetric(H)
    @test all(isfinite, H) && all(isfinite, g)
    @test joint(deriv = false) == (F, nothing, nothing)
    @test joint(P = sparse(eyeG))[1] ≈ F
    @test joint(rho = 0.0)[3] ≈ H
    @test joint(cor_eta = 0.0)[3] ≈ H
    @test all(isfinite, joint(cor_eta = 30.0)[3])
    @test isfinite(joint(rho = prevfloat(1.0))[1])
    @test joint(A = 0, ga = Int[], c = Float64[], va = Float64[])[1] ≈ F
    @test isfinite(joint(family = D.Gamma(), response = abs.(y) .+ 1)[1])
    @test isfinite(joint(family = D.NegBinomial2(), response = zeros(n))[1])
    @test_throws ArgumentError joint(response = Float64[])
    @test_throws ArgumentError joint(response = badfirst(y, NaN))
    @test_throws ArgumentError joint(family = D.Gamma(), response = zeros(n))
    @test_throws ArgumentError joint(family = D.NegBinomial2(), response = fill(0.5, n))
    @test_throws ArgumentError joint(family = D.NegBinomial2(), response = fill(-1.0, n))
    @test_throws ArgumentError joint(A = -1)
    @test_throws ArgumentError joint(B = 0)
    @test_throws ArgumentError joint(mu = zeros(n - 1))
    @test_throws ArgumentError joint(eta = fill(Inf, n))
    @test_throws ArgumentError joint(c = zeros(n - 1))
    @test_throws ArgumentError joint(c = fill(NaN, n))
    @test_throws ArgumentError joint(d = fill(-Inf, n))
    @test_throws ArgumentError joint(d = zeros(n + 1))
    @test_throws ArgumentError joint(va = zeros(G - 1))
    @test_throws ArgumentError joint(vb = zeros(G + 1))
    @test_throws ArgumentError joint(va = fill(NaN, G))
    @test_throws ArgumentError joint(vb = fill(Inf, G))
    for index in (0, -1, G + 1)
        @test_throws ArgumentError joint(ga = badfirst(groups, index))
        @test_throws ArgumentError joint(gb = badfirst(groups, index), deriv = false)
    end
    @test_throws ArgumentError joint(ga = groups[1:end-1])
    @test_throws ArgumentError joint(gb = Float64.(groups))
    @test_throws ArgumentError joint(gb = trues(n))
    @test_throws ArgumentError joint(P = zeros(G, G + 1))
    @test_throws ArgumentError joint(P = fill(NaN, G, G))
    nonsym = copy(eyeG); nonsym[1, 2] = 0.3
    @test_throws ArgumentError joint(P = nonsym)
    for r in (-1.0, 1.0, 1.1, NaN, Inf, -Inf)
        @test_throws ArgumentError joint(rho = r)
    end
    @test_throws ArgumentError joint(cor_eta = Inf)
    @test_throws ArgumentError joint(cor_eta = NaN)
    @test_throws ArgumentError joint(rho = 0.1, cor_eta = 0.2)
    @test_throws ArgumentError joint(rho = 0.1, P = eyeG)
    @test_throws ArgumentError joint(cor_eta = 0.1, ga = reverse(groups))
    @test_throws ArgumentError joint(rho = 0.1, A = 0, ga = Int[], c = Float64[], va = Float64[])
    v = randn(rng, 2G) .* 0.1
    objective(t) = joint(va = view(t, 1:G), vb = view(t, G+1:2G), deriv = false)[1]
    analytic = joint(va = v[1:G], vb = v[G+1:2G])[2]
    @test ForwardDiff.gradient(objective, v) ≈ analytic atol = 1e-10
    @test isfinite(ForwardDiff.derivative(t -> joint(cor_eta = t, va = ones(G))[1], 0.2))
end

@testset "Damped Newton controls and numerical failure contract" begin
    target = [0.5, -0.25, 1.0]
    function quadratic(v, deriv)
        r = v - target
        return (sum(abs2, r) / 2, deriv ? r : nothing, deriv ? eyeG : nothing)
    end
    start = zeros(G)
    v, ok = D._gsl_mode(quadratic, start)
    @test ok && v ≈ target
    @test start == zeros(G)
    @test D._gsl_mode(quadratic, target; maxit = 1)[2]
    @test D._gsl_mode(quadratic, target .+ 1e-6; maxit = 1)[1] ≈ target
    for tol in (0.0, -1.0, NaN, Inf)
        @test_throws ArgumentError D._gsl_mode(quadratic, start; tol = tol)
    end
    @test_throws ArgumentError D._gsl_mode(quadratic, start; maxit = 0)
    @test_throws ArgumentError D._gsl_mode(quadratic, Float64[])
    @test_throws ArgumentError D._gsl_mode(quadratic, fill(NaN, G))
    @test_throws ArgumentError D._gsl_mode(quadratic, fill(Inf, G))
    @test_throws ArgumentError D._gsl_mode((v, d) -> (1.0, zeros(2), eyeG), start)
    @test_throws ArgumentError D._gsl_mode((v, d) -> (1.0, zeros(G), zeros(G, 2)), start)
    for result in ((missing, zeros(G), eyeG), (nothing, zeros(G), eyeG),
                   (1.0, fill(missing, G), eyeG), (1.0, zeros(G), fill(missing, G, G)),
                   (1.0 + 1im, zeros(G), eyeG), (1.0, fill("bad", G), eyeG))
        @test_throws ArgumentError D._gsl_mode((v, d) -> result, start)
    end
    badtrial(v, d) = d ? (1.0, ones(G), eyeG) : (missing, nothing, nothing)
    @test_throws ArgumentError D._gsl_mode(badtrial, start)
    for result in ((NaN, zeros(G), eyeG), (1.0, fill(Inf, G), eyeG),
                   (1.0, zeros(G), fill(NaN, G, G)))
        @test D._gsl_mode((v, d) -> result, start) == (start, false)
    end
    # An invalid line-search trial is rejected, not turned into an argument error.
    reject(v, d) = d ? (1.0, ones(G), eyeG) : (Inf, nothing, nothing)
    @test D._gsl_mode(reject, start)[2] == false
end

@testset "Structured and correlated REML kernels" begin
    F, g, H = reml()
    @test F ≈ joint()[1]
    @test length(g) == G + 3
    @test size(H) == (G + 3, G + 3)
    @test H ≈ H'
    @test reml(deriv = false) == (F, nothing, nothing)
    @test reml(P = nothing)[3] ≈ H
    @test reml(P = sparse(eyeG))[1] ≈ F
    @test_throws ArgumentError reml(response = Float64[])
    @test_throws ArgumentError reml(response = badfirst(y, Inf))
    @test_throws ArgumentError reml(X = Xμ[1:end-1, :])
    @test_throws ArgumentError reml(S = fill(NaN, n, 1))
    @test_throws ArgumentError reml(g = groups[2:end])
    @test_throws ArgumentError reml(g = badfirst(groups, 0))
    @test_throws ArgumentError reml(g = badfirst(groups, G + 1))
    @test_throws ArgumentError reml(count = 0)
    @test_throws ArgumentError reml(d = zeros(n - 1))
    @test_throws ArgumentError reml(d = fill(Inf, n))
    @test_throws ArgumentError reml(P = zeros(G - 1, G))
    @test_throws ArgumentError reml(P = fill(NaN, G, G))
    @test_throws ArgumentError reml(w = zeros(G + 2))
    @test_throws ArgumentError reml(w = fill(NaN, G + 3))
    w = randn(rng, G + 3) .* 0.05
    @test ForwardDiff.gradient(t -> reml(w = t, deriv = false)[1], w) ≈ reml(w = w)[2] atol = 1e-10
    @test isfinite(ForwardDiff.derivative(t -> reml(d = fill(t, n), w = w)[1], 0.2))
    for prior in (false, true)
        f, gr, h = paired(prior = prior)
        @test f ≈ F
        @test length(gr) == 2G + 3
        @test size(h) == (2G + 3, 2G + 3)
        @test h ≈ h'
        @test paired(prior = prior, deriv = false) == (f, nothing, nothing)
        @test isfinite(paired(prior = prior, c = 0.0, d = 0.0)[1])
        @test_throws ArgumentError paired(prior = prior, response = badfirst(y, NaN))
        @test_throws ArgumentError paired(prior = prior, X = zeros(n - 1, 2))
        @test_throws ArgumentError paired(prior = prior, S = fill(Inf, n, 1))
        @test_throws ArgumentError paired(prior = prior, count = 0)
        @test_throws ArgumentError paired(prior = prior, g = groups[2:end])
        @test_throws ArgumentError paired(prior = prior, g = badfirst(groups, 0))
        @test_throws ArgumentError paired(prior = prior, g = badfirst(groups, G + 1))
        @test_throws ArgumentError paired(prior = prior, w = zeros(2G + 2))
        @test_throws ArgumentError paired(prior = prior, w = fill(Inf, 2G + 3))
        for x in (NaN, Inf, -1.0)
            @test_throws ArgumentError paired(prior = prior, c = x)
            @test_throws ArgumentError paired(prior = prior, d = x)
        end
        @test_throws ArgumentError paired(prior = prior, corr = NaN)
        @test_throws ArgumentError paired(prior = prior, corr = Inf)
        wp = randn(rng, 2G + 3) .* 0.05
        fun(t) = paired(prior = prior, w = t, corr = 0.2, deriv = false)[1]
        @test ForwardDiff.gradient(fun, wp) ≈ paired(prior = prior, w = wp, corr = 0.2)[2] atol = 1e-10
        @test isfinite(ForwardDiff.derivative(t -> paired(prior = prior, w = wp, corr = t)[1], 0.2))
    end
    for r in (-1.0, 1.0, 1.2)
        @test_throws ArgumentError paired(prior = true, corr = r)
    end
    @test all(isfinite, paired(corr = 25.0)[3])
    @test paired()[3] ≈ paired(prior = true)[3]
end

function sigma_spec(; g = groups, count = G, design = Z, names = nmσ,
                    loading = ones(n), K = eyeG)
    (g, count, design, names, :id, loading, K, :sd_sigma, :structured)
end

function mean_spec(; g = groups, count = G, design = Z, names = nmσ)
    (g, count, design, names, :id, :sd_mu)
end

function checkfit(; family = fam, response = y, X = Xμ, S = Xσ, a = nothing,
                  b = sigma_spec(), mn = nmμ, sn = nmσ, tol = 1e-8)
    D._gsl_check_fit_inputs(family, response, X, S, a, b, mn, sn, tol)
end

@testset "Shared ML and REML fit admission" begin
    @test checkfit() === nothing
    @test checkfit(a = mean_spec(), b = sigma_spec(K = nothing)) === nothing
    @test checkfit(b = sigma_spec(K = sparse(eyeG))) === nothing
    @test checkfit(b = sigma_spec(loading = repeat([-1.0, 1.0], 6))) === nothing
    @test checkfit(family = D.Gamma(), response = ones(n)) === nothing
    @test checkfit(family = D.NegBinomial2(), response = zeros(n)) === nothing
    for tol in (NaN, Inf, 0.0, -1.0)
        @test_throws ArgumentError checkfit(tol = tol)
    end
    @test_throws ArgumentError checkfit(response = [1.0])
    @test_throws ArgumentError checkfit(response = badfirst(y, Inf))
    @test_throws ArgumentError checkfit(X = zeros(n + 1, 2))
    @test_throws ArgumentError checkfit(S = zeros(n, 0), sn = String[])
    @test_throws ArgumentError checkfit(X = fill(NaN, n, 2))
    @test_throws ArgumentError checkfit(mn = ["x"])
    @test_throws ArgumentError checkfit(sn = String[])
    @test_throws ArgumentError checkfit(a = (groups, G))
    @test_throws ArgumentError checkfit(b = nothing)
    @test_throws ArgumentError checkfit(b = (groups, G))
    @test_throws ArgumentError checkfit(b = sigma_spec(g = badfirst(groups, G + 1)))
    @test_throws ArgumentError checkfit(a = mean_spec(g = badfirst(groups, 0)))
    @test_throws ArgumentError checkfit(b = sigma_spec(count = 0))
    @test_throws ArgumentError checkfit(a = mean_spec(design = zeros(G - 1, 1)))
    @test_throws ArgumentError checkfit(b = sigma_spec(design = zeros(G + 1, 1)))
    @test_throws ArgumentError checkfit(a = mean_spec(design = zeros(G, 0)))
    @test_throws ArgumentError checkfit(b = sigma_spec(design = zeros(G, 0)))
    @test_throws ArgumentError checkfit(a = mean_spec(design = fill(Inf, G, 1)))
    @test_throws ArgumentError checkfit(b = sigma_spec(design = fill(NaN, G, 1)))
    @test_throws ArgumentError checkfit(a = mean_spec(names = String[]))
    @test_throws ArgumentError checkfit(b = sigma_spec(names = String[]))
    @test_throws ArgumentError checkfit(b = sigma_spec(loading = ones(n - 1)))
    @test_throws ArgumentError checkfit(b = sigma_spec(loading = fill(Inf, n)))
    @test_throws ArgumentError checkfit(b = sigma_spec(K = zeros(G, G + 1)))
    @test_throws ArgumentError checkfit(b = sigma_spec(K = fill(NaN, G, G)))
    Kbad = copy(eyeG); Kbad[2, 1] = 0.2
    @test_throws ArgumentError checkfit(b = sigma_spec(K = Kbad))
end

@testset "Missing controls and imputation labels" begin
    @test D.miss_control().response === :fail
    @test D.miss_control().predictor === :fail
    for response in (:fail, :drop, :include)
        @test D.miss_control(response = String(response), predictor = :model).response === response
    end
    @test D.miss_control(predictor = "model").predictor === :model
    for x in (nothing, missing, 1, NaN, "", :bad)
        @test_throws ArgumentError D.miss_control(response = x)
        @test_throws ArgumentError D.miss_control(predictor = x)
    end
    @test D._joint_control_value("ok", "test", (:ok,)) == :ok
    @test_throws ArgumentError D._joint_control_value(:ok, "test", ())
    @test_throws ArgumentError D._joint_control_value(:ok, "test", ("ok",))
    f = @formula(x ~ z)
    @test D.impute_model(f).family isa D.Gaussian
    @test D.impute_model(f; family = D.Binomial()).levels === nothing
    @test_throws ArgumentError D.impute_model(f; family = D.Gamma())
    @test_throws ArgumentError D.impute_model(f; levels = 1:3)
    @test_throws ArgumentError D.impute_model(f; family = D.Binomial(), levels = 1:3)
    for family in (D.CumulativeLogit(), D.CategoricalLogit())
        @test D.impute_model(f; family = family, levels = (:b, :a, :c)).levels == ["b", "a", "c"]
        @test D.impute_model(f; family = family, levels = 1:3).levels == ["1", "2", "3"]
        @test D.impute_model(f; family = family, levels = ["a & b", "c:d", " e "]).levels == ["a & b", "c:d", " e "]
        for levels in ("abc", 3, missing, ["a", "b"], ["a", "a", "b"],
                       ["a", "", "c"], ["a", "  ", "c"], [1.0, NaN, 3.0],
                       [1.0, Inf, 3.0], Any[1, missing, 3], Any[1, nothing, 3],
                       Any[1, "1", 3], reshape(1:4, 2, 2))
            @test_throws ArgumentError D.impute_model(f; family = family, levels = levels)
        end
    end
end

@testset "Joint formula admission and complete exogenous columns" begin
    rhs = (@formula(y ~ z + u)).rhs
    data = (z = collect(1:n), u = repeat(["a", "b"], 6))
    @test D._joint_require_complete_rhs(rhs, data, "test design") === nothing
    @test D._joint_require_complete_rhs(ConstantTerm(1), data, "intercept") === nothing
    @test D._joint_require_exogenous(rhs, :y, :x, "test") === nothing
    @test D._joint_require_exogenous(rhs, :y, (:x, :w), "test") === nothing
    @test_throws ArgumentError D._joint_require_exogenous(rhs, :y, :y, "test")
    @test_throws ArgumentError D._joint_require_exogenous(rhs, :y, (:x, :x), "test")
    @test_throws ArgumentError D._joint_require_exogenous(rhs, :y, (:x, :y), "test")
    @test_throws ArgumentError D._joint_require_exogenous(rhs, :y, :z, "test")
    @test_throws ArgumentError D._joint_require_exogenous(rhs, :u, (:x, :w), "test")
    @test_throws ArgumentError D._joint_require_exogenous((@formula(y ~ log(x))).rhs, :y, :x, "test")
    @test_throws ArgumentError D._joint_require_exogenous(rhs, :y, (:x, :u), "test")
    for z in (fill(Inf, n), fill(-Inf, n), fill(NaN, n), fill(missing, n), fill(nothing, n), Int[])
        @test_throws ArgumentError D._joint_require_complete_rhs(rhs, (z = z, u = data.u), "test")
    end
    @test_throws ArgumentError D._joint_require_complete_rhs(rhs, (z = ones(n), u = ones(n - 1)), "test")
    @test D._joint_validate_fixed_term(Term(:z), "test") === nothing
    @test D._joint_validate_fixed_term(ConstantTerm(1), "test") === nothing
    @test D._joint_validate_fixed_term((@formula(y ~ log(z))).rhs, "test") === nothing
    @test_throws ArgumentError D._joint_validate_fixed_term(ConstantTerm(Inf), "test")
    @test_throws ArgumentError D._joint_validate_fixed_term(ConstantTerm(NaN), "test")
    @test_throws ArgumentError D._joint_validate_fixed_term(nothing, "test")
    @test_throws ArgumentError D._joint_validate_fixed_term((@formula(y ~ mi(x))).rhs, "test")
    @test_throws ArgumentError D._joint_validate_fixed_term((@formula(y ~ (1 | z))).rhs, "test")
    fx = @formula(x ~ z)
    fw = @formula(w ~ u)
    @test D._joint_impute_spec((x = fx,), :x).family isa D.Gaussian
    wrapped = D.impute_model(fx; family = D.CategoricalLogit(), levels = ["b", "a", "c"])
    @test D._joint_impute_spec((x = wrapped,), :x) === wrapped
    @test_throws ArgumentError D._joint_impute_spec(nothing, :x)
    @test_throws ArgumentError D._joint_impute_spec((w = fw,), :x)
    @test_throws ArgumentError D._joint_impute_spec((x = fw,), :x)
    @test_throws ArgumentError D._joint_impute_spec((x = 1,), :x)
    @test_throws ArgumentError D._joint_impute_spec((x = D.JointImputeModel(fx, D.Gamma()),), :x)
    bad = D.JointImputeModel(fx, D.Gaussian(), ["a", "b", "c"])
    @test_throws ArgumentError D._joint_impute_spec((x = bad,), :x)
    badlevels = D.JointImputeModel(fx, D.CategoricalLogit(), ["a", "a", "b"])
    @test_throws ArgumentError D._joint_impute_spec((x = badlevels,), :x)
    specs = D._joint_two_impute_specs((w = fw, x = fx), (:x, :w))
    @test specs[1].formula.lhs.sym === :x && specs[2].formula.lhs.sym === :w
    @test_throws ArgumentError D._joint_two_impute_specs((x = fx,), (:x, :x))
    @test_throws ArgumentError D._joint_two_impute_specs((x = fx,), (:x, :w))
    @test_throws ArgumentError D._joint_two_impute_specs((x = fw, w = fx), (:x, :w))
    @test_throws ArgumentError D._joint_two_impute_specs((x = wrapped, w = fw), (:x, :w))
    @test_throws ArgumentError D._joint_two_impute_specs((x = bad, w = fw), (:x, :w))
    defaults = Any[:ML, :auto, nothing, nothing, nothing, nothing, false, false, nothing, nothing]
    @test D._joint_refuse_nondefault(defaults...) === nothing
    for (i, value) in enumerate((:REML, :other, eyeG, eyeG, "tree", Xμ, true, true, 1, false))
        args = copy(defaults); args[i] = value
        @test_throws ArgumentError D._joint_refuse_nondefault(args...)
    end
    for i in (7, 8), value in (missing, nothing, 0)
        args = copy(defaults); args[i] = value
        @test_throws ArgumentError D._joint_refuse_nondefault(args...)
    end
end

@testset "R bridge labelled matrix alignment" begin
    K = [1.0 0.1 0.2; 0.1 2.0 0.3; 0.2 0.3 3.0]
    dat = (id = [2.0, 1.0, 2.0, 1.0],)
    labels = ["1", "2", "3"]
    @test D._bridge_align_labelled(K, nothing, dat, nothing, "K") === K
    @test D._bridge_align_labelled(nothing, nothing, dat, nothing, "A") === nothing
    @test D._bridge_align_labelled(K, labels, dat, "id", "K") == K[[2, 1], [2, 1]]
    @test D._bridge_align_labelled(sparse(K), labels, dat, :id, "A") == K[[2, 1], [2, 1]]
    @test D._align_labelled_matrix(ones(1, 1), "a", ["a", "a"], "K") == ones(1, 1)
    @test D._align_labelled_matrix(K, (1, 2, 3), [3, 1, 2], "K") == K[[3, 1, 2], [3, 1, 2]]
    @test_throws ArgumentError D._bridge_align_labelled(nothing, labels, dat, :id, "K")
    for group in (nothing, missing, 1, "", "  ", :absent)
        @test_throws ArgumentError D._bridge_align_labelled(K, labels, dat, group, "K")
    end
    for M in (zeros(0, 0), ones(3), zeros(3, 2), fill(NaN, G, G), fill(Inf, G, G), fill(missing, G, G))
        @test_throws ArgumentError D._align_labelled_matrix(M, labels, dat.id, "K")
    end
    @test_throws ArgumentError D._align_labelled_matrix(fill(big"1e400", G, G), labels, dat.id, "K")
    for lab in (1, ["1", "2"], ["1", "1", "3"], ["1", "4", "3"],
                Any[1, 1.0, 3], Any[1, missing, 3], Any[1, nothing, 3],
                [1.0, Inf, 3.0], ["1", " ", "3"], reshape(labels, 3, 1))
        @test_throws ArgumentError D._align_labelled_matrix(K, lab, dat.id, "K")
    end
    for v in (Int[], [missing], [nothing], [NaN], [Inf], [""], [" "], ["absent"])
        @test_throws ArgumentError D._align_labelled_matrix(K, labels, v, "K")
    end
end

@testset "R objective beta fields" begin
    getbeta = D._bridge_objective_at_beta_field
    @test getbeta((mu1 = 2,), :mu1, 1) == [2.0]
    @test getbeta(Dict("mu1" => [1, 2]), :mu1, 2) == [1.0, 2.0]
    @test getbeta(Dict(:mu1 => reshape([1, 2], 2, 1)), :mu1, 2) == [1.0, 2.0]
    @test getbeta((mu1 = Float64[],), :mu1, 0) == Float64[]
    @test getbeta((mu1 = Float32[1, 2],), :mu1, 2) isa Vector{Float64}
    @test_throws ArgumentError getbeta((mu1 = [1.0],), :mu1, -1)
    @test_throws ArgumentError getbeta((mu1 = [1.0],), :mu1, 2)
    @test_throws ArgumentError getbeta((mu2 = [1.0],), :mu1, 1)
    @test_throws ArgumentError getbeta(Dict(), :mu1, 1)
    @test_throws ArgumentError getbeta(nothing, :mu1, 1)
    for v in (NaN, Inf, -Inf, missing, nothing, "1", [NaN], [Inf], [missing], ["1"], [1 + 2im], big"1e400")
        @test_throws ArgumentError getbeta((mu1 = v,), :mu1, 1)
    end
end

@testset "R inference target parsing and row selection" begin
    parsefix = D._bridge_parse_fixef_parm
    parseparm = D._bridge_parse_inference_parm
    @test parsefix("FiXeF:mu:x:z") == (param = :mu, coef = "x:z")
    @test parsefix("fixef:sigma:(Intercept)").coef == "(Intercept)"
    @test parsefix("fixef:mu:factor: high & dry").coef == "factor: high & dry"
    @test parseparm("fixef:mu:x:z") == (kind = :fixef, param = :mu, coef = "x:z")
    @test parseparm("SD:mu") == (kind = :sd, param = :resd_mu)
    @test parseparm("sd:sigma") == (kind = :sd, param = :resd_sigma)
    for target in (:resd, :resd_mu, :resd_sigma)
        @test parseparm("sd:$target").param === target
    end
    for p in (nothing, :mu, 1, "", "fixef:mu", "fixef::x", "fixef: :x", "fixef:mu:", "fixef:mu:   ", "other:mu:x")
        @test_throws ArgumentError parsefix(p)
        @test_throws ArgumentError parseparm(p)
    end
    for p in ("sd:", "sd: ", "sd:other", "sd:mu:x", "sd")
        @test_throws ArgumentError parseparm(p)
    end
    rows = [(param = :mu, coef = "x", estimate = 1.0),
            (param = :mu, coef = "x:z", estimate = 2.0),
            (param = :sigma, coef = "x", estimate = 3.0)]
    @test D._bridge_pick_fixef_row(rows, parsefix("fixef:mu:x:z")) == rows[2]
    @test D._bridge_pick_fixef_row(rows, parsefix("fixef:sigma:x")) == rows[3]
    @test_throws ArgumentError D._bridge_pick_fixef_row(rows, parsefix("fixef:mu:absent"))
    @test_throws ArgumentError D._bridge_pick_fixef_row(NamedTuple[], parsefix("fixef:mu:x"))
    for target in (nothing, (param = :mu,), (coef = "x",), (param = :mu, coef = ""), (param = "mu", coef = "x"))
        @test_throws ArgumentError D._bridge_pick_fixef_row(rows, target)
    end
    for invalid in (nothing, [(param = :mu,)], [(coef = "x",)], [(param = :mu, coef = missing)])
        @test_throws ArgumentError D._bridge_pick_fixef_row(invalid, parsefix("fixef:mu:x"))
    end
    sdrows = [(param = :resd_mu, coef = "a"), (param = :resd, coef = "b"),
              (param = :resd_sigma, coef = "c")]
    @test D._bridge_pick_sd_row(sdrows) == sdrows[3]
    @test D._bridge_pick_sd_row(sdrows[1:2]) == sdrows[2]
    @test D._bridge_pick_sd_row(sdrows[1:1]) == sdrows[1]
    @test D._bridge_pick_sd_row(sdrows, :resd_mu) == sdrows[1]
    @test D._bridge_pick_sd_row(Iterators.Stateful(sdrows)) == sdrows[3]
    @test D._bridge_pick_sd_row(Iterators.Stateful(sdrows[1:2])) == sdrows[2]
    @test D._bridge_pick_sd_row(Iterators.Stateful(sdrows), :resd_mu) == sdrows[1]
    @test_throws ArgumentError D._bridge_pick_sd_row(Iterators.Stateful([(param = missing,)]))
    @test_throws ArgumentError D._bridge_pick_sd_row(rows)
    @test_throws ArgumentError D._bridge_pick_sd_row(rows, :mu)
    @test_throws ArgumentError D._bridge_pick_sd_row(sdrows[1:1], :resd)
    for invalid in (nothing, NamedTuple[], [(coef = "x",)], [(param = missing,)])
        @test_throws ArgumentError D._bridge_pick_sd_row(invalid)
        @test_throws ArgumentError D._bridge_pick_sd_row(invalid, :resd)
    end
end

@testset "R option normalization preserves consumer-specific contracts" begin
    @test D._bridge_options(nothing) == Dict{Symbol,Any}()
    @test D._bridge_options((g_tol = 1e-8, se = false)) == Dict(:g_tol => 1e-8, :se => false)
    @test D._bridge_options(Dict("method" => "ML")) == Dict(:method => "ML")
    @test D._bridge_options(Dict(:iterations => 12, :fd_h => 1e-6))[:iterations] == 12
    @test D._bridge_options(Dict("unknown_for_fit" => 42))[:unknown_for_fit] == 42
    # The normalizer must not filter prior-record fields or reinterpret values.
    payload = [(name = "x", precision = 2.0)]
    @test D._bridge_options((priors_v2 = payload,))[:priors_v2] === payload
    @test D._bridge_options((name = "x", precision = 0.0))[:name] == "x"
    @test D._bridge_options((g_tol = NaN,))[:g_tol] |> isnan
    @test_throws ArgumentError D._bridge_options([:g_tol => 1e-8])
    for key in (1, missing, nothing, "", "   ", Symbol(""))
        @test_throws ArgumentError D._bridge_options(Dict{Any,Any}(key => 1))
    end
    duplicate = Dict{Any,Any}(:g_tol => 1e-8, "g_tol" => 1e-5)
    @test_throws ArgumentError D._bridge_options(duplicate)
    @test_throws ArgumentError D._bridge_v2_checked_options(duplicate)
    # Unknown keys still fail at the ordinary fit boundary, before fitting.
    @test_throws ArgumentError D._bridge_fit(nothing, fam, nothing; tree = nothing,
        K = nothing, A = nothing, coords = nothing,
        options = D._bridge_options((unknown_for_fit = true,)))
end

end # module TestW16aGaussianSigmaJointMissingBridgeGuards
