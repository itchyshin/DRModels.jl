module TestGLMAPIParity1829

using Test
using LinearAlgebra: diag
using DRModels
using DRModels: coef, coefnames, loglik, predict, stderror
using CategoricalArrays: categorical

# Issue #1829: DRModels.jl ba1fceb85 / drmTMB 0.9.0 (5adfdaf9b).
# The optional R companion constructs these same six cells, in the same order.
# No random draws, external data, R installation, or reference-fit package needed.
@testset "GLM API parity with drmTMB (#1829)" begin
    cell = repeat(1:6; inner = 30)
    j = repeat(1:30; outer = 6)
    r = ifelse.(iseven.(j), 1, -1)
    x = Float64.(iseven.(cell))
    f = repeat(["a", "b", "c"]; inner = 60)

    # Balanced residuals within each (x, f) cell give known ML means.
    y = [1.0, 1.5, 1.75, 2.25, 0.75, 1.25][cell] .+ r
    wins = [10, 15, 15, 20, 6, 10][cell]
    y_bin = Int.(j .<= wins)
    n = [6, 8, 10, 6, 9, 10][cell]
    successes = [4, 4, 8, 4, 3, 2][cell]
    k = successes .+ r
    fail = n .- k
    count_mean = [2, 4, 1, 2, 3, 6][cell]
    y_cnt = count_mean .+ r
    off = log.(1 .+ r ./ 4)
    d = (; y, y_bin, k, n, fail, y_cnt, x, f, off)

    # Deliberately change the level order and use unseen numeric predictor values.
    nd = (; x = [0.25, 0.25, 0.25, 1.25], f = ["c", "a", "b", "a"],
          off = [-0.2, 0.0, 0.3, 0.1])
    design(z) = hcat(ones(length(z.x)), z.x, z.f .== "b", z.f .== "c")
    X = design(d)
    Xnew = design(nd)
    invlogit(t) = 1 / (1 + exp(-t))

    # Independent mean-block Fisher information for these canonical-link GLMs.
    # Gaussian has an additional, orthogonal log-scale parameter at the optimum.
    function check_glm(fit, beta, information, expected_ll, inverse_link)
        expected_se = sqrt.(diag(inv(X' * (information .* X))))
        b = coef(fit)[1:4]
        se = stderror(fit)[1:4]
        @test b ≈ beta atol = 2e-5
        @test se ≈ expected_se atol = 2e-5
        @test loglik(fit) ≈ expected_ll atol = 2e-6

        eta = predict(fit, nd; type = :link)
        response = predict(fit, nd; type = :response)
        @test eta ≈ Xnew * beta atol = 4e-5
        @test eta ≈ Xnew * b atol = 1e-11 rtol = 1e-11
        @test response ≈ inverse_link.(eta) atol = 1e-12 rtol = 1e-12
    end

    function check_equivalent(a, b)
        @test loglik(a) ≈ loglik(b) atol = 2e-6
        @test coef(a) ≈ coef(b) atol = 2e-5
        @test stderror(a) ≈ stderror(b) atol = 2e-5
        for scale in (:link, :response)
            @test predict(a, nd; type = scale) ≈ predict(b, nd; type = scale) atol = 4e-5
        end
    end

    gaussian_formula = bf(@formula(y ~ x + f))
    bernoulli_formula = bf(@formula(y_bin ~ x + f))
    grouped_formula = bf(@formula(cbind(k, fail) ~ x + f))
    poisson_formula = bf(@formula(y_cnt ~ x + f))

    @testset "Gaussian identity and treatment contrasts" begin
        fit = drm(gaussian_formula, Gaussian(); data = d)
        # Every residual is +/-1, so the ML residual variance is exactly one.
        ll = -length(y) * (log(2π) + 1) / 2
        check_glm(fit, [1.0, 0.5, 0.75, -0.25], ones(length(y)), ll, identity)
    end

    @testset "Bernoulli logit and one-trial grouped equivalence" begin
        fit = drm(bernoulli_formula, Binomial(); data = d)
        p = wins ./ 30
        ll = sum(y_bin .* log.(p) .+ (1 .- y_bin) .* log1p.(-p))
        beta = log(2) .* [-1, 1, 1, -1]
        check_glm(fit, beta, p .* (1 .- p), ll, invlogit)

        one_trial = merge(d, (; k = copy(y_bin), n = ones(Int, length(y_bin)),
                              fail = 1 .- y_bin))
        grouped = drm(grouped_formula, Binomial(); data = one_trial)
        check_equivalent(fit, grouped)
    end

    @testset "Grouped-binomial logit with explicit successes and failures" begin
        fit = drm(grouped_formula, Binomial(); data = d)
        p = successes ./ n
        # Include the binomial normalizing constants, not just the log kernel.
        ll = sum(log.(binomial.(n, k)) .+ k .* log.(p) .+ (n .- k) .* log1p.(-p))
        beta = log(2) .* [1, -1, 1, -2]
        check_glm(fit, beta, n .* p .* (1 .- p), ll, invlogit)
        # R's `cbind(k, n - k)` works as it is.
        check_equivalent(fit, drm(bf(@formula(cbind(k, n - k) ~ x + f)), Binomial(); data = d))
        # A proportion with the trials in `weights` is refused, as in drmTMB.
        @test_throws ErrorException drm(bf(@formula(prop ~ x + f)), Binomial();
                                        data = merge(d, (; prop = k ./ n)), weights = Float64.(n))
    end

    @testset "Poisson log and factorial normalizing constants" begin
        fit = drm(poisson_formula, Poisson(); data = d)
        ll = sum(y_cnt .* log.(count_mean) .- count_mean .- log.(factorial.(y_cnt)))
        beta = [log(2), log(2), -log(2), log(1.5)]
        check_glm(fit, beta, count_mean, ll, exp)
    end

    @testset "Known Poisson offset and intercept-shift invariance" begin
        formula_off = bf(@formula(y_cnt ~ x + f + offset(off)))
        fit = drm(formula_off, Poisson(); data = d)
        # Exposure averages one in each cell, preserving the unoffset coefficients.
        beta = [log(2), log(2), -log(2), log(1.5)]
        @test coef(fit)[1:4] ≈ beta atol = 2e-5
        eta = predict(fit, nd; type = :link)
        @test eta ≈ Xnew * coef(fit)[1:4] .+ nd.off atol = 1e-11 rtol = 1e-11
        @test predict(fit, nd; type = :response) ≈ exp.(eta) atol = 1e-12 rtol = 1e-12

        @test_throws ArgumentError predict(fit, (; x = nd.x, f = nd.f))   # no offset column

        shift = 0.5
        shifted_d = merge(d, (; off = d.off .+ shift))
        shifted_nd = merge(nd, (; off = nd.off .+ shift))
        @test predict(fit, shifted_nd; type = :link) ≈ eta .+ shift atol = 1e-11
        shifted = drm(formula_off, Poisson(); data = shifted_d)
        @test coef(shifted)[1:4] ≈ coef(fit)[1:4] .- [shift, 0, 0, 0] atol = 2e-5
        @test loglik(shifted) ≈ loglik(fit) atol = 2e-6
        @test predict(shifted, shifted_nd; type = :link) ≈ eta atol = 3e-5
        @test predict(shifted, shifted_nd; type = :response) ≈ exp.(eta) rtol = 3e-5
    end

    @testset "Integer prior weights equal row replication" begin
        w = fill(2, length(y_cnt))
        weighted = drm(poisson_formula, Poisson(); data = d, weights = w)
        duplicated = map(col -> vcat(col, col), d)
        replicated = drm(poisson_formula, Poisson(); data = duplicated)
        check_equivalent(weighted, replicated)
    end

    @testset "Complete cases match R na.omit on the model columns" begin
        x_na = Union{Missing,Float64}[x...]
        y_na = Union{Missing,Float64}[y...]
        x_na[3] = missing
        y_na[61] = missing
        d_na = (; y = y_na, x = x_na, f)
        keep = setdiff(eachindex(y), [3, 61])
        complete = (; y = y[keep], x = x[keep], f = f[keep])
        automatic = drm(gaussian_formula, Gaussian(); data = d_na)
        explicit = drm(gaussian_formula, Gaussian(); data = complete)
        check_equivalent(automatic, explicit)
    end

    # drmTMB gives an ordered factor polynomial contrasts; DRModels.jl keeps treatment contrasts.
    # The likelihood and the predictions are the same, the coefficients are not.
    @testset "Ordered factors keep treatment contrasts" begin
        plain = drm(poisson_formula, Poisson(); data = d)
        ordered = drm(poisson_formula, Poisson(); data = merge(d, (; f = categorical(f; ordered = true))))
        check_equivalent(plain, ordered)
    end

    # Text levels are ordered by character code here and by the locale in R, where English gives
    # apple, Banana, cherry. The reference level differs, so the coefficients do.
    @testset "Reference level of a text predictor with mixed-case labels" begin
        label = Dict("a" => "apple", "b" => "Banana", "c" => "cherry")
        text = merge(d, (; f = [label[v] for v in f]))
        nd_text = merge(nd, (; f = [label[v] for v in nd.f]))
        stated = merge(text, (; f = categorical(text.f; levels = ["apple", "Banana", "cherry"])))
        by_code = drm(poisson_formula, Poisson(); data = text)
        as_in_r = drm(poisson_formula, Poisson(); data = stated)
        @test coefnames(by_code)[1:4] == ["(Intercept)", "x", "f: apple", "f: cherry"]
        @test coefnames(as_in_r)[1:4] == ["(Intercept)", "x", "f: Banana", "f: cherry"]
        beta = [log(2), log(2), -log(2), log(1.5)]       # reference apple
        @test coef(as_in_r)[1:4] ≈ beta atol = 2e-5
        @test coef(by_code)[1:4] ≈ [beta[1] + beta[3], beta[2], -beta[3], beta[4] - beta[3]] atol = 2e-5
        @test loglik(by_code) ≈ loglik(as_in_r) atol = 2e-6
        @test predict(by_code, nd_text; type = :link) ≈ predict(as_in_r, nd_text; type = :link) atol = 4e-5
    end

    # R names these x, fb, fc, x:fb, x:fc.
    @testset "Coefficient names" begin
        fit = drm(bf(@formula(y ~ x * f)), Gaussian(); data = d)
        @test coefnames(fit)[1:6] == ["(Intercept)", "x", "f: b", "f: c", "x & f: b", "x & f: c"]
    end
end

# The worked examples of the Rosetta guide and the two tutorials. Each has the R code, the R
# output, and the Julia code; the R companion confirms the R output. This runs the Julia code and
# compares it with the numbers of the R output, in the order in which R prints them.
@testset "GLM worked examples: $page" for (page, heading) in [
        ("rosetta.md", "### Worked example: the same data in both languages"),
        ("tutorials/count-nbinom2.md", "## The same Poisson model in drmTMB"),
        ("tutorials/proportion-beta-binomial.md", "## Plain binomial data, in drmTMB and in DRModels.jl"),
    ]
    text = read(joinpath(@__DIR__, "..", "docs", "src", page), String)
    text = split(text, heading * "\n"; limit = 2)[2]
    block(tag) = split(split(text, "```" * tag; limit = 2)[2], "\n```"; limit = 2)[1]
    r_numbers = [parse(Float64, m.match) for m in eachmatch(r"-?\d+\.\d+", block("text"))]
    code = split(block("@example "), "\n"; limit = 2)[2]
    sandbox = Module()
    Core.eval(sandbox, :(using DRModels))
    out = include_string(sandbox, code)
    table = permutedims(hcat(out.estimate, out.std_error))       # R prints one row per coefficient
    julia_numbers = vcat(vec(table), out.loglik, (haskey(out, :link) ? out.link : Float64[]), out.response)
    @test length(julia_numbers) == length(r_numbers) >= 11
    @test maximum(abs.(julia_numbers .- r_numbers)) < 6e-6       # R prints seven digits
end

end # module
