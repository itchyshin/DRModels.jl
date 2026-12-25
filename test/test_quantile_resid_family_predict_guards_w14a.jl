module TestQuantileResidFamilyPredictGuardsW14A

using Test
import Random
import Distributions
import DRModels

const D = DRModels
const P = Distributions
fresh_rng() = Random.Xoshiro(20261225)

function conditional(fam, μ, scales = Dict(); i = 1, kwargs...)
    return D._conditional_dist(fam, i; μ = μ, scales = scales,
        obs = Dict{Symbol,Vector{Float64}}(), kwargs...)
end

@testset "Wave 14A: family, residual and cumulative prediction contracts" begin
    @testset "Distribution marker identity and parameter rejection" begin
        for name in (:Poisson, :Gamma, :Beta, :LogNormal, :SkewNormal)
            @test getfield(D, name) === getfield(P, name)
        end
        defaults = (D.Poisson(), D.Gamma(), D.Beta(), D.LogNormal(),
                    D.SkewNormal(), P.Binomial())
        for fam in defaults
            @test D._check_family_object(fam) === nothing
        end
        @test D._check_family_object(defaults) === nothing
        @test D._check_family_object(()) === nothing
        @test D._check_family_object((D.Gaussian(), (D.Poisson(), D.Beta()))) === nothing
        @test D._check_family_object(D.Gaussian()) === nothing
        @test D._check_family_object(D.Poisson(1.0)) === nothing
        for fam in (D.Poisson(3.0), D.Gamma(2.0, 5.0), D.Beta(2.0, 3.0),
                    D.LogNormal(1.0, 0.5), D.SkewNormal(0.0, 1.0, 2.0),
                    P.Binomial(5, 0.3))
            @test_throws ArgumentError D._check_family_object(fam)
            @test_throws ArgumentError D._check_family_object((D.Gaussian(), (fam,)))
        end
        for x in (NaN, Inf, -Inf)
            bad = P.Poisson(x; check_args = false)
            @test_throws ArgumentError D._check_family_object(bad)
        end
        err = try
            D._check_family_object(P.Binomial(10, 0.5))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("cbind(successes, failures)", sprint(showerror, err))
    end

    @testset "Row, scale and shape guards" begin
        @test D._qr_row([1.0, 2.0], 2, :mu) == 2.0
        @test D._qr_row((1.0,), 1, :mu) == 1.0
        @test D._qr_positive(2, :sigma) === 2
        @test D._qr_probability(0.0, :p) === 0.0
        @test D._qr_probability(1.0, :p) === 1.0
        for bad in (NaN, Inf, -Inf, missing, "bad")
            @test_throws ArgumentError D._qr_finite(bad, :mu)
        end
        for i in (0, -1, 2, 1.5, true)
            @test_throws ArgumentError D._qr_row([1.0], i, :mu)
        end
        @test_throws ArgumentError D._qr_row(1.0, 1, :mu)
        @test_throws ArgumentError D._qr_row(Float64[], 1, :mu)
        @test_throws ArgumentError D._qr_scale(Dict(), :sigma, 1, 1)
        @test_throws ArgumentError D._qr_scale(Dict(:sigma => [1.0]), :sigma, 1, 2)
        @test_throws ArgumentError D._qr_scale(Dict(:sigma => 1.0), :sigma, 1, 1)
        @test D._qr_precision(Dict(:sigma => [0.5]), 1, 1) == 4.0
        @test_throws ArgumentError D._qr_precision(Dict(:sigma => [1e-300]), 1, 1)
        @test_throws DomainError D._qr_precision(Dict(:sigma => [1e300]), 1, 1)
        for bad in (-1.0, 0.0)
            @test_throws DomainError D._qr_positive(bad, :sigma)
        end
        for bad in (-0.01, 1.01)
            @test_throws DomainError D._qr_probability(bad, :p)
        end
        @test D._qr_row_lengths([1.0], [2.0], Dict(:sigma => [1.0]), (:sigma,)) == 1
        @test D._qr_row_lengths(Float64[], Float64[], Dict(), ()) == 0
        @test_throws ArgumentError D._qr_row_lengths([1.0], Float64[], Dict(), ())
        @test_throws ArgumentError D._qr_row_lengths([1.0], [1.0], Dict(), (:sigma,))
        @test_throws ArgumentError D._qr_row_lengths([1.0], [1.0], Dict(:sigma => [1.0, 2.0]), (:sigma,))
    end

    @testset "Continuous conditional parameter conventions" begin
        scales = Dict(:sigma => [0.5, 2.0], :nu => [5.0, 7.0])
        g = conditional(D.Gaussian(), [3.0, -2.0], scales; i = 2)
        @test g isa P.Normal
        @test P.params(g) == (-2.0, 2.0)
        t = conditional(D.Student(), [3.0, -2.0], scales)
        @test P.cdf(t, 3.0) ≈ 0.5
        @test P.cdf(t, 3.5) ≈ P.cdf(P.TDist(5.0), 1.0)
        ln = conditional(D.LogNormal(), [exp(-50.0)], Dict(:sigma => [0.4]))
        @test P.params(ln)[1] ≈ -50.0
        @test P.params(ln)[2] == 0.4
        @test D._lognormal_meanlog(0.0) == log(floatmin(Float64))
        @test D._lognormal_meanlog(1e-30) ≈ log(1e-30)
        @test_throws DomainError D._lognormal_meanlog(-1.0)
        @test_throws ArgumentError D._lognormal_meanlog(Inf)
        @test_throws ArgumentError D._lognormal_meanlog(NaN)
        gamma_plain = conditional(D.Gamma(), [8.0], Dict(:sigma => [0.5]))
        gamma_shape = conditional(D.Gamma(), [8.0], Dict(:sigma => [4.0]); gamma_sigma_is_shape = true)
        @test P.params(gamma_plain) == (4.0, 2.0)
        @test P.params(gamma_shape) == P.params(gamma_plain)
        @test P.mean(gamma_plain) ≈ 8.0
        beta = conditional(D.Beta(), [0.25], Dict(:sigma => [0.5]))
        @test P.params(beta) == (1.0, 3.0)
        @test P.mean(beta) ≈ 0.25
        for m in (0.0, 1.0)
            d = conditional(D.Beta(), [m], Dict(:sigma => [0.5]))
            @test all(>(0), P.params(d))
            @test isfinite(P.mean(d))
        end
        for fam in (D.Gaussian(), D.Student(), D.LogNormal(), D.Gamma(), D.Beta())
            @test D._is_continuous_family(fam)
            @test_throws ArgumentError conditional(fam, [NaN], Dict(:sigma => [1.0], :nu => [3.0]))
            @test_throws ArgumentError conditional(fam, [0.5], Dict())
            @test_throws ArgumentError conditional(fam, [0.5], Dict(:sigma => [1.0, 2.0], :nu => [3.0]))
            @test_throws ArgumentError conditional(fam, [0.5], Dict(:sigma => [Inf], :nu => [3.0]))
            @test_throws DomainError conditional(fam, [0.5], Dict(:sigma => [0.0], :nu => [3.0]))
            @test_throws DomainError conditional(fam, [0.5], Dict(:sigma => [-1.0], :nu => [3.0]))
        end
        @test_throws DomainError conditional(D.Gamma(), [0.0], Dict(:sigma => [1.0]))
        @test_throws DomainError conditional(D.Beta(), [1.1], Dict(:sigma => [1.0]))
        @test_throws DomainError conditional(D.Student(), [0.0], Dict(:sigma => [1.0], :nu => [0.0]))
        @test_throws ArgumentError conditional(D.Student(), [0.0], Dict(:sigma => [1.0], :nu => [NaN]))
        @test_throws ArgumentError conditional(D.Gaussian(), [1.0], Dict(:sigma => [1.0]); i = 2)
    end

    @testset "Count and binomial distributions" begin
        for fam in (D.Poisson(), D.TruncatedPoisson())
            @test !D._is_continuous_family(fam)
            @test P.params(conditional(fam, [2.5])) == (2.5,)
            @test P.mean(conditional(fam, [0.0])) == 0.0
            @test_throws DomainError conditional(fam, [-1.0])
            @test_throws ArgumentError conditional(fam, [Inf])
            @test_throws ArgumentError conditional(fam, [NaN])
        end
        for fam in (D.NegBinomial2(), D.TruncatedNegBinomial2())
            @test !D._is_continuous_family(fam)
            d = conditional(fam, [6.0], Dict(:sigma => [0.5]))
            @test d isa P.NegativeBinomial
            @test P.params(d) == (4.0, 0.4)
            @test P.mean(d) ≈ 6.0
            @test conditional(fam, [2.0], Dict(:sigma => [1e-8])) isa P.Poisson
            @test_throws DomainError conditional(fam, [-1.0], Dict(:sigma => [1.0]))
            @test_throws DomainError conditional(fam, [1.0], Dict(:sigma => [0.0]))
        end
        @test D._nb2_conditional(1e10, 1.0) isa P.NegativeBinomial
        @test D._nb2_conditional(1e11, 1.0) isa P.Poisson
        @test P.params(D._nb2_conditional(1e308, 1e308))[2] ≈ 0.5
        @test_throws ArgumentError D._nb2_conditional(Inf, 1.0)
        @test_throws DomainError D._nb2_conditional(0.0, 1.0)
        @test_throws ArgumentError D._nb2_conditional(1.0, NaN)
        scales = Dict(:trials => [8.0], :sigma => [0.5])
        bin = conditional(D.Binomial(), [0.25], scales)
        bb = conditional(D.BetaBinomial(), [0.25], scales)
        @test P.params(bin) == (8, 0.25)
        @test P.params(bb) == (8, 1.0, 3.0)
        @test P.mean(bin) ≈ P.mean(bb)
        for fam in (D.Binomial(), D.BetaBinomial())
            @test !D._is_continuous_family(fam)
            @test D._pit_obs(fam, 1; obs = Dict(:mu => [0.375]), scales = scales) === 3
            @test D._pit_obs(fam, 1; obs = Dict(:mu => [1.0]), scales = scales) === 8
            @test D._pit_obs(fam, 1; obs = Dict(:mu => [0.0]), scales = scales) === 0
            @test_throws ArgumentError D._pit_obs(fam, 1; obs = Dict(), scales = scales)
            @test_throws DomainError D._pit_obs(fam, 1; obs = Dict(:mu => [1.2]), scales = scales)
            @test_throws DomainError conditional(fam, [-0.1], scales)
            @test_throws DomainError conditional(fam, [1.1], scales)
            @test_throws ArgumentError conditional(fam, [0.5], Dict(:sigma => [1.0]))
            for n in (0.0, -1.0, 2.5)
                @test_throws DomainError conditional(fam, [0.5], Dict(:trials => [n], :sigma => [1.0]))
            end
            for n in (Inf, NaN)
                @test_throws ArgumentError conditional(fam, [0.5], Dict(:trials => [n], :sigma => [1.0]))
            end
        end
        @test P.params(conditional(D.Binomial(), [0.0], scales))[2] == eps()
        @test P.params(conditional(D.Binomial(), [1.0], scales))[2] == 1 - eps()
        @test D._binomial_exact_link(D.Binomial(), 0.5) ≈ 0.0 atol = 1e-15
        @test isfinite(D._binomial_exact_link(D.Binomial(), 0.0))
        @test_throws DomainError D._binomial_exact_link(D.Binomial(), 1.5)
        @test_throws ArgumentError D._binomial_exact_link(D.Binomial(), NaN)
    end

    @testset "PIT tails, underflow and truncation" begin
        N = P.Normal()
        @test D._pit_normal_quantile(0.5, 0.5) ≈ 0.0 atol = 1e-15
        for z in (-12.0, -3.0, 3.0, 12.0)
            @test D._pit_normal_quantile(P.cdf(N, z), P.ccdf(N, z)) ≈ z rtol = 1e-12
        end
        @test D._pit_normal_quantile(1.0, 1e-25) > 8.0
        @test D._pit_normal_quantile(1e-25, 1.0) < -8.0
        @test isfinite(D._pit_normal_quantile(0.0, 1.0))
        @test D._pit_normal_quantile(0.0, 1.0) == -D._pit_normal_quantile(1.0, 0.0)
        @test isnan(D._pit_normal_quantile(NaN, 0.5))
        @test isnan(D._pit_normal_quantile(0.5, NaN))
        @test isfinite(D._pit_normal_quantile(1 + eps(), 0.0))
        @test_throws DomainError D._pit_normal_quantile(-0.1, 1.0)
        @test_throws DomainError D._pit_normal_quantile(1.2, 0.0)
        @test_throws DomainError D._pit_normal_quantile(0.0, Inf)
        λ = 2.5
        pois = P.Poisson(λ)
        nb = P.NegativeBinomial(4.0, 4.0 / (4.0 + λ))
        for y in 1:5
            for (interval, dist) in ((D._ztpois_pit_interval(λ, y), pois),
                                     (D._ztnb2_pit_interval(4.0, λ, y), nb))
                a, b = interval
                p0 = P.pdf(dist, 0)
                @test a ≈ (P.cdf(dist, y - 1) - p0) / (1 - p0) atol = 1e-12
                @test b ≈ (P.cdf(dist, y) - p0) / (1 - p0) atol = 1e-12
                @test b - a ≈ P.pdf(dist, y) / (1 - p0) atol = 1e-12
                @test 0 <= a <= b <= 1 + 1e-12
            end
        end
        @test D._ztpois_pit_interval(λ, 2.0) == D._ztpois_pit_interval(λ, 2)
        @test D._ztnb2_pit_interval(4.0, 0.0, 1) == (0.0, 1.0)
        @test D._ztnb2_pit_interval(4.0, 0.0, 2) == (1.0, 1.0)
        @test all(isfinite, D._ztpois_pit_interval(1e-100, 1))
        @test all(isfinite, D._ztnb2_pit_interval(1e18, 2.0, 1))
        for y in (-1, 0, 1.5)
            @test_throws DomainError D._ztpois_pit_interval(λ, y)
            @test_throws DomainError D._ztnb2_pit_interval(2.0, λ, y)
        end
        @test_throws ArgumentError D._ztpois_pit_interval(λ, NaN)
        @test_throws ArgumentError D._ztnb2_pit_interval(2.0, λ, Inf)
        @test_throws DomainError D._ztpois_pit_interval(0.0, 1)
        @test_throws DomainError D._ztpois_pit_interval(-1.0, 1)
        @test_throws ArgumentError D._ztpois_pit_interval(Inf, 1)
        @test_throws DomainError D._ztnb2_pit_interval(0.0, 1.0, 1)
        @test_throws DomainError D._ztnb2_pit_interval(1.0, -1.0, 1)
        @test_throws ArgumentError D._ztnb2_pit_interval(NaN, 1.0, 1)
    end

    @testset "RNG and reference contract" begin
        for reference in (:marginal, :plugin)
            rng = fresh_rng()
            @test D._qr_reference_rng(reference, rng) === nothing
            @test rand(rng) == rand(fresh_rng())
        end
        @test_throws ArgumentError D._qr_reference_rng(:unknown, fresh_rng())
        for rng in (nothing, 42, :seed, "rng")
            @test_throws ArgumentError D._qr_reference_rng(:marginal, rng)
        end
    end

    @testset "Ordinal PIT: category boundaries, draw order and cutpoints" begin
        y = [1.0, 2.0, 3.0, 2.0]
        η = [-0.5, 0.0, 1.0, -1.0]
        cuts = [-0.7, 0.9]
        lo, hi = eps(), 1 - eps()
        @test D._qr_cumulative_inputs(y, η, cuts) == 3
        @test D._qr_cumulative_inputs([1, 2], [0.0, 0.0], [0.0]) == 2
        @test D._qr_cumulative_inputs(Float64[], Float64[], [0.0]) == 2
        rng = fresh_rng()
        actual = D._qr_cumulative_draws(y, η, cuts, rng, lo, hi)
        expected_rng = fresh_rng()
        expected = Float64[]
        logistic(x) = inv(1 + exp(-x))
        for i in eachindex(y)
            k = Int(y[i])
            a = k == 1 ? 0.0 : logistic(cuts[k - 1] - η[i])
            b = k == 3 ? 1.0 : logistic(cuts[k] - η[i])
            u = a + (b - a) * rand(expected_rng)
            push!(expected, P.quantile(P.Normal(), clamp(u, lo, hi)))
            @test a <= P.cdf(P.Normal(), actual[i]) <= b
        end
        @test actual isa Vector{Float64}
        @test actual ≈ expected atol = 1e-13
        @test rand(rng) == rand(expected_rng)
        @test actual == D._qr_cumulative_draws(y, η, cuts, fresh_rng(), lo, hi)
        with_missing = copy(y)
        with_missing[2] = NaN
        dropped = D._qr_cumulative_draws(with_missing, η, cuts, fresh_rng(), lo, hi)
        @test isnan(dropped[2])
        @test dropped[[1, 3, 4]] == actual[[1, 3, 4]]
        @test all(isfinite, D._qr_cumulative_draws([1, 2], [1000.0, -1000.0], [0.0], fresh_rng(), lo, hi))
        @test isempty(D._qr_cumulative_draws(Float64[], Float64[], [0.0], fresh_rng(), lo, hi))
        for badcuts in (Float64[], [0.0, 0.0], [1.0, -1.0], [NaN], [Inf], [-Inf])
            @test_throws ArgumentError D._qr_cumulative_inputs([1.0], [0.0], badcuts)
        end
        for bady in (0.0, -1.0, 1.5, 4.0)
            @test_throws DomainError D._qr_cumulative_inputs([bady], [0.0], cuts)
        end
        @test_throws ArgumentError D._qr_cumulative_inputs([Inf], [0.0], cuts)
        @test_throws ArgumentError D._qr_cumulative_inputs([1.0], [Inf], cuts)
        @test_throws ArgumentError D._qr_cumulative_inputs([1.0], [NaN], cuts)
        @test_throws ArgumentError D._qr_cumulative_inputs(y, [0.0], cuts)
        @test_throws ArgumentError D._qr_cumulative_inputs(y, η, reshape(cuts, 1, 2))
        @test_throws ArgumentError D._qr_cumulative_draws(y, η, cuts, nothing, lo, hi)
        @test_throws ArgumentError D._qr_cumulative_draws(y, η, cuts, fresh_rng(), 0.0, hi)
        @test_throws ArgumentError D._qr_cumulative_draws(y, η, cuts, fresh_rng(), lo, 1.0)
        @test_throws ArgumentError D._qr_cumulative_draws(y, η, cuts, fresh_rng(), 0.8, 0.2)
        bad_rng = fresh_rng()
        @test_throws ArgumentError D._qr_cumulative_draws(y, η, [0.0, 0.0], bad_rng, lo, hi)
        @test rand(bad_rng) == rand(fresh_rng())
    end

    @testset "Cumulative prediction: projected design, offset and finite values" begin
        X = [1.0 2.0; -1.0 3.0; 0.0 -0.5]
        β = [2.0, -1.0]
        off = [0.25, -0.5, 1.0]
        X0, β0, off0 = copy(X), copy(β), copy(off)
        @test D._cumulative_predict_eta(X, β, nothing, :mu) == X * β
        @test D._cumulative_predict_eta(X, β, off, :mu) == X * β .+ off
        @test D._cumulative_predict_eta(X, β, 0.25, :mu) == X * β .+ 0.25
        @test D._cumulative_predict_eta(X, β, view(off, :), :mu) == X * β .+ off
        @test D._cumulative_predict_eta(zeros(3, 0), Float64[], nothing, :mu) == zeros(3)
        @test D._cumulative_predict_eta(zeros(3, 0), Float64[], off, :mu) == off
        @test isempty(D._cumulative_predict_eta(zeros(0, 2), β, Float64[], :mu))
        @test X == X0 && β == β0 && off == off0
        @test_throws ArgumentError D._cumulative_predict_eta(X, [1.0], nothing, :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(X, [1.0, 2.0, 3.0], nothing, :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(X, β, [1.0], :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(X, β, [1.0, 2.0], :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(X, β, reshape(off, 3, 1), :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(X, β, :bad, :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(vec(X), β, nothing, :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(X, reshape(β, 2, 1), nothing, :mu)
        for bad in (NaN, Inf, -Inf)
            badX = copy(X); badX[2, 1] = bad
            badβ = copy(β); badβ[1] = bad
            badoff = copy(off); badoff[3] = bad
            @test_throws ArgumentError D._cumulative_predict_eta(badX, β, nothing, :mu)
            @test_throws ArgumentError D._cumulative_predict_eta(X, badβ, nothing, :mu)
            @test_throws ArgumentError D._cumulative_predict_eta(X, β, badoff, :mu)
            @test_throws ArgumentError D._cumulative_predict_eta(X, β, bad, :mu)
        end
        @test_throws ArgumentError D._cumulative_predict_eta(reshape([1e308], 1, 1), [2.0], nothing, :mu)
        @test_throws ArgumentError D._cumulative_predict_eta(reshape([1e308], 1, 1), [1.0], 1e308, :mu)
    end
end

end # module TestQuantileResidFamilyPredictGuardsW14A
