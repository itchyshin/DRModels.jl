module TestObjectiveAtProvenanceParity

using Test
using Random: Xoshiro
using StatsModels: @formula
import Dates
import Distributions
import DRModels
using DRModels: bf, drm, coef, loglik, objective_at, drm_provenance

# Construct the complete public fixed-effect point without assuming a family-specific
# dispersion parameter name or exposing internal random-effect coordinates.
function fitted_point(fit)
    point = Dict{String,Float64}()
    for (param, names) in fit.coefnames
        any(block -> first(block) === param, fit.blocks) || continue
        isempty(names) && continue
        values = coef(fit, param)
        @test length(values) == length(names)
        for (name, value) in zip(names, values)
            point["fixef:$(param):$(name)"] = value
        end
    end
    return point
end

# Exercise all three accepted containers through both public calling conventions.
# Sorting also makes the order of the vector and NamedTuple deterministic.
function check_point(fit, saved_theta, point, expected; atol = 1e-6)
    entries = sort!(collect(pairs(point)); by = first)
    named = (; (Symbol(k) => v for (k, v) in entries)...)
    for at in (point, named, entries)
        positional = objective_at(fit, at)
        @test isequal(fit.theta, saved_theta)
        keyword = objective_at(fit; at = at)
        @test isequal(fit.theta, saved_theta)
        @test isfinite(positional)
        @test isfinite(keyword)
        @test isapprox(positional, expected; atol = atol, rtol = 0.0)
        @test isapprox(keyword, expected; atol = atol, rtol = 0.0)
        @test isapprox(positional, keyword; atol = 1e-10, rtol = 0.0)
    end
end

function check_invalid_points(fit, saved_theta, point)
    label = "fixef:mu:x"
    shifted = point[label] + 0.3
    invalid = (
        Dict{String,Float64}(),
        NamedTuple(),
        Pair{String,Float64}[],
        Dict("fixef:unknown_parameter:x" => 0.0),
        Dict("fixef:mu:unknown_coefficient" => 0.0),
        Dict("mu:x" => 0.0),
        Dict("sd:g:(Intercept)" => 0.5),
        Dict(label => NaN),
        Dict(label => Inf),
        Dict(label => -Inf),
        Dict(label => "not a number"),
        (; Symbol(label) => NaN),
        [label => Inf],
        # A failure after a valid assignment must not leak that assignment into theta.
        [label => shifted, "fixef:unknown_parameter:x" => 0.0],
        [label => shifted, "fixef:mu:(Intercept)" => NaN],
        # A bare Pair and an unlabeled numeric vector are not accepted containers.
        label => shifted,
        [shifted],
    )
    for at in invalid
        @test_throws ArgumentError objective_at(fit, at)
        @test isequal(fit.theta, saved_theta)
        @test_throws ArgumentError objective_at(fit; at = at)
        @test isequal(fit.theta, saved_theta)
    end
end

function check_objective_contract(fit; perturb_labels = ("fixef:mu:x",))
    saved_theta = copy(fit.theta)
    target = -loglik(fit)
    @test isfinite(target)
    @test all(isfinite, saved_theta)

    point = fitted_point(fit)
    @test haskey(point, "fixef:mu:(Intercept)")
    @test haskey(point, "fixef:mu:x")
    @test all(isfinite, values(point))

    @testset "complete fitted point" begin
        check_point(fit, saved_theta, point, target)
    end

    @testset "partial point and perturbations: $label" for label in perturb_labels
        @test haskey(point, label)
        # Omitting every other coefficient must preserve its fitted value.
        check_point(fit, saved_theta, Dict(label => point[label]), target)
        for delta in (-0.3, 0.3)
            partial = Dict(label => point[label] + delta)
            complete = merge(point, partial)
            shifted = objective_at(fit, complete)
            @test isequal(fit.theta, saved_theta)
            @test isfinite(shifted)
            @test shifted > target
            # Numeric equality, not just the direction of the likelihood change:
            # a partial update must agree with the complete perturbed point.
            check_point(fit, saved_theta, partial, shifted; atol = 1e-9)
            check_point(fit, saved_theta, complete, shifted; atol = 1e-9)
        end
    end

    @testset "invalid inputs and failure atomicity" begin
        check_invalid_points(fit, saved_theta, point)
    end

    # Successful and rejected evaluations must leave the original fit reusable.
    @test isequal(fit.theta, saved_theta)
    @test -loglik(fit) == target
    @test isapprox(objective_at(fit, point), target; atol = 1e-6, rtol = 0.0)
    @test isequal(fit.theta, saved_theta)
end

@testset "ft_objective_at: value-level parity across families and structures" begin
    n = 120
    # A balanced, bounded design keeps the location and scale predictors orthogonal.
    x = repeat(collect(range(-1.5, 1.5; length = 10)), 12)
    z = repeat(collect(range(-1.0, 1.0; length = 12)); inner = 10)

    @testset "Gaussian location-scale: sigma ~ z" begin
        rng = Xoshiro(0x50101)
        mu = @. 0.8 + 1.1 * x
        sigma = @. exp(-0.3 + 0.45 * z)
        y = mu .+ sigma .* randn(rng, n)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ z)), DRModels.Gaussian();
                  data = (; y, x, z))
        @test length(coef(fit, :mu)) == 2
        @test length(coef(fit, :sigma)) == 2
        check_objective_contract(fit; perturb_labels = (
            "fixef:mu:(Intercept)", "fixef:mu:x",
            "fixef:sigma:(Intercept)", "fixef:sigma:z",
        ))

        # Simultaneous updates in different coefficient blocks must also preserve
        # omitted coefficients, regardless of the order of the supplied labels.
        saved_theta = copy(fit.theta)
        point = fitted_point(fit)
        partial = Dict(
            "fixef:mu:x" => coef(fit, :mu)[2] + 0.25,
            "fixef:sigma:z" => coef(fit, :sigma)[2] - 0.25,
        )
        expected = objective_at(fit, merge(point, partial))
        @test isequal(fit.theta, saved_theta)
        @test isfinite(expected)
        @test expected > -loglik(fit)
        check_point(fit, saved_theta, partial, expected; atol = 1e-9)
        reversed = reverse(sort!(collect(pairs(partial)); by = first))
        @test isapprox(objective_at(fit; at = reversed), expected; atol = 1e-9, rtol = 0.0)
        @test isequal(fit.theta, saved_theta)
    end

    @testset "Poisson" begin
        rng = Xoshiro(0x50102)
        mu = @. exp(0.9 + 0.65 * x)
        y = [rand(rng, Distributions.Poisson(m)) for m in mu]
        fit = drm(bf(@formula(y ~ x)), DRModels.Poisson(); data = (; y, x))
        check_objective_contract(fit)
    end

    @testset "Binomial" begin
        rng = Xoshiro(0x50103)
        p = @. 1.0 / (1.0 + exp(-(-0.15 + 1.1 * x)))
        y = Int.(rand(rng, n) .< p)
        @test 0 < sum(y) < n
        fit = drm(bf(@formula(y ~ x)), DRModels.Binomial(); data = (; y, x))
        check_objective_contract(fit)
    end

    @testset "Gamma" begin
        rng = Xoshiro(0x50104)
        mu = @. exp(0.65 + 0.55 * x)
        shape = 5.0
        y = [rand(rng, Distributions.Gamma(shape, m / shape)) for m in mu]
        @test all(>(0.0), y)
        fit = drm(bf(@formula(y ~ x)), DRModels.Gamma(); data = (; y, x))
        check_objective_contract(fit)
    end

    @testset "NegBinomial2" begin
        rng = Xoshiro(0x50105)
        mu = @. exp(1.4 + 0.6 * x)
        size_nb = 2.5
        # This parameterization has variance mu + mu^2 / size_nb.
        y = [rand(rng, Distributions.NegativeBinomial(size_nb, size_nb / (size_nb + m)))
             for m in mu]
        fit = drm(bf(@formula(y ~ x)), DRModels.NegBinomial2(); data = (; y, x))
        check_objective_contract(fit)
    end

    @testset "Gaussian random intercept: (1 | g), ML" begin
        rng = Xoshiro(0x50106)
        g = repeat(1:12; inner = 10)
        u = 0.9 .* randn(rng, 12)
        y = 0.6 .+ 1.2 .* x .+ u[g] .+ 0.4 .* randn(rng, n)
        # ML is intentional: the restricted likelihood refuses mean labels.
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)),
                  DRModels.Gaussian(); data = (; y, x, g), method = :ML)
        check_objective_contract(fit; perturb_labels = (
            "fixef:mu:(Intercept)", "fixef:mu:x",
        ))
    end
end

@testset "ft_drm_provenance: build identity and UTC timestamp parity" begin
    expected_keys = (
        :package_version, :git_sha, :git_dirty, :build_time,
        :source, :reason, :queried_at,
    )
    before = floor(Int, time())
    first_call = drm_provenance()
    second_call = drm_provenance()
    after = floor(Int, time())

    for prov in (first_call, second_call)
        @test prov isa NamedTuple
        @test length(keys(prov)) == 7
        @test keys(prov) == expected_keys
        @test prov.package_version == string(pkgversion(DRModels))
        # This install deliberately has no baked git record; a live checkout
        # must not change the reported provenance.
        @test prov.git_sha === nothing
        @test prov.git_dirty === nothing
        @test prov.build_time === nothing
        @test prov.source == "unavailable"
        @test prov.reason isa String
        @test !isempty(strip(prov.reason))
        @test prov.queried_at isa String
        @test occursin(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", prov.queried_at)
        # Parsing and round-tripping reject invalid calendar dates and clock
        # fields that a shape-only regular expression would otherwise accept.
        timestamp = Dates.DateTime(chop(prov.queried_at; tail = 1))
        @test Dates.format(timestamp, "yyyy-mm-ddTHH:MM:SS") * "Z" == prov.queried_at
        @test Dates.unix2datetime(before) <= timestamp <= Dates.unix2datetime(after)
    end

    t1 = Dates.DateTime(chop(first_call.queried_at; tail = 1))
    t2 = Dates.DateTime(chop(second_call.queried_at; tail = 1))
    # Resolution is one second, so two consecutive queries may be identical.
    @test t1 <= t2
    @test first_call.queried_at <= second_call.queried_at
    for key in expected_keys[1:6]
        @test isequal(getproperty(first_call, key), getproperty(second_call, key))
    end
end

end # module TestObjectiveAtProvenanceParity
