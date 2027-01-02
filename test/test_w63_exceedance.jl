module W63ExceedanceTests

using DRModels, DelimitedFiles, Test

include(joinpath(@__DIR__, "..", "tools", "DrmTMBExceedance.jl"))
using .DrmTMBExceedance: DrmTMBExceedanceRule

const fixture = joinpath(@__DIR__, "fixtures", "w63_exceedance")

function read_columns(file)
    values, header = readdlm(joinpath(fixture, file), ',', Float64; header=true)
    names = Tuple(Symbol.(vec(header)))
    return NamedTuple{names}(Tuple(eachcol(values)))
end

tail(fit, threshold; kwargs...) = exceedance(DrmTMBExceedanceRule(), fit, threshold; kwargs...)

@testset "#2050 native drmTMB exceedance on random-intercept fits" begin
    training = read_columns("data.csv")
    data = merge(training, (; g=Int.(training.g), ordinal=Int.(training.ordinal)))
    fitted_r = read_columns("fitted.csv")
    fresh_r = read_columns("fresh.csv")
    newdata = (; x=fresh_r.x)
    sigma_form = @formula(sigma ~ x)
    fits = (
        gaussian=drm(bf(@formula(gaussian ~ x + (1 | g)), sigma_form), Gaussian(); data),
        lognormal=drm(bf(@formula(lognormal ~ x + (1 | g)), sigma_form), DRModels.LogNormal(); data),
        ordinal=drm(bf(@formula(ordinal ~ x + (1 | g))), CumulativeLogit(); data, marginal=:Laplace),
    )
    cutoffs = (gaussian=1.1, lognormal=1.6, ordinal=1.75)
    for (name, fit) in pairs(fits)
        @testset "$name" begin
            @test is_converged(fit)
            theta = copy(coef(fit))
            cutoff = cutoffs[name]
            # Compare modes on all training rows and fixed predictions on a permuted grid,
            # with a duplicated design row carrying a different threshold.
            for (reference, threshold, nd) in ((fitted_r, cutoff, nothing),
                                                (fresh_r, fresh_r[name], newdata))
                upper = tail(fit, threshold; newdata=nd)
                lower = tail(fit, threshold; newdata=nd, lower_tail=true)
                for (prob, direction) in ((upper, :upper), (lower, :lower))
                    @test prob isa ExceedanceVector
                    @test !prob.calibrated
                    expected = reference[Symbol(name, :_, direction)]
                    @test length(prob) == length(expected)
                    for i in eachindex(expected)
                        @test prob[i] ≈ expected[i] atol=5e-6
                    end
                end
                @test all(isapprox.(upper .+ lower, 1.0; atol=2e-15))
            end
            conditional = tail(fit, cutoff)
            population = tail(fit, cutoff; newdata=(; data.x))
            @test maximum(abs, conditional .- population) > 0.1
            @test coef(fit) == theta
            @test tail(fit, [cutoff]) == conditional
            @test tail(fit, fill(cutoff, length(conditional))) == conditional
            @test all(isnan, tail(fit, NaN))
            @test all(isnan, tail(fit, NaN; lower_tail=true))
            @test all(iszero, tail(fit, Inf))
            @test all(isone, tail(fit, -Inf))
            @test all(isone, tail(fit, Inf; lower_tail=true))
            @test all(iszero, tail(fit, -Inf; lower_tail=true))
            @test_throws ArgumentError tail(fit, [cutoff, cutoff])
            @test_throws ArgumentError tail(fit, "1.75")
            @test_throws ArgumentError tail(fit, cutoff; response=1)
        end
    end

    @testset "ordinal cutoffs at the category edges" begin
        fit = fits.ordinal
        for lower_tail in (false, true)
            @test tail(fit, 1; newdata, lower_tail) == tail(fit, 1.75; newdata, lower_tail)
            @test tail(fit, 2; newdata, lower_tail) == tail(fit, 2.99; newdata, lower_tail)
            @test tail(fit, prevfloat(2.0); newdata, lower_tail) != tail(fit, 2; newdata, lower_tail)
        end
        @test all(isone, tail(fit, 0.999; newdata))
        @test all(iszero, tail(fit, 4; newdata))
        @test all(isone, tail(fit, big"-1e50"; newdata))
        @test all(iszero, tail(fit, big"1e50"; newdata))

        cut = first(coef(fit, :cutpoints))
        slope = only(coef(fit, :mu))
        small_tail = exp(-80) / (1 + exp(-80))
        @test only(tail(fit, 1.75; newdata=(x=[(cut - 80) / slope],))) ≈ small_tail rtol=1e-12
        @test only(tail(fit, 1.75; newdata=(x=[(cut + 80) / slope],), lower_tail=true)) ≈ small_tail rtol=1e-12
    end

    @testset "continuous tails and explicit scope" begin
        fixed = drm(bf(@formula(gaussian ~ x), sigma_form), Gaussian(); data)
        @test tail(fixed, 1.1) ≈ exceedance(fixed, 1.1) atol=1e-14
        @test tail(fixed, 1.1; newdata) ≈ exceedance(fixed, 1.1, newdata) atol=1e-14
        @test_throws ArgumentError exceedance(fits.gaussian, 1.1)
        @test all(isone, tail(fits.lognormal, 0))
        @test all(iszero, tail(fits.lognormal, -1; lower_tail=true))

        meta_data = merge(data, (; v=fill(0.1, length(data.x))))
        meta = drm(bf(@formula(gaussian ~ x + meta_V(v))), Gaussian(); data=meta_data)
        @test_throws ArgumentError tail(meta, 1.1)
        pois = drm(bf(@formula(ordinal ~ x)), Poisson(); data)
        @test_throws ArgumentError tail(pois, 2)
    end
end

end
