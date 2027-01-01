# refs #1971: staged association must refuse a formula that removes its intercept.
# `@formula(alpha ~ 0)` is a ConstantTerm, so the intercept-only check used to
# accept it and the scalar fit still estimated an intercept. drmTMB refuses the
# same constant-zero formula. Predictor formulas that omit the intercept
# (`0 + x`) must stay refused as well.
using DRModels
using Test, Random

_assoc_err(f) = try
    f()
    nothing
catch e
    e
end

@testset "staged association refuses intercept-removing formulas (refs #1971)" begin
    rng = MersenneTwister(1971)
    n = 80
    x = randn(rng, n)
    y = 0.3 .+ 0.5 .* x .+ randn(rng, n)
    z = Float64.(rand(rng, n) .> 0.4)
    data = (; y, z, x)
    fg = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
    fb = drm(bf(@formula(z ~ x)), Binomial(); data = data)

    a_default = associate_pairs(fg, fb; kernel = latent_normal())
    a_one = associate_pairs(fg, fb; kernel = latent_normal(),
                            association = @formula(alpha ~ 1))
    @test a_one.eta == a_default.eta
    @test a_one.coefnames == ["(Intercept)"]

    @testset "constant-zero formulas are refused" begin
        for assoc in (@formula(alpha ~ 0), @formula(alpha ~ 0.0),
                      @formula(alpha ~ 0 + 0))
            err = _assoc_err(() -> associate_pairs(fg, fb; kernel = latent_normal(),
                                                   association = assoc))
            @test err isa ArgumentError
            @test err isa ArgumentError &&
                occursin("must include an intercept", sprint(showerror, err))
        end
    end

    @testset "predictor formulas that omit the intercept are refused" begin
        for assoc in (@formula(alpha ~ 0 + x), @formula(alpha ~ -0 + x))
            err = _assoc_err(() -> associate_pairs(fg, fb; kernel = latent_normal(),
                                                   association = assoc))
            @test err isa ArgumentError
            @test err isa ArgumentError &&
                occursin("must include an intercept", sprint(showerror, err))
        end
    end

    @testset "biv_associate forwards the same intercept refusal" begin
        f1 = bf(@formula(y ~ x), @formula(sigma ~ 1))
        f2 = bf(@formula(z ~ x))
        err = _assoc_err(() -> biv_associate(f1, f2, (Gaussian(), Binomial());
                                             data = data,
                                             association = @formula(alpha ~ 0)))
        @test err isa ArgumentError
        @test err isa ArgumentError &&
            occursin("must include an intercept", sprint(showerror, err))
    end
end
