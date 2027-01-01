using DRModels, StableRNGs, Test

@testset "#1576: fit-based bootstrap requires named `data` argument" begin
    n = 50
    y = randn(StableRNG(3), n)
    data = (; y)
    fit = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
    rng = StableRNG(1)

    @testset "bootstrap_result" begin
        ex = try
            bootstrap_result(fit; B = 2, rng)
            nothing
        catch e
            e
        end
        @test ex isa ArgumentError
        @test occursin("data", sprint(showerror, ex))
        res = bootstrap_result(fit; data, B = 2, rng)
        @test haskey(res, :summary)
    end

    @testset "bootstrap_summary" begin
        ex = try
            bootstrap_summary(fit; B = 2, rng)
            nothing
        catch e
            e
        end
        @test ex isa ArgumentError
        @test occursin("bootstrap_summary: pass `data =`", sprint(showerror, ex))
        @test length(bootstrap_summary(fit; data, B = 2, rng)) == length(coef(fit))
    end

    # The methods for families other than Gaussian have their own guard.
    @testset "non-Gaussian fit" begin
        yp = Float64.(rand(StableRNG(2), 0:4, n))
        fitp = drm(bf(@formula(y ~ 1)), DRModels.Poisson(); data = (; y = yp))
        for f in (bootstrap_ci, bootstrap_summary, bootstrap_result)
            @test_throws "$(nameof(f)): pass `data =`" f(fitp; B = 2, rng)
        end
    end

    @testset "bootstrap_ci" begin
        ex = try
            bootstrap_ci(fit; B = 2, rng)
            nothing
        catch e
            e
        end
        @test ex isa ArgumentError
        @test occursin("data", sprint(showerror, ex))
        @test bootstrap_ci(fit; data, B = 2, rng) isa Vector
    end

    # The q=4 bootstrap is a post-fit entry point too. It takes `data` and no tree / K.
    @testset "bootstrap_sigma_a" begin
        @test_throws "bootstrap_sigma_a: pass `data =`" bootstrap_sigma_a(fit; B = 2, rng)
    end
end
