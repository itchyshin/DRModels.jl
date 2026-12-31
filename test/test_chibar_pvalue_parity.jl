using DRModels, Test

@testset "chibar_pvalue matches drmTMB (#2138)" begin
    # Totoro, drmTMB fe68249fe0a67e2e74edbbe062f3e7ac61174790, R 4.6.1
    # pkgload::load_all(".", compile = FALSE)
    # x <- c(-Inf, -2, 0, 1e-10, 1, 3.2, 3.84, 5.99, 100, Inf, NA_real_, NaN)
    # for (q in 1:2) print(sprintf("%.17g", drmTMB::chibar_pvalue(x, q)))
    x = [-Inf, -2, 0, 1e-10, 1, 3.2, 3.84, 5.99, 100, Inf, missing, NaN]
    p1 = [0.5, 0.5, 0.5, 0.49999601057719606, 0.15865525393145707,
          0.036819135060151387, 0.025021760624352612, 0.0071936011870035801,
          7.6198530241605269e-24, 0.0]
    p2 = [0.75, 0.75, 0.75, 0.74999601056469611, 0.31028791885961543,
          0.087293264558815226, 0.061673501156940147, 0.01970275795865015,
          5.5838599223258469e-23, 0.0]

    for (q, expected) in enumerate((p1, p2))
        @testset "q = $q" begin
            actual = chibar_pvalue(x, q)
            @test length(actual) == length(x)
            # Compare each tail separately so a zero at statistic 100 would fail.
            for i in eachindex(expected)
                @test actual[i] ≈ expected[i] rtol = 1e-12 atol = 0
            end
            @test ismissing(actual[11])
            @test isnan(actual[12])
            @test chibar_pvalue(3.2; q = float(q)) ≈ expected[6] rtol = 1e-12
        end
    end

    @test chibar_pvalue(3.2) ≈ p1[6] rtol = 1e-12
    @test chibar_pvalue([1, 3.2]; q = 2) ≈ p2[5:6] rtol = 1e-12
    @test chibar_pvalue(Float64[]) isa Vector{Float64}
    @test isempty(chibar_pvalue(Float64[]))
    @test ismissing(chibar_pvalue(missing))
    # drmTMB::chibar_pvalue(matrix(1:4, 2)) drops dimensions in column order.
    @test chibar_pvalue(reshape(1:4, 2, 2)) ≈
          [0.15865525393145707, 0.078649603525142234,
           0.041632258331775279, 0.022750131948179236] rtol = 1e-12

    for q in (0, 3, 1.5, true, missing, [1, 2])
        @test_throws ArgumentError chibar_pvalue(3.2, q)
        @test_throws ArgumentError chibar_pvalue(Float64[], q)
    end
    for stat in ("3", true, ["3"], [true, false])
        @test_throws ArgumentError chibar_pvalue(stat)
    end
end
