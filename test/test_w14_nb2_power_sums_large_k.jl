using Test, DRModels

# W14D-08-F3: the near-Poisson series in _nb2_loggammadiff formed Int n*(n+1)*(2n+1), which
# wraps Int64 once k exceeds about 1.7e6, corrupting the log mass.
@testset "W14D-08-F3: NB2 log-gamma difference at very large counts" begin
    function ref(r, k)                                  # same series in BigFloat (no wrap)
        setprecision(BigFloat, 256) do
            n = BigFloat(k - 1); R = BigFloat(r)
            S1 = n * (n + 1) / 2
            S2 = n * (n + 1) * (2n + 1) / 6
            S3 = S1^2
            S4 = n * (n + 1) * (2n + 1) * (3n^2 + 3n - 1) / 30
            Float64(k * log(R) + S1 / R - S2 / (2R^2) + S3 / (3R^3) - S4 / (4R^4))
        end
    end
    for (r, k) in ((5e15, 4_000_000_000), (1e13, 2_000_000), (1e13, 1_700_000), (2e9, 1000))
        @test isapprox(DRModels._nb2_loggammadiff(r, k), ref(r, k); rtol = 1e-12)
    end
    # the difference to k*log(r) is the small positive series sum, never a wrapped huge shift
    @test 0 < DRModels._nb2_loggammadiff(5e15, 4_000_000_000) - 4_000_000_000 * log(5e15) < 5_000
end
