module TestW23BBoundaryDiagnosticsParity

using Test
import DRModels as D

function fixture(g; h = nothing, logsigma = 0.0, residual = :sigma)
    modes = Dict(:g => g)
    h === nothing || (modes[:h] = h)
    names = h === nothing ? ["g"] : ["g", "h"]
    p = 2 + length(names)
    fit = D.DrmFit(D.Gaussian(), [:mu => 1:1, residual => 2:2, :resd => 3:p],
        [:mu => ["(Intercept)"], residual => ["(Intercept)"], :resd => names],
        [0.0, logsigma, zeros(length(names))...], zeros(p, p), -10.0, 4, true,
        Dict(:mu => ones(4)), Dict(:mu => ones(4)), Dict{Symbol,Vector{Float64}}())
    return D._withranef(fit, modes)
end

@testset "BLUP scales and variance ratios" begin
    for b in (Float64[], [NaN], [1.0, Inf], [-Inf], nothing)
        @test D._blup_rms(b) === nothing
    end
    for x in (1e-200, 1e200, 10^10)
        @test D._blup_rms([x, -x]) ≈ x
    end
    for b in (Float64[], [NaN], [Inf])
        @test D._variance_boundary(fixture(b)) === nothing
    end
    @test D._variance_boundary(fixture([1.0]; logsigma = NaN)) === nothing
    fit = fixture([4.0, -4.0])
    for ratio in (0, -1, Inf, -Inf, NaN)
        @test_throws ArgumentError D._variance_boundary(fit; ratio)
    end
    exact = D._variance_boundary(fit; ratio = 0.25)
    @test !exact.residual_at_boundary
    @test D._variance_boundary_message(exact) === nothing
    vb = D._variance_boundary(fit; ratio = 0.3)
    @test vb.residual_at_boundary
    @test occursin("boundary cut 0.3", D._variance_boundary_message(vb))
    small = fixture([0.25]; residual = :resid)
    @test isempty(D._variance_boundary(small; ratio = 0.25).structured_at_boundary)
    vb = D._variance_boundary(small; ratio = 0.3)
    @test vb.structured_at_boundary == [:g]
    @test occursin("boundary cut 0.3", D._variance_boundary_message(vb))

    zero = D._variance_boundary(fixture(zeros(4)))
    @test zero.one_obs_per_group
    @test zero.residual_ratio == Inf
    @test !zero.residual_at_boundary
    @test zero.structured_at_boundary == [:g]
    custom = D._variance_boundary(fixture(zeros(4)); ratio = 0.01)
    @test occursin("ONE observation per group", D._variance_boundary_message(custom))
    mixed = D._variance_boundary(fixture([1e200]; h = [1.0]))
    @test mixed.residual_ratio ≈ 1e-200
    @test mixed.structured_ratios[:g] ≈ 1e200 / sqrt(2)
    @test mixed.structured_ratios[:h] ≈ 1e-200
    @test mixed.residual_at_boundary
    @test mixed.structured_at_boundary == [:h]
    @test occursin("boundary cut 1e-3", D._variance_boundary_message(mixed))
    @test D._variance_boundary(fixture([1e10])).structured_ratios[:g] ≈ 1e10
end

@testset "clamp bounds and finite fitted ranges" begin
    for (lo, hi) in ((2, 1), (-Inf, 2), (1, Inf), (NaN, 1), (0, NaN))
        @test_throws ArgumentError D._warn_at_clamp("test", ["x" => (Float64[], lo, hi)])
    end
    interior = ["x" => ([NaN, -Inf, Inf], -1, 1), "y" => (Float64[], -1, 1),
                "z" => ([-0.998, 0.998], -1, 1)]
    @test isempty(@test_logs D._warn_at_clamp("test", interior))
    checks = ["x" => ([NaN, -0.9995, 0.9995, Inf], -1, 1)]
    hits = @test_logs (:warn, r"lower clamp.*upper clamp") D._warn_at_clamp("test", checks)
    @test length(hits) == 1
    @test startswith(only(hits), "x at its lower clamp -1")
    @test occursin("upper clamp 1", only(hits))
    @test !occursin("Inf", only(hits))
    quiet = @test_logs D._without_boundary_warnings(() -> D._warn_at_clamp("test", checks))
    @test quiet == hits

    fit = fixture([1.0]; h = [2.0])
    fit.theta[3:4] .= [-8.0, Inf]
    @test_logs (:warn, r"lower clamp") D._warn_laplace_clamp(fit)
    @test fit.scales[:optimizer_logsd_bound] == [-8.0]
end

@testset "quiet refits restore task state on every exit" begin
    tls = task_local_storage()
    key = :drm_quiet_boundary
    present = haskey(tls, key)
    saved = get(tls, key, nothing)
    try
        delete!(tls, key)
        @test D._without_boundary_warnings(() -> 42) == 42
        @test !haskey(tls, key)
        @test_throws ErrorException D._without_boundary_warnings(() -> error("refit"))
        @test !haskey(tls, key)
        for old in (false, true, nothing)
            tls[key] = old
            D._without_boundary_warnings() do
                @test tls[key] === true
                @test_throws ErrorException D._without_boundary_warnings(() -> error("inner"))
                @test tls[key] === true
            end
            @test tls[key] === old
        end
    finally
        present ? (tls[key] = saved) : delete!(tls, key)
    end
end

end
