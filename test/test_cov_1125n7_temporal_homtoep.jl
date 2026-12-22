# cov lane 1125n7 — temporal AR/HOMTOEP kernels and parsing (src/temporal.jl).
using DRModels
using Test, StatsModels, LinearAlgebra, Random

_msg(f) = try
    f()
    ""
catch e
    e isa ArgumentError ? e.msg : sprint(showerror, e)
end

function _temporal_rhs(sym::AbstractString)
    t = Core.eval(@__MODULE__, Meta.parse("@formula(y ~ $sym)"))
    return t.rhs
end

@testset "cov 1125n7: _homtoep_levinson and correlations" begin
    κ = [0.2, -0.15, 0.05]
    Φ, logv = DRModels._homtoep_levinson(κ)
    @test size(Φ) == (3, 3)
    @test length(logv) == 4
    @test all(isfinite, Φ)
    @test all(isfinite, logv)
    for m in 1:3
        @test Φ[m, m] ≈ tanh(κ[m])
    end
    ρ = DRModels._homtoep_correlations(κ)
    @test length(ρ) == 3
    @test all(abs.(ρ) .< 1)
    ρ0 = DRModels._homtoep_correlations(zeros(0))
    @test isempty(ρ0)
end

@testset "cov 1125n7: _homtoep_series against a dense Toeplitz covariance" begin
    κ = [0.3, 0.1]
    Φ, logv = DRModels._homtoep_levinson(κ)
    # Lag correlations from the partial autocorrelations (Durbin-Levinson, order 2).
    ρ1 = tanh(κ[1])
    ρ2 = ρ1^2 + tanh(κ[2]) * (1 - ρ1^2)
    R = [1 ρ1 ρ2; ρ1 1 ρ1; ρ2 ρ1 1]
    for r in ([1.2, -0.4, 0.7], [0.1, 0.5, -0.2]), σ2 in (1.0, 0.5)
        V = σ2 .* R
        @test DRModels._homtoep_series(Φ, logv, log(σ2), r) ≈ logdet(V) + dot(r, V \ r) rtol = 1e-12
    end
end

@testset "cov 1125n7: _parse_temporal_term" begin
    t = _temporal_rhs("temporal(1 | subject, time, ar1)")
    tt = DRModels._parse_temporal_term(t)
    @test tt.group == :subject
    @test tt.time == :time
    @test tt.structure == :ar1
    lbl = DRModels._temporal_label(tt)
    @test occursin("subject", lbl)
    @test occursin("ar1", lbl)
    for (bad, fragment) in (
        ("temporal(x, time, ar1)", "random-effect bar"),
        ("temporal(1 | subject)", "requires a bar term"),
        ("temporal(1 | subject, time, bad)", "`ar1`, `ou` or `homtoep`"),
        ("temporal(0 + x | subject, time, ou)", "intercept-only"),
    )
        term = _temporal_rhs(bad)
        @test_throws ArgumentError DRModels._parse_temporal_term(term)
        @test occursin(fragment, _msg(() -> DRModels._parse_temporal_term(term)))
    end
end

@testset "cov 1125n7: _collect_temporal" begin
    rhs = _temporal_rhs("1 + x + temporal(1 | id, t, homtoep)")
    cols = DRModels._collect_temporal(rhs)
    @test length(cols) == 1
    @test only(cols).structure == :homtoep
    plain = _temporal_rhs("1 + x")
    @test isempty(DRModels._collect_temporal(plain))
end

@testset "cov 1125n7: _temporal_layout homtoep validation" begin
    tt = (; group = :id, time = :occ, structure = :homtoep)
    data = (; id = repeat(1:3, inner = 3), occ = repeat([1, 2, 3], 3), y = randn(9))
    lay = DRModels._temporal_layout(tt, data; has_ordinary = false)
    @test lay.nseries == 3
    @test all(length.(lay.rows) .== 3)
    bad_frac = (; id = [1, 1, 1], occ = [1, 1.5, 2], y = zeros(3))
    msg = _msg(() -> DRModels._temporal_layout(tt, bad_frac; has_ordinary = false))
    @test occursin("cannot be fractional", msg)
    dup = (; id = [1, 1, 1], occ = [1, 1, 2], y = zeros(3))
    msg2 = _msg(() -> DRModels._temporal_layout(tt, dup; has_ordinary = false))
    @test occursin("series-time keys must be unique", msg2)
end

@testset "cov 1125n7: _temporal_smooth" begin
    hist = (
        mf = [0.1, 0.2, 0.3],
        mp = [0.0, 0.15, 0.25],
        Pf = [1.0, 0.9, 0.8],
        Pp = [1.1, 1.0, 0.95],
        a = [0.0, 0.5, 0.5],
    )
    sm = DRModels._temporal_smooth(hist)
    @test length(sm) == 3
    @test sm[end] ≈ hist.mf[end]
    @test all(isfinite, sm)
end