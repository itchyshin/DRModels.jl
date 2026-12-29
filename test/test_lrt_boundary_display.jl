# Readable display for boundary likelihood-ratio test results (Refs #2081).
using DRModels
using Test, Random
using Distributions: Chisq, ccdf
using Printf: @sprintf

# Test-local copy of a DrmFit with `loglik` (and `ml_loglik`) replaced.
function _lrt_disp_with_loglik(f::DrmFit, ll::Real)
    fns = fieldnames(typeof(f))
    vals = Any[getfield(f, k) for k in fns]
    vals[findfirst(==(:loglik), fns)] = Float64(ll)
    vals[findfirst(==(:ml_loglik), fns)] = Float64(ll)
    return typeof(f).name.wrapper(vals...)
end

# Extract the printed right-hand value for a labelled line (`  <prefix> = <val>`).
function _lrt_disp_value_for(txt::AbstractString, prefix::AbstractString)
    for line in split(txt, '\n')
        s = strip(line)
        if startswith(s, prefix)
            parts = split(s, " = "; limit = 2)
            length(parts) == 2 && return String(parts[2])
        end
    end
    error("line starting with $(repr(prefix)) not found in:\n$txt")
end

@testset "lrt_boundary readable display (Refs #2081)" begin
    @testset "one-component boundary case (q = 1, df_diff = 1)" begin
        Random.seed!(208101)
        G = 30; m = 10; n = G * m
        g = repeat(1:G, inner = m)
        x = randn(n)
        b = 0.7 .* randn(G)
        y = 0.4 .- 0.3 .* x .+ b[g] .+ 0.6 .* randn(n)
        data = (; y, x, g)

        full = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
        reduced = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
        Δdof = dof(full) - dof(reduced)
        @test Δdof == 1

        res = lrt_boundary(full, reduced; q = 1)
        @test res isa LrtBoundaryResult
        @test res.statistic ≈ 2 * (loglik(full) - loglik(reduced)) atol = 1e-10
        @test res.statistic > 0
        @test res.q == 1
        @test res.df_diff == 1
        @test res.pvalue == chibar_pvalue(res.statistic, 1)
        @test res.pvalue_naive == ccdf(Chisq(1), max(res.statistic, 0.0))

        # NamedTuple-compatible accessors and destructuring stay intact.
        (; statistic, q, pvalue, pvalue_naive, df_diff) = res
        @test statistic == res.statistic
        @test q == 1
        @test df_diff == 1
        @test pvalue == res.pvalue
        @test pvalue_naive == res.pvalue_naive
        @test keys(res) == (:statistic, :q, :pvalue, :pvalue_naive, :df_diff)
        @test haskey(res, :statistic) && haskey(res, :df_diff) && !haskey(res, :missing_key)
        @test res[:pvalue] == res.pvalue
        @test_throws KeyError res[:missing_key]
        nt = NamedTuple(res)
        @test nt.statistic == res.statistic && nt.df_diff == 1

        # MIME"text/plain" display matches format_lrt_boundary exactly.
        plain = sprint(show, MIME"text/plain"(), res)
        formatted = format_lrt_boundary(res)
        @test plain == formatted
        @test occursin("Boundary likelihood-ratio test", plain)
        @test _lrt_disp_value_for(plain, "LR statistic") == @sprintf("%.4f", res.statistic)
        @test parse(Float64, _lrt_disp_value_for(plain, "LR statistic")) ≈ res.statistic atol = 1e-4
        @test _lrt_disp_value_for(plain, "Boundary variance components (q)") == "1"
        @test _lrt_disp_value_for(plain, "Parameter-count difference (df_diff)") == "1"
        @test _lrt_disp_value_for(plain, "Reference distribution") == "0.5·χ²(0) + 0.5·χ²(1)"
        @test _lrt_disp_value_for(plain, "p-value (chi-bar-square)") == @sprintf("%.4g", res.pvalue)
        @test parse(Float64, _lrt_disp_value_for(plain, "p-value (chi-bar-square)")) ≈ res.pvalue rtol = 1e-3 atol = 1e-12
        @test _lrt_disp_value_for(plain, "p-value (standard χ²(1))") == @sprintf("%.4g", res.pvalue_naive)
        @test parse(Float64, _lrt_disp_value_for(plain, "p-value (standard χ²(1))")) ≈ res.pvalue_naive rtol = 1e-3 atol = 1e-12
        @test !occursin("negative", plain)

        # Compact show includes the type name and all stored fields.
        compact = sprint(show, res)
        @test occursin("LrtBoundaryResult", compact)
        @test occursin("q = 1", compact)
        @test occursin("df_diff = 1", compact)
        @test occursin(@sprintf("%.4f", res.statistic), compact)
    end

    @testset "two-component boundary case (q = 2, df_diff = 2)" begin
        Random.seed!(208102)
        G = 25; m = 12; n = G * m
        g = repeat(1:G, inner = m)
        h = repeat(1:5, inner = n ÷ 5)
        x = randn(n)
        y = 0.2 .+ 0.3 .* x .+ 0.5 .* randn(G)[g] .+ 0.4 .* randn(5)[h] .+ 0.5 .* randn(n)
        data = (; y, x, g, h)

        full = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)), Gaussian(); data)
        reduced = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
        @test dof(full) - dof(reduced) == 2

        res = lrt_boundary(full, reduced; q = 2)
        @test res.q == 2
        @test res.df_diff == 2
        @test res.statistic > 0
        @test res.pvalue == chibar_pvalue(res.statistic, 2)
        @test res.pvalue_naive == ccdf(Chisq(2), max(res.statistic, 0.0))

        txt = sprint(show, MIME"text/plain"(), res)
        @test txt == format_lrt_boundary(res)
        @test _lrt_disp_value_for(txt, "LR statistic") == @sprintf("%.4f", res.statistic)
        @test _lrt_disp_value_for(txt, "Boundary variance components (q)") == "2"
        @test _lrt_disp_value_for(txt, "Parameter-count difference (df_diff)") == "2"
        @test _lrt_disp_value_for(txt, "Reference distribution") == "0.25·χ²(0) + 0.5·χ²(1) + 0.25·χ²(2)"
        @test _lrt_disp_value_for(txt, "p-value (chi-bar-square)") == @sprintf("%.4g", res.pvalue)
        @test _lrt_disp_value_for(txt, "p-value (standard χ²(2))") == @sprintf("%.4g", res.pvalue_naive)
        @test !occursin("negative", txt)
    end

    @testset "different q and parameter-count difference (q < df_diff)" begin
        Random.seed!(208103)
        n = 60
        g = repeat(1:6, inner = 10)
        x = randn(n)
        y = 0.2 .+ 0.5 .* x .+ 0.4 .* randn(6)[g] .+ 0.5 .* randn(n)
        data = (; y, x, g)

        # Full adds one regular slope (x) plus one boundary variance ((1 | g)): df_diff = 2, q = 1.
        full = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
        reduced = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
        @test dof(full) - dof(reduced) == 2

        res = lrt_boundary(full, reduced; q = 1)
        @test res.q == 1
        @test res.df_diff == 2
        s = max(res.statistic, 0.0)
        @test res.pvalue == 0.5 * ccdf(Chisq(1), s) + 0.5 * ccdf(Chisq(2), s)
        @test res.pvalue_naive == ccdf(Chisq(2), s)

        txt = sprint(show, MIME"text/plain"(), res)
        @test _lrt_disp_value_for(txt, "LR statistic") == @sprintf("%.4f", res.statistic)
        @test _lrt_disp_value_for(txt, "Boundary variance components (q)") == "1"
        @test _lrt_disp_value_for(txt, "Parameter-count difference (df_diff)") == "2 (1 regular + 1 boundary)"
        @test _lrt_disp_value_for(txt, "Reference distribution") == "0.5·χ²(1) + 0.5·χ²(2)"
        @test _lrt_disp_value_for(txt, "p-value (chi-bar-square)") == @sprintf("%.4g", res.pvalue)
        @test _lrt_disp_value_for(txt, "p-value (standard χ²(2))") == @sprintf("%.4g", res.pvalue_naive)

        # Also verify q = 2, df_diff = 3 (1 regular + 2 boundary).
        stat23 = 3.5
        p23 = DRModels._chibar_shifted_pvalue(stat23, 2, 1)
        pn23 = ccdf(Chisq(3), stat23)
        res23 = LrtBoundaryResult(stat23, 2, p23, pn23, 3)
        txt23 = sprint(show, MIME"text/plain"(), res23)
        @test _lrt_disp_value_for(txt23, "Boundary variance components (q)") == "2"
        @test _lrt_disp_value_for(txt23, "Parameter-count difference (df_diff)") == "3 (1 regular + 2 boundary)"
        @test _lrt_disp_value_for(txt23, "Reference distribution") == "0.25·χ²(1) + 0.5·χ²(2) + 0.25·χ²(3)"
        @test _lrt_disp_value_for(txt23, "p-value (chi-bar-square)") == @sprintf("%.4g", res23.pvalue)
        @test _lrt_disp_value_for(txt23, "p-value (standard χ²(3))") == @sprintf("%.4g", res23.pvalue_naive)
    end

    @testset "negative LR statistic explanation (q = 1, q = 2, and q < df_diff)" begin
        Random.seed!(208104)
        n = 48
        g = repeat(1:6, inner = 8)
        h = repeat(1:4, inner = 12)
        x = randn(n)
        y = 0.1 .+ 0.2 .* x .+ 0.4 .* randn(6)[g] .+ 0.4 .* randn(4)[h] .+ 0.5 .* randn(n)
        data = (; y, x, g, h)

        full1 = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
        full2 = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)), Gaussian(); data)
        reduced_x = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
        reduced_1 = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)

        # Force negative LR statistics through the ordinary lrt_boundary workflow.
        neg_full1 = _lrt_disp_with_loglik(full1, loglik(reduced_x) - 0.125)
        res_q1 = lrt_boundary(neg_full1, reduced_x; q = 1)
        @test res_q1.statistic ≈ -0.25 atol = 1e-12
        @test res_q1.q == 1 && res_q1.df_diff == 1
        @test res_q1.pvalue == 0.5
        @test res_q1.pvalue_naive == 1.0

        txt_q1 = sprint(show, MIME"text/plain"(), res_q1)
        @test _lrt_disp_value_for(txt_q1, "LR statistic") == "-0.2500"
        @test _lrt_disp_value_for(txt_q1, "p-value (chi-bar-square)") == "0.5"
        @test _lrt_disp_value_for(txt_q1, "p-value (standard χ²(1))") == "1"
        @test occursin("negative", txt_q1)
        @test occursin("clamp", txt_q1)
        @test occursin("χ²(0) point mass", txt_q1)
        @test occursin("0.5 for q = 1", txt_q1)

        neg_full2 = _lrt_disp_with_loglik(full2, loglik(reduced_x) - 0.25)
        res_q2 = lrt_boundary(neg_full2, reduced_x; q = 2)
        @test res_q2.statistic ≈ -0.5 atol = 1e-12
        @test res_q2.q == 2 && res_q2.df_diff == 2
        @test res_q2.pvalue == 0.75
        @test res_q2.pvalue_naive == 1.0

        txt_q2 = sprint(show, MIME"text/plain"(), res_q2)
        @test _lrt_disp_value_for(txt_q2, "LR statistic") == "-0.5000"
        @test _lrt_disp_value_for(txt_q2, "p-value (chi-bar-square)") == "0.75"
        @test _lrt_disp_value_for(txt_q2, "p-value (standard χ²(2))") == "1"
        @test occursin("negative", txt_q2)
        @test occursin("0.75 for q = 2", txt_q2)

        # Negative statistic when q < df_diff (r = 1 regular parameter): no atom at 0 -> both p = 1.
        neg_full_shift = _lrt_disp_with_loglik(full1, loglik(reduced_1) - 0.3)
        res_shift = lrt_boundary(neg_full_shift, reduced_1; q = 1)
        @test res_shift.statistic ≈ -0.6 atol = 1e-12
        @test res_shift.q == 1 && res_shift.df_diff == 2
        @test res_shift.pvalue == 1.0
        @test res_shift.pvalue_naive == 1.0

        txt_shift = sprint(show, MIME"text/plain"(), res_shift)
        @test _lrt_disp_value_for(txt_shift, "LR statistic") == "-0.6000"
        @test _lrt_disp_value_for(txt_shift, "Parameter-count difference (df_diff)") == "2 (1 regular + 1 boundary)"
        @test _lrt_disp_value_for(txt_shift, "p-value (chi-bar-square)") == "1"
        @test _lrt_disp_value_for(txt_shift, "p-value (standard χ²(2))") == "1"
        @test occursin("negative", txt_shift)
        @test occursin("no", txt_shift) && occursin("χ²(0) point mass", txt_shift)
        @test occursin("1 regular parameter", txt_shift)

        # Tiny negative statistic preserves sign rather than rounding to "-0.0000".
        tiny_neg = LrtBoundaryResult(-1e-6, 1, 0.5, 1.0, 1)
        txt_tiny = format_lrt_boundary(tiny_neg)
        @test _lrt_disp_value_for(txt_tiny, "LR statistic") == "-1e-06"
        @test occursin("negative", txt_tiny)
    end

    @testset "format_lrt_boundary accepts compatible NamedTuple shapes and validates inputs" begin
        # NamedTuple using `df` and omitting `pvalue_naive`.
        p = DRModels._chibar_shifted_pvalue(4.2, 1, 1)
        nt_df = (statistic = 4.2, q = 1, df = 2, pvalue = p)
        txt_df = format_lrt_boundary(nt_df)
        @test _lrt_disp_value_for(txt_df, "LR statistic") == "4.2000"
        @test _lrt_disp_value_for(txt_df, "Parameter-count difference (df_diff)") == "2 (1 regular + 1 boundary)"
        @test _lrt_disp_value_for(txt_df, "p-value (chi-bar-square)") == @sprintf("%.4g", p)
        @test !occursin("standard χ²", txt_df)

        # NamedTuple using `dof` and both p-values.
        pn = ccdf(Chisq(2), 4.2)
        nt_dof = (statistic = 4.2, q = 1, dof = 2, pvalue = p, pvalue_naive = pn)
        txt_dof = format_lrt_boundary(nt_dof)
        @test _lrt_disp_value_for(txt_dof, "p-value (standard χ²(2))") == @sprintf("%.4g", pn)

        # Legacy 4-field NamedTuple without df_diff accepts keyword override.
        nt_legacy = (statistic = 4.2, q = 1, pvalue = p, pvalue_naive = pn)
        txt_override = format_lrt_boundary(nt_legacy; df_diff = 2)
        @test txt_override == txt_dof

        # Contradictory df_diff override or invalid dimensions are refused.
        @test_throws ArgumentError format_lrt_boundary(nt_dof; df_diff = 3)
        @test_throws ArgumentError format_lrt_boundary((statistic = 1.0, q = 2, df_diff = 1, pvalue = 0.5))
        @test_throws ArgumentError LrtBoundaryResult(1.0, 2, 0.5, 0.6, 1)
        @test_throws ArgumentError LrtBoundaryResult(1.0, 0, 0.5, 0.6, 1)
    end
end
