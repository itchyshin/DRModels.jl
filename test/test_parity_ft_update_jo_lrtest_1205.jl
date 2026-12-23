# test_parity_ft_update_jo_lrtest_1205.jl — parity pins for scorecard rows
# `ft_update` and `jo_lrtest` (refs #1689).
#
# `ft_update`: Julia `update(fit, formula; data)` vs drmTMB direct refit of the
# reduced formula (R `update.drmTMB` is not on drmTMB main).
# `jo_lrtest`: Julia `lrtest(reduced, full)` vs drmTMB `anova(reduced, full)`.
#
#   julia --project=. -e 'using DRModels, Test; include("test/test_parity_ft_update_jo_lrtest_1205.jl")'
using DRModels
using Test
using DelimitedFiles

const _UL_DIR = joinpath(@__DIR__, "fixtures", "parity_1205_update_lrtest")
const _UL_ATOL = 1e-6
const _UL_RTOL = 1e-4

function _ul_load_main()
    m, h = readdlm(joinpath(_UL_DIR, "main.csv"), ','; header = true)
    cols = Symbol.(strip.(string.(vec(h))))
    numeric = Set((:y, :x, :z))
    pairs = map(enumerate(cols)) do (j, name)
        col = m[:, j]
        name in numeric && return name => Float64[parse(Float64, string(v)) for v in col]
        return name => String[string(v) for v in col]
    end
    return NamedTuple(pairs)
end

function _ul_name_cell(raw)
    s = strip(string(raw))
    return (s == "NA" || isempty(s)) ? "" : s
end

function _ul_reference()
    m, hdr = readdlm(joinpath(_UL_DIR, "reference.csv"), ','; header = true)
    cols = Symbol.(strip.(string.(vec(hdr))))
    ref = Dict{Tuple{String,String,String},Float64}()
    for i in 1:size(m, 1)
        row = (; (cols[j] => m[i, j] for j in 1:length(cols))...)
        ref[(string(row.case), string(row.quantity), _ul_name_cell(row.name))] = Float64(row.value)
    end
    return ref
end

_within(a, b) = isfinite(a) && isfinite(b) &&
                abs(a - b) <= _UL_ATOL + _UL_RTOL * max(abs(a), abs(b))

function _ul_named_coef(fit)
    θ = coef(fit)
    V = vcov(fit)
    est = Dict{String,Float64}()
    se = Dict{String,Float64}()
    namemap = Dict(fit.coefnames)
    i = 0
    for (param, r) in fit.blocks
        param === :phylocov && continue
        param === :resd && continue
        haskey(namemap, param) || continue
        for (nm, v) in zip(namemap[param], θ[r])
            i += 1
            key = "$(param)_$(nm)"
            est[key] = v
            se[key] = V[i, i] > 0 ? sqrt(V[i, i]) : NaN
        end
    end
    # R summary uses mu:(Intercept), mu:x, mu:fb, … — map Julia coef labels to drmTMB.
    rmap = Dict("mu" => "mu", "sigma" => "sigma")
    est_r = Dict{String,Float64}()
    se_r = Dict{String,Float64}()
    for (k, v) in est
        parts = split(k, '_'; limit = 2)
        length(parts) == 2 || continue
        blk, term = parts
        term_r = startswith(term, "f: ") ? "f$(last(term))" : term   # "f: b" -> "fb"
        rkey = haskey(rmap, blk) ? "$(rmap[blk]):$(term_r)" : k
        est_r[rkey] = v
        se_r[rkey] = se[k]
    end
    return est_r, se_r
end

function _ul_check_fit(case::AbstractString, fit, ref)
    @testset "$case" begin
        @test is_converged(fit) == (ref[(case, "converged", "")] > 0.5)
        @test _within(loglik(fit), ref[(case, "logLik", "")])
        est, se = _ul_named_coef(fit)
        for ((c, qty, nm), rv) in ref
            c == case || continue
            qty == "coef" || continue
            @test haskey(est, nm)
            @test _within(est[nm], rv)
            srv = ref[(case, "se", nm)]
            @test isfinite(se[nm])
            @test _within(se[nm], srv)
        end
    end
end

@testset "parity ft_update + jo_lrtest (#1689)" begin
    @testset "_within rejects non-finite" begin
        @test !_within(Inf, 1.0)
        @test !_within(1.0, Inf)
        @test !_within(-Inf, 1.0)
        @test !_within(NaN, 1.0)
        @test _within(1.0, 1.0 + 1e-12)
    end

    d = _ul_load_main()
    ref = _ul_reference()
    form_full = bf(@formula(y ~ x + f), @formula(sigma ~ z))
    form_drop_f = bf(@formula(y ~ x), @formula(sigma ~ z))
    form_sigma1 = bf(@formula(y ~ x + f), @formula(sigma ~ 1))

    @testset "ft_update: formula-change refit vs drmTMB reduced fits" begin
        fit_full = drm(form_full, Gaussian(); data = d)
        _ul_check_fit("full", fit_full, ref)
        fit_up_f = update(fit_full, form_drop_f; data = d)
        _ul_check_fit("update_drop_f", fit_up_f, ref)
        fit_up_s = update(fit_full, form_sigma1; data = d)
        _ul_check_fit("update_sigma1", fit_up_s, ref)
    end

    @testset "jo_lrtest: lrtest vs drmTMB anova (nested ML, same rows)" begin
        for case in ("lrt_sigma", "lrt_mean")
            if case == "lrt_sigma"
                reduced = drm(form_sigma1, Gaussian(); data = d)
                full = drm(form_full, Gaussian(); data = d)
            else
                reduced = drm(form_drop_f, Gaussian(); data = d)
                full = drm(form_full, Gaussian(); data = d)
            end
            t = lrtest(reduced, full)
            @testset "$(case)" begin
                @test _within(t.statistic, ref[(case, "statistic", "")])
                @test t.dof == Int(ref[(case, "df", "")])
                @test _within(t.pvalue, ref[(case, "pvalue", "")])
                @test anova(reduced, full) == t
                @test _within(loglik(reduced), ref[(case, "logLik_reduced", "")])
                @test _within(loglik(full), ref[(case, "logLik_full", "")])
            end
        end
    end
end