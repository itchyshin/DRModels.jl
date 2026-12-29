# refs #1950 (temporal_parameters docstring), #1964 (logical reference in centile_data),
# #1989 (failed-fit notice in the plain-text display).
using DRModels
using Test, LinearAlgebra
import Markdown

# Code spans of a parsed Markdown docstring.
_code_spans(x::Markdown.Code) = [x.code]
_code_spans(x::Markdown.MD) = _code_spans(x.content)
_code_spans(x::AbstractVector) = reduce(vcat, map(_code_spans, x); init = String[])
_code_spans(x) = hasfield(typeof(x), :content) ? _code_spans(x.content) :
    hasfield(typeof(x), :text) ? _code_spans(x.text) :
    hasfield(typeof(x), :items) ? _code_spans(x.items) : String[]

@testset "temporal_parameters docstring keeps the R accessors (#1950)" begin
    spans = _code_spans(Base.Docs.doc(Base.Docs.Binding(DRModels, :temporal_parameters)))
    @test "sdpars\$mu[\"temporal_sd: <label>\"]" in spans
    @test "sdpars\$mu[\"sd_phylo_stable\"]" in spans
end

@testset "centile_data holds a logical predictor at its first observed value (#1964)" begin
    i = 1:40
    x = repeat(range(-1.0, 1.0; length = 10), 4)
    for head in (true, false)
        flag = repeat(vcat(fill(head, 10), fill(!head, 10)), 2)
        data = (; x, flag, y = 0.4 .+ 0.7 .* x .+ 1.5 .* flag .+ cos.(i))
        fit = drm(bf(@formula(y ~ x + flag)), Gaussian(); data)
        d = centile_data(fit, data; covariate = :x, n = 3, prob = [0.5])
        @test d.reference.flag === head
        pars = predict_parameters(fit, (; x = d.x, flag = fill(head, 3)))
        @test d.value ≈ pars[:mu]
    end
end

@testset "plain-text display marks a failed fit (#1989)" begin
    y = [1.0, 2.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0]
    make(loglik, converged) = DrmFit(Gaussian(), [:mu => 1:2], [:mu => ["(Intercept)", "x"]],
        [1.0, 2.0], Matrix{Float64}(I, 2, 2), loglik, length(y), converged,
        Dict(:mu => y), Dict(:mu => y), Dict(:sigma => ones(length(y))))
    shown(f) = sprint(show, MIME("text/plain"), f)

    bad = make(NaN, false)
    @test bad.failed
    out = shown(bad)
    @test occursin("FAILED FIT", out)
    @test occursin("Residual SD (response scale, failed fit: not a valid estimate)", out)
    @test occursin("Mean model (μ) [failed fit: not valid estimates]:", out)

    good = make(-12.0, true)
    out = shown(good)
    @test !occursin(r"failed fit"i, out)
    @test occursin("Mean model (μ):", out)
    @test occursin("(Intercept)", out)
end
