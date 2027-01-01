# Regression test for #1950: bare underscores in the `temporal_parameters`
# docstring (`σ_t`, `ρ_1…ρ_{K−1}`) caused Julia's Markdown parser to treat
# `_t; drmTMB `sdpars$mu["temporal_` as an italic span, splitting the inline
# code span and turning `$mu` into a Julia interpolation (`Symbol(:mu)`), which
# DocumenterVitepress warned about and rendered without `$`.
using Test
using DRModels
using Markdown

function _collect_md_nodes_1950!(codes::Vector{String}, interps::Vector{Any},
                                 italics::Vector{Markdown.Italic}, x)
    if x isa Markdown.Code
        push!(codes, x.code)
    elseif x isa Symbol || x isa Expr
        push!(interps, x)
    elseif x isa Markdown.Italic
        push!(italics, x)
        _collect_md_nodes_1950!(codes, interps, italics, x.text)
    elseif x isa Markdown.MD
        foreach(y -> _collect_md_nodes_1950!(codes, interps, italics, y), x.content)
    elseif x isa Markdown.Paragraph || x isa Markdown.BlockQuote || x isa Markdown.Admonition
        foreach(y -> _collect_md_nodes_1950!(codes, interps, italics, y), x.content)
    elseif x isa Markdown.Bold || x isa Markdown.Link || x isa Markdown.Header
        _collect_md_nodes_1950!(codes, interps, italics, x.text)
    elseif x isa Markdown.List
        foreach(y -> _collect_md_nodes_1950!(codes, interps, italics, y), x.items)
    elseif x isa AbstractVector
        foreach(y -> _collect_md_nodes_1950!(codes, interps, italics, y), x)
    end
    return nothing
end

@testset "#1950 temporal_parameters docstring preserves R dollar-sign accessors" begin
    doc = Docs.doc(temporal_parameters)
    @test doc isa Markdown.MD

    codes = String[]
    interps = Any[]
    italics = Markdown.Italic[]
    _collect_md_nodes_1950!(codes, interps, italics, doc)

    @test isempty(interps)
    @test isempty(italics)

    @test "sdpars\$mu[\"temporal_sd: <label>\"]" in codes
    @test "sdpars\$mu[\"sd_phylo_stable\"]" in codes
    @test "corpars\$temporal" in codes
    @test "decaypars\$temporal" in codes
    @test "phi" in codes
    @test "σ_t" in codes
    @test "ρ_1…ρ_{K−1}" in codes

    rendered = Markdown.plain(doc)
    @test occursin("`sdpars\$mu[\"temporal_sd: <label>\"]`", rendered)
    @test occursin("`sdpars\$mu[\"sd_phylo_stable\"]`", rendered)
    @test !occursin("sdparsmu", rendered)
end
