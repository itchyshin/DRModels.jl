# Issue #2079: post-fit docstrings attach to the right methods and carry parity notes.
using DRModels
using Test

function _2079_binding_doc(name::Symbol, typesig::Type)
    b = Base.Docs.Binding(DRModels, name)
    meta = Base.Docs.meta(DRModels)
    haskey(meta, b) || return ""
    md = meta[b]
    md isa Base.Docs.MultiDoc || return string(md)
    for (sig, doc) in md.docs
        sig === typesig && return string(doc)
    end
    return ""
end

@testset "refs #2079 predict(newdata) docstring is attached" begin
    doc = _2079_binding_doc(:predict, Tuple{DrmFit, Any})
    isempty(doc) && (doc = string(@doc (DRModels.predict)(::DrmFit, ::Any)))
    @test occursin("Population-level prediction", doc)
    @test occursin("delta-method standard errors", doc)
    @test occursin("random and structured effect", doc)
end

@testset "refs #2079 convergence_status docstring lists boundary rules" begin
    doc = string(@doc convergence_status)
    @test occursin("1. `:not_converged` unless the optimizer finished", doc)
    @test occursin("4. `:boundary` only when a random-effect SD", doc)
    @test occursin("Student", doc)
end

@testset "refs #2079 confint docstring notes drmTMB Wald defaults" begin
    doc = string(@doc confint)
    @test occursin("small_sample_df", doc)
    @test occursin("bias_correct", doc)
    @test occursin("bootstrap_ci", doc)
    @test occursin("estimate ± z·se", doc)
end