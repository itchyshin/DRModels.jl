# Every `catch` in src/mixed_family.jl turns a failed inner solve or bootstrap
# refit into `nothing`, and the two coevolution objectives in
# src/coevolution_q.jl turn a failed evaluation into `Inf`. None may swallow
# InterruptException (Ctrl-C): an interrupted fit or bootstrap must stop. A
# source guard, because an interrupt cannot be injected into Optim or a refit
# portably.
using Test

@testset "$f catch blocks rethrow InterruptException" for f in ("mixed_family.jl", "coevolution_q.jl")
    src = joinpath(@__DIR__, "..", "src", f)
    lines = readlines(src)
    sites = findall(l -> occursin(r"^\s*catch\b", l), lines)
    @test !isempty(sites)
    for i in sites
        window = join(lines[i:min(i + 2, end)], "\n")
        # either an explicit InterruptException rethrow, or an allow-list catch
        # that rethrows everything else (`... || rethrow(e)`)
        @test occursin("InterruptException", window) || occursin(r"\|\|\s*rethrow", window)
    end
end
