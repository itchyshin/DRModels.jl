# Source guard (12 Dec): the structured-slope parser in src/locscale_corr.jl must
# rethrow InterruptException instead of swallowing it as "not a structured
# slope". A behavioural test is not practical here (the catch only wraps
# formula-term inspection), so the guard checks every code-level catch.
using Test

@testset "locscale_corr.jl catch blocks rethrow InterruptException" begin
    src = joinpath(@__DIR__, "..", "src", "locscale_corr.jl")
    lines = readlines(src)
    catch_re = r"(^\s*catch\b)|(\bcatch\s*(\w+\s*)?;)|(\btry\b.*\bcatch\s+\w+\s*$)"
    sites = findall(l -> occursin(catch_re, replace(l, r"#.*$" => "")), lines)
    @test !isempty(sites)
    for i in sites
        window = join(lines[i:min(i + 8, end)], "\n")
        @test occursin("InterruptException", window) || occursin("rethrow(", window)
    end
end
