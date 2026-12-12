# Bare `catch` blocks in these src/ files turned any error into a fallback
# value, including InterruptException (Ctrl-C), so an interrupt during a fit,
# objective, or formula probe was swallowed. Each catch now rethrows
# InterruptException first. A source guard over the swept files, because an
# interrupt cannot be injected portably at every site. Other files are handled
# by their own PRs/claims and are not listed here.
using Test

const _SWEPT_1212 = [
    "experimental/fit_q4_tmbgrad.jl",
    "experimental/location_only.jl",
    "gaussian_locscale_phylo.jl",
    "gaussian_sparse_lss.jl",
    "joint_missing_finite.jl",
    "joint_missing_predictor.jl",
    "joint_missing_two_predictor.jl",
    "joint_missing_uncertainty.jl",
    "locscale_sigma.jl",
    "phylo_interaction.jl",
    "phylo_penalty.jl",
    "poly_term.jl",
    "reml_q4.jl",
    "rescale_response.jl",
    "sparse_aug_plsm.jl",
    "structured_q2_phylo_spatial.jl",
]

@testset "interrupt-rethrow sweep: $f" for f in _SWEPT_1212
    lines = readlines(joinpath(@__DIR__, "..", "src", f))
    # code catch sites only: `catch` starting a line, `catch [v];` one-liners, or
    # `try ... catch v` at the end of a line (docstrings that say "catch" are skipped)
    catch_re = r"(^\s*catch\b)|(\bcatch\s*(\w+\s*)?;)|(\btry\b.*\bcatch\s+\w+\s*$)"
    sites = findall(l -> occursin(catch_re, replace(l, r"#.*$" => "")), lines)
    @test !isempty(sites)
    for i in sites
        window = join(lines[i:min(i + 8, end)], "\n")
        @test occursin("InterruptException", window) || occursin(r"\|\|\s*rethrow", window) ||
              occursin(r"\brethrow\(", window)
    end
end
