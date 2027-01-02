using Test

@testset "R-bridge phylo Gamma/Binomial/Beta and animal/spatial receipts (#563)" begin
    tsv_path = normpath(joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "parity-classc.tsv"))
    @test isfile(tsv_path)

    raw_lines = filter(!isempty, readlines(tsv_path))
    @test length(raw_lines) >= 23

    expected_header = [
        "capability_id", "cell_id", "label", "status", "max_abs_coef_diff",
        "loglik_tmb", "loglik_julia", "loglik_diff",
        "max_abs_se_diff", "max_rel_se_diff", "se_tmb", "se_julia",
        "tolerance", "note", "drmtmb_code_hash",
    ]
    header = split(raw_lines[1], '\t'; keepempty = true)
    @test header == expected_header

    seen_cells = Set{String}()
    by_cell = Dict{String, Dict{String, String}}()

    for ln in raw_lines[2:end]
        cols = split(ln, '\t'; keepempty = true)
        @test length(cols) == 15
        rec = Dict(expected_header[i] => cols[i] for i in 1:15)
        cid = rec["cell_id"]
        @test !(cid in seen_cells)
        push!(seen_cells, cid)
        by_cell[cid] = rec
    end

    expected_cells = [
        ("phylo_gamma_beta_binomial", "phylo_gamma_bridge"),
        ("phylo_gamma_beta_binomial", "phylo_binomial_bridge"),
        ("phylo_gamma_beta_binomial", "phylo_beta_bridge"),
        ("general_covariance_structured", "gaussian_animal_bridge"),
        ("general_covariance_structured", "gaussian_spatial_bridge"),
    ]

    for (cap_id, cell_id) in expected_cells
        @test haskey(by_cell, cell_id)
        rec = by_cell[cell_id]
        @test rec["capability_id"] == cap_id
        @test rec["status"] == "PARITY_PASS"
        @test parse(Float64, rec["max_abs_coef_diff"]) < 1e-4
        @test parse(Float64, rec["loglik_diff"]) < 1e-4
        @test parse(Float64, rec["max_rel_se_diff"]) < 1e-3
        @test occursin("SE_PASS", rec["note"])
        @test occursin("converged=TRUE/TRUE", rec["note"])
        @test occursin(r"^[0-9a-f]{64}$", rec["drmtmb_code_hash"])
    end
end
