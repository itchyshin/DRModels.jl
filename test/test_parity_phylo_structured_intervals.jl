using Test

@testset "Phylo and structured R-bridge interval parity cells (#563)" begin
    tsv_path = normpath(joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "parity-intervals.tsv"))
    @test isfile(tsv_path)

    raw_lines = filter(!isempty, readlines(tsv_path))
    @test length(raw_lines) >= 55

    expected_header = [
        "cell_id", "label", "method", "status", "n_params",
        "max_abs_diff", "max_rel_diff", "width_ratio", "matched",
        "only_tmb", "only_julia", "tolerance", "note",
        "drmtmb_version", "R_boot", "seed", "drmtmb_code_hash",
    ]
    header = split(raw_lines[1], '\t'; keepempty = true)
    @test header == expected_header

    seen_keys = Set{Tuple{String, String}}()
    by_key = Dict{Tuple{String, String}, Dict{String, String}}()

    for (lineno, ln) in enumerate(raw_lines[2:end])
        cols = split(ln, '\t'; keepempty = true)
        @test length(cols) == 17
        rec = Dict(expected_header[i] => cols[i] for i in 1:17)
        k = (rec["cell_id"], rec["method"])
        @test !(k in seen_keys)
        push!(seen_keys, k)
        by_key[k] = rec
    end

    expected_n_wald = Dict(
        "phylo_gauss_mean" => 4,
        "phylo_poisson_mean" => 2,
        "phylo_gamma_mean" => 4,
        "relmat_gauss_mean" => 4,
    )

    for (cid, n_shared) in expected_n_wald
        for m in ("wald", "profile", "bootstrap")
            @test haskey(by_key, (cid, m))
            rec = by_key[(cid, m)]
            @test occursin(r"^[0-9a-f]{64}$", rec["drmtmb_code_hash"])
        end

        w = by_key[(cid, "wald")]
        @test w["status"] == "PARAM_COVERAGE_DIFF"
        @test parse(Int, w["n_params"]) == n_shared
        @test parse(Int, w["only_tmb"]) == 1
        @test parse(Int, w["only_julia"]) == 0
        @test parse(Float64, w["max_rel_diff"]) <= 1e-4
        wr_w = parse(Float64, w["width_ratio"])
        @test 1.0 <= wr_w <= 1.001

        p = by_key[(cid, "profile")]
        @test p["status"] == "INTERVAL_PASS"
        @test parse(Int, p["n_params"]) == 1
        @test parse(Int, p["only_tmb"]) == 0
        @test parse(Int, p["only_julia"]) == 0
        @test parse(Float64, p["max_rel_diff"]) <= 1e-3
        wr_p = parse(Float64, p["width_ratio"])
        @test 1.0 <= wr_p <= 1.05

        b = by_key[(cid, "bootstrap")]
        @test parse(Int, b["n_params"]) == 1
        @test parse(Int, b["only_tmb"]) == 0
        @test parse(Int, b["only_julia"]) == 0
        @test isfinite(parse(Float64, b["max_abs_diff"]))
        wr_b = parse(Float64, b["width_ratio"])
        @test 0.5 <= wr_b <= 2.0
        @test occursin("bootstrap_overlap=TRUE", b["note"])
    end
end
