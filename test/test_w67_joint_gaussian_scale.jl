using DRModels, DelimitedFiles, ForwardDiff, Test

@testset "Joint Gaussian objective at the drmTMB residual scale (#2094)" begin
    fixture = joinpath(@__DIR__, "fixtures", "joint_missing_predictor", "w67_scale_oracle.tsv")
    oracle, header = readdlm(fixture, '\t'; header = true, comments = true)
    @test vec(header) == ["case", "raw_logsd", "effective_logsd", "nll",
                          "d_nll_d_raw", "d_effective_d_raw"]
    @test size(oracle) == (26, 6)

    i = 1:32
    z = collect(range(-1.2, 1.2; length = length(i)))
    mean_x = 0.15 .+ 0.65 .* z
    x = Vector{Union{Missing,Float64}}(mean_x .+ 0.15 .* sin.(i))
    x[[8, 18, 24]] .= missing
    design = hcat(ones(length(i)), z)

    for (case, slope, b) in (("constant", 0.0, 0.0), ("coupled", 0.08, 0.35))
        @testset "$case" begin
            y = Vector{Union{Missing,Float64}}(0.25 .+ slope .* z .+ b .* coalesce.(x, mean_x))
            case == "coupled" && (y .+= 1e-7 .* cos.(i))
            y[[4, 24]] .= missing
            model = DRModels.prepared_joint_model(y, x, design, ones(length(i), 1),
                                                   design; predictor = :gaussian)
            @test findall(!, model.observed_y) == [4, 24]
            @test findall(!, model.observed_x) == [8, 18, 24]
            @test model.row_state[[1, 4, 8, 24]] ==
                  [:complete, :x_observed_y_missing, :x_missing_y_observed, :both_missing]

            nll_at = eta -> DRModels.prepared_joint_nll(model,
                [0.25, slope, b, eta, 0.15, 0.65, log(0.11)])
            points = oracle[oracle[:, 1] .== case, 2:end]
            @test points[:, 1] == [-48, -32, -22, -16, -13, -12, -6, 0, 12, 13, 20, 32, 48]
            for (raw, effective, r_nll, r_score, rate) in eachrow(points)
                @testset "raw log SD $raw" begin
                    # Use the scale reported by TMB, independently of its optimizer.
                    @test nll_at(effective) ≈ r_nll atol = 5e-8 rtol = 0
                    @test ForwardDiff.derivative(nll_at, effective) * rate ≈ r_score atol = 1e-6 rtol = 0
                    if abs(raw) <= 12
                        @test effective == raw
                        @test nll_at(raw) ≈ r_nll atol = 5e-8 rtol = 0
                    else
                        @test 12 < abs(effective) <= 15
                        @test abs(effective) < abs(raw)
                    end
                    if case == "constant"
                        # Every measured outcome contributes one unit of raw log SD.
                        @test nll_at(raw) - r_nll ≈ 30 * (raw - effective) atol = 5e-8 rtol = 0
                    end
                end
            end

            # Only the rows with an observed response depend on its residual scale.
            rowloglik = eta -> DRModels.prepared_joint_rowloglik(model,
                [0.25, slope, b, eta, 0.15, 0.65, log(0.11)])
            interior, outside = rowloglik(-6.0), rowloglik(-14.5)
            @test interior[[4, 24]] == outside[[4, 24]]
            @test outside[24] == 0.0
            @test interior[8] != outside[8]
        end
    end
end
