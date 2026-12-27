using DRModels, Test

@testset "profile_curve uses the best accepted grid objective" begin
    # At this offset a one-ULP improvement is inside the reference tolerance.
    # drmTMB R/profile.R:1367,1406 measures every point from the trace minimum.
    offset = 2.0^50
    base = DrmFit(
        Gaussian(), [:mu => (1:1)], [:mu => ["x"]], [0.0],
        ones(1, 1), -(offset + 0.25), 1, true,
        Dict{Symbol,Vector{Float64}}(), Dict{Symbol,Vector{Float64}}(),
        Dict{Symbol,Vector{Float64}}(),
    )
    for direction in (-1, 1)
        objective = θ -> offset + 0.25 * (θ[1] - direction)^2
        curve = profile_curve(DRModels._withnll(base, objective), 1; npoints=3, span=1)
        @test curve.x == [-1.0, 0.0, 1.0]
        @test curve.estimate == 0.0
        @test curve.deviance == 0.5 .* (curve.x .- direction).^2
    end

    # An unavailable grid point must not poison the minimum.
    partial = θ -> θ[1] < 0 ? 1e18 : offset + 0.25 * (θ[1] - 1)^2
    curve = profile_curve(DRModels._withnll(base, partial), 1; npoints=3, span=1)
    @test isnan(curve.deviance[1])
    @test curve.deviance[2:3] == [0.5, 0.0]
end
