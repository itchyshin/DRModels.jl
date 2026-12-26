# How `reject_points.tsv` was made (Julia; run with a project that has DRModels, for example
# `julia --project=test test/fixtures/biv_re_domainfix/make_reject_points.jl > reject_points.tsv`).
#
# The six rejection returns of the ordinary bivariate route (`gaussian_bivariate_re.jl`) each return the
# one finite value 1e18. Three of them were not reached by any test: ML negative sum of squares
# (`ml217`), ML non-finite value from finite pieces (`ml221`), and REML negative sum of squares
# (`reml236`; the names are the source lines of 13 November 2026, when the file was first made).
#
# Remade on 23 December 2026: the route now fits in internal units (each response centred on its
# ordinary least-squares fit and divided by the root mean square of those residuals), so the objective
# the test captures takes other coordinates than before and the old points no longer reached the REML
# site. The points are also chosen to behave the same on two processor code paths of OpenBLAS, because
# the two "negative sum of squares" sites are reached through rounding error only.
#
# This script draws 20000 (ML) and 60000 (REML) crafted trial points for the r7080 data: log sigmas in
# [-14, 1], |rho| linear predictor in [3, 40], the group Cholesky entries perturbed, the mean
# coefficients (ML) standard normal in internal units and, for every fourth point, scaled by 1e100 to
# 1e200. With the argument `all` it prints the objective at every point. A point was chosen for a site
# when, with OPENBLAS_CORETYPE unset (AMD EPYC 9655) and with OPENBLAS_CORETYPE=HASWELL alike, the
# unchanged code returns exactly 1e18, the same code with only that site's return changed to `Inf`
# returns `Inf`, and the code with either of the other two sites changed still returns 1e18 (checked
# by editing each site in a scratch copy). Of the 20000 ML points 1196 reached `ml217` on the first
# path and 119 on the second, 106 on both; 1499 reached `ml221` on both; of the 60000 REML points 15
# and 19 reached `reml236`, 8 on both. The first 24, the first 4 and all 8 were taken:
const SELECTED = Dict("ml217" => [124, 184, 244, 292, 723, 1010, 1020, 1235, 1471, 1879, 1883, 2187, 2236, 2474,
                                  2550, 2591, 2679, 3015, 3075, 3344, 3384, 3619, 4207, 4497],
                      "ml221" => [16, 24, 52, 64],
                      "reml236" => [82, 6260, 7855, 10279, 38720, 47735, 51201, 56104])
using DRModels, DelimitedFiles, Logging, Random
cap = Ref{Any}(nothing); capx = Ref{Any}(nothing)
# capture the objective the route hands to its start selection, without running a fit
DRModels._biv_re_best_start(run, obj, x0::AbstractVector) = (cap[] = obj; capx[] = copy(x0); error("captured"))
f = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
       sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
m, h = readdlm(joinpath(@__DIR__, "r7080.csv"), ',', Any; header = true)
cols = Pair{Symbol,Any}[]
for (j, n) in enumerate(String.(vec(h)))
    c = m[:, j]; push!(cols, Symbol(n) => n == "g" ? String.(c) : Float64.(c))
end
const PRINT_ALL = !isempty(ARGS) && ARGS[1] == "all"
for (method, keys, npoints) in ((:ML, ("ml217", "ml221"), 20000), (:REML, ("reml236",), 60000))
    try with_logger(NullLogger()) do; drm(f, Gaussian(); data = (; cols...), method = method); end catch e; end
    obj = cap[]; x0 = capx[]; L = length(x0); pβ = method === :ML ? L - 6 : 0
    rng = Xoshiro(20261223)
    wanted = Dict(i => k for k in keys for i in SELECTED[k])
    for i in 1:npoints
        x = copy(x0); mode = mod1(i, 4)
        x[pβ+1] = -15 * rand(rng) + 1; x[pβ+2] = -15 * rand(rng) + 1
        x[pβ+3] = (rand(rng) < 0.5 ? -1 : 1) * (3 + 37 * rand(rng))
        x[(pβ+4):L] .+= randn(rng, 3) .* (mode == 1 ? 0.1 : mode == 2 ? 1.0 : 3.0)
        if method === :ML
            x[1:pβ] .= randn(rng, pβ)
            mode == 4 && (x[1:pβ] .*= 10.0^(100 + 100 * rand(rng)))
        end
        PRINT_ALL && println(method, "\t", i, "\t", repr(obj(x)))
        !PRINT_ALL && haskey(wanted, i) && println(wanted[i], "\t", i, "\t", join(repr.(x), ","))
    end
end
