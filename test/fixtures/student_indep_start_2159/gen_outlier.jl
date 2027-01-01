# o302.csv for test_student_indep_second_start_2159.jl (Julia 1.10): julia gen_outlier.jl o302.csv
using Random, Printf
n=200; G=15; rng = MersenneTwister(10_000 * 3 + 2)
x = randn(rng, n); gi = rand(rng, 1:G, n); g = [@sprintf("g%02d", i) for i in gi]
u = 0.15 .* randn(rng, G); v = 0.4 .* randn(rng, G); e = 0.9 .* randn(rng, n)
yy = 0.2 .+ 0.5 .* x .+ v[gi] .* x .+ 0.3 .* randn(rng, n)
k = rand(rng, n) .< 0.08; yy[k] .+= 6 .* randn(rng, count(k))
open(ARGS[1], "w") do io
    println(io, "x,g,y"); for i in 1:n; println(io, x[i], ",", g[i], ",", yy[i]); end
end
