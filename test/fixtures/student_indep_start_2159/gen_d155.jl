# julia gen_d155.jl d155.csv bad112.csv
# d155.csv: n = 180, 12 groups, sigma depends on w. bad112.csv: the same with y slightly jittered.
using Random, Printf
rng = MersenneTwister(9_015_005)
n, G = 180, 12
x = randn(rng, n); gi = rand(rng, 1:G, n); g = [@sprintf("g%03d", i) for i in gi]
b = randn(rng, G); w = randn(rng, n)
y = 0.2 .+ 0.5 .* x .+ 0.35 .* b[gi] .* x .+ 0.4 .* randn(rng, n)   # this draw sets the RNG state
y = 0.2 .+ 0.5 .* x .+ 0.35 .* b[gi] .* x .+ exp.(-0.5 .+ 0.8 .* w) .* randn(rng, n)
open(ARGS[1], "w") do io
    println(io, "x,g,w,y"); for i in 1:n; println(io, x[i], ",", g[i], ",", w[i], ",", y[i]); end
end
y112 = y .+ 0.02 * 12 / 10 .* randn(MersenneTwister(512), n)
open(ARGS[2], "w") do io
    println(io, "x,g,w,y"); for i in 1:n; println(io, x[i], ",", g[i], ",", w[i], ",", y112[i]); end
end
