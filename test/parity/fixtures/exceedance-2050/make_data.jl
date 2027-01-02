# Data for the exceedance oracle (#2050). Run once, from this directory.
using Random, DelimitedFiles

rng = MersenneTwister(20261401)
n_g = 10; n_per = 12; n = n_g * n_per
g = repeat(["g$(lpad(i, 2, '0'))" for i in 1:n_g], inner = n_per)
x = randn(rng, n)
u = repeat(0.4 .* randn(rng, n_g), inner = n_per)
e() = randn(rng)

y_g = 2.0 .+ 0.8 .* x .+ u .+ 0.5 .* randn(rng, n)
y_ln = exp.(0.8 .+ 0.4 .* x .+ u .+ 0.4 .* randn(rng, n))
z = 0.8 .* x .+ u .+ log.(rand(rng, n) ./ (1 .- rand(rng, n)))
y_ord = [zi < -1.0 ? 1 : zi < 0.0 ? 2 : zi < 1.0 ? 3 : 4 for zi in z]
# a sigma random effect
y_gs = 1.0 .+ 0.5 .* x .+ exp.(-0.5 .+ repeat(0.5 .* randn(rng, n_g), inner = n_per)) .* randn(rng, n)

# inverse-cdf-free draws for the fixed-effect families
pois(l) = (k = 0; p = exp(-l); s = p; v = rand(rng); while v > s && k < 1000; k += 1; p *= l / k; s += p; end; k)
gam(a) = sum(-log(rand(rng)) for _ in 1:a)        # integer shape
mu = exp.(0.5 .+ 0.4 .* x)
y_pois = pois.(mu)
y_nb = [pois(mu[i] * gam(2) / 2) for i in 1:n]
y_gam = [mu[i] * gam(4) / 4 for i in 1:n]
p = @. 1 / (1 + exp(-(0.2 + 0.7x)))
y_beta = [(a = gam(max(1, round(Int, 8p[i]))); b = gam(max(1, round(Int, 8 * (1 - p[i])))); a / (a + b)) for i in 1:n]
trials = rand(rng, 5:15, n)
succ = [count(_ -> rand(rng) < p[i], 1:trials[i]) for i in 1:n]
fail = trials .- succ
y_t = [1.0 + 0.6 * x[i] + 0.7 * e() / sqrt(gam(3) / 3) for i in 1:n]

# overdispersed successes for beta_binomial
pbb = [(a = gam(max(1, round(Int, 4p[i]))); b = gam(max(1, round(Int, 4 * (1 - p[i])))); a / (a + b)) for i in 1:n]
bb_succ = [count(_ -> rand(rng) < pbb[i], 1:trials[i]) for i in 1:n]
bb_fail = trials .- bb_succ

names = ["g", "x", "y_g", "y_ln", "y_ord", "y_gs", "y_pois", "y_nb", "y_gam", "y_beta", "succ", "fail", "y_t", "bb_succ", "bb_fail"]
open("data.csv", "w") do io
    println(io, join(names, ","))
    writedlm(io, hcat(g, x, y_g, y_ln, y_ord, y_gs, y_pois, y_nb, y_gam, y_beta, succ, fail, y_t, bb_succ, bb_fail), ',')
end
