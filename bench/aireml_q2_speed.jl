# Whole-fit time of REML models with two responses and one shared phylogenetic or relatedness effect:
# present engine against the AI-REML loop (#2065). 10 data sets x 5 repeats per size (fewer at the
# largest), engines in random order, after a warm-up at the same number of coefficients.
#   julia --project=<env with DRModels> bench/aireml_q2_speed.jl out.csv kind levels rows_per_level
using DRModels, LinearAlgebra, Random, Statistics, Printf
BLAS.set_num_threads(1)
const D = DRModels
function make(kind, G, m, seed)
    rng = MersenneTwister(seed); g = repeat(1:G, inner = m); n = G * m; x = randn(rng, n)
    if kind == "phylo"
        phy = random_balanced_tree(G; branch_length = 1 / log2(G)); Q, leaf, N = D.augmented_tree_precision(phy)
        Z = randn(rng, N, 2); F = cholesky(Symmetric(Q)); U = (F.UP \ Z)[leaf, :]; id = phy.leaf_names[g]; extra = (; tree = phy)
    else
        A = randn(rng, G, 2G); C = A * A' / 2G; s = sqrt.(diag(C)); K = Matrix(Symmetric(C ./ (s * s')))
        U = cholesky(Symmetric(K)).L * randn(rng, G, 2); id = g; extra = (; K = K)
    end
    Y = [0.5 .+ 0.3x -0.2 .+ 0.4x] + (U * [0.8 0.3; 0.0 0.6])[g, :] + randn(rng, n, 2) * [0.7 0.2; 0.0 0.6]
    return (; y1 = Y[:, 1], y2 = Y[:, 2], x, id), extra
end
forms = Dict("phylo" => (@formula(y1 ~ x + phylo(1 | id)), @formula(y2 ~ x + phylo(1 | id))),
             "relmat" => (@formula(y1 ~ x + relmat(1 | id)), @formula(y2 ~ x + relmat(1 | id))))
function fit((tab, extra), kind, new)
    f1, f2 = forms[kind]; e = D._REMLEngine(:fast)
    form = bf(mu1 = f1, mu2 = f2, sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    t = @elapsed f = D._with_reml_engine(() -> drm(form, Gaussian(); data = tab, method = :REML, algorithm = new ? :auto : :lbfgs, extra...), e)
    return t, f, new ? e.finished : :lbfgs
end
# With AIREML_DATA set, the data go to that folder for bench/aireml_drmtmb_speed.R.
const DATA = get(ENV, "AIREML_DATA", "")
write_rows(f, rows, head = nothing) = open(io -> (head === nothing || println(io, join(head, ",")); foreach(r -> println(io, join(r, ",")), rows)), joinpath(DATA, f), "w")
function newick(phy)                              # an edge of length b is the entry -1/b of Q_topology
    Q = phy.Q_topology; name = Dict(zip(phy.leaf_indices, phy.leaf_names))
    function go(v, from)
        kids = [u for u in findall(!iszero, Q[:, v]) if u != v && u != from]
        body = isempty(kids) ? name[v] : "(" * join((go(u, v) for u in kids), ",") * ")"
        return from == 0 ? body : body * ":" * string(-1 / Q[v, from])
    end
    return go(phy.root_index, 0) * ";"
end
function save_data(name, tab, extra)
    DATA == "" && return
    write_rows(name * ".csv", zip(tab...), keys(tab))
    haskey(extra, :tree) ? write(joinpath(DATA, name * ".nwk"), newick(extra.tree)) : write_rows(name * "_K.csv", eachrow(extra.K))
end
out, kind, G, m = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4])
nr = 5; rng = MersenneTwister(1)
for new in (false, true); fit(make(kind, 16, 4, 1), kind, new); end
rows = ["kind,levels,rows,dataset,present_s,new_s,ratio,loglik_new_minus_present,max_rel_se_gap,finished,present_converged,new_converged,new_loglik"]
r = Float64[]
for k in 1:10
    d = make(kind, G, m, 100G + k); save_data("two_$(kind)_$(G)_$k", d...); T = [Inf, Inf]; F = Any[nothing, nothing]; fin = :none
    for _ in 1:nr, i in shuffle(rng, 1:2)
        t, F[i], e = fit(d, kind, i == 2); T[i] = min(T[i], t); i == 2 && (fin = e)
    end
    push!(r, T[1] / T[2]); se(f) = sqrt.(abs.(diag(f.vcov)))
    push!(rows, @sprintf("%s,%d,%d,%d,%.6f,%.6f,%.2f,%.2e,%.2e,%s,%s,%s,%.12f", kind, G, G * m, k, T..., r[end],
        F[2].reml_loglik - F[1].reml_loglik, maximum(abs, se(F[1]) ./ se(F[2]) .- 1), fin, F[1].converged, F[2].converged, F[2].reml_loglik))
    write(out, join(rows, "\n") * "\n")
end
l = log.(r); @printf("%s %d: geometric mean ratio %.1f, lower 95%% limit %.1f, lowest %.1f\n", kind, G, exp(mean(l)), exp(mean(l) - 2.262 * std(l) / sqrt(10)), minimum(r))
