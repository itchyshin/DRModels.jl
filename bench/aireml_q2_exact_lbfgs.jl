# Two responses, search time only, same four starts: the AI-REML loop against L-BFGS with the exact score
# (#2065). It asks whether a simpler method would do. 3 data sets per size, fastest of 3 runs each.
#   julia --project=<env with DRModels> bench/aireml_q2_exact_lbfgs.jl
using DRModels, LinearAlgebra, Random, Statistics; const DM = DRModels; const Op = DM.Optim
src = read(joinpath(@__DIR__, "aireml_q2_speed.jl"), String); include_string(Main, src[1:findfirst("out, kind, G, m = ARGS", src)[1]-1])
const lo = [-14.0, -Inf, -14.0, -Inf, -Inf, -7.5]; const hi = [Inf, Inf, Inf, Inf, Inf, 7.5]
starts(e) = [[DM.cov_to_lc([0.25 0.02; 0.02 0.25]); 0; 0; e], [DM.cov_to_lc([0.25 sign(e)*0.25; sign(e)*0.25 0.250025]); 0; 0; e],
             [DM.cov_to_lc([0.8 -0.64; -0.64 0.8]); -0.7; -0.7; 3.0], [DM.cov_to_lc([0.8 0.64; 0.64 0.8]); -0.7; -0.7; -3.0]]
function lb(p, x0)
    n = Ref(0)
    fg!(F, g, x) = (st = DM._aireml_try(p, x); n[] += 1; if st === nothing; g === nothing || fill!(g, 0); return 1e18; end;
        g === nothing || (g .= DM._aireml_score(st, DM._aireml_natural_score(p, st))); st.nll)
    r = Op.optimize(Op.only_fg!(fg!), x0, Op.LBFGS(linesearch = Op.LineSearches.BackTracking()), Op.Options(g_abstol = 1e-6, iterations = 500))
    return Op.minimum(r), n[]
end
function run(kind, G, seed)
    tab, extra = make(kind, G, 4, seed); f = fit((tab, extra), kind, true)[2]; re = f.ranef; X = [ones(4G) tab.x]; Y = [tab.y1 tab.y2]
    r = Y - X * (X \ Y); s = [std(r[:, j]) for j in 1:2]; p = DM._aireml_problem(re.Q_cond, re.prob.leaf_node, Y ./ s', X); e = atanh(cor(r)[1, 2])
    a() = minimum(DM._aireml_search(p, x; lo, hi).state.nll for x in starts(e)); st = sum(DM._aireml_search(p, x; lo, hi).steps for x in starts(e))
    b() = (q = [lb(p, x) for x in starts(e)]; (minimum(first, q), sum(last, q)))
    a(); b(); ta = minimum(@elapsed(a()) for _ in 1:3); tb = minimum(@elapsed(b()) for _ in 1:3)
    return ta, tb, a() - b()[1], st, b()[2]
end
for (k, G) in (("phylo", 128), ("phylo", 512), ("relmat", 100), ("relmat", 200))
    R = [run(k, G, 100G + i) for i in 1:3]
    println("$k $G  AI ", round(median(first.(R)), digits = 4), " s, L-BFGS exact ", round(median(getindex.(R, 2)), digits = 4), " s, nll AI-LB ", extrema(getindex.(R, 3)), " steps ", getindex.(R, 4), " evals ", getindex.(R, 5)); flush(stdout)
end
