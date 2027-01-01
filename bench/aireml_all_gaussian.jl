# Time per REML fit: AI-REML against the L-BFGS search, on the same data, whole fits, one core.
#   julia --project=<env> bench/aireml_all_gaussian.jl 32      (or 128 groups; 5 rows per group)
#   julia --project=<env> bench/aireml_all_gaussian.jl big     (3,000 and 30,000 rows)
# Best of 5 fits (AI-REML) or of 1 to 3 (L-BFGS), after one fit of each that is not timed.
# Behind the timing table in section 13 of the developer note on AI-REML.
using DRModels, Random, LinearAlgebra
const DR=DRModels
if ARGS[1]=="big"
for (G,m) in ((300,10),(3000,10))
 rng=MersenneTwister(1); n=G*m; g=repeat(1:G,inner=m); x=randn(rng,n); d=(;g,x,y=1 .+x+randn(rng,G)[g]+.5randn(rng,G)[g].*x+randn(rng,n))
 for (nm,f) in (("(1|g)",@formula(y~x+(1|g))),("(1+x|g)",@formula(y~x+(1+x|g)))), r in (:fast,:lbfgs)
  go()=DR._with_reml_engine(()->drm(bf(f,@formula(sigma~1)),Gaussian();data=d,method=:REML),DR._REMLEngine(r)); go(); println(nm," n=",n," ",r," ",round(1e3minimum(@elapsed(go()) for _ in 1:3),digits=1)," ms")
 end
end
exit()
end
G=parse(Int,ARGS[1]); m=5; n=G*m; rng=MersenneTwister(1)
g=repeat(1:G,inner=m); h=rand(rng,1:G,n); x=randn(rng,n); z=randn(rng,G)[g]; K=[0.5^abs(i-j) for i in 1:G,j in 1:G]; L=cholesky(K).L
tree=random_balanced_tree(G;branch_length=1/log2(G)); LP=cholesky(Symmetric(Matrix(sigma_phy_dense(tree;σ²_phy=1.0)))).L
r()=randn(rng,G); a=.7r();b=.4r();c=.5r();p=.7LP*r();k=.7L*r(); v=fill(0.05,n)
e()=.8randn(rng,n); eta=1 .+.5x
D=(;x,z,g,h,v,yi=eta+a[g]+e(),ys=eta+a[g]+b[g].*x+e(),yc=eta+a[g]+c[h]+e(),yp=eta+p[g]+e(),yk=eta+k[g]+e(),ypi=eta+p[g]+c[h]+e(),y2=eta+.5a[g]+.5r()[g]+e(),yh=eta+a[g]+.8exp.(.3x).*randn(rng,n))
s=@formula(sigma~1); B(m1,m2)=bf(mu1=m1,mu2=m2,sigma1=@formula(sigma1~1),sigma2=@formula(sigma2~1),rho12=@formula(rho12~1))
cs=[("(1|g)",bf(@formula(yi~x+(1|g)),s),(;)),("(1+x|g)",bf(@formula(ys~x+(1+x|g)),s),(;)),("(1|g)+(0+x|g)",bf(@formula(ys~x+(1|g)+(0+x|g)),s),(;)),
("(1|g)+(1|h)",bf(@formula(yc~x+(1|g)+(1|h)),s),(;)),("phylo(1|g)",bf(@formula(yp~x+phylo(1|g)),s),(;tree)),("phylo(1+x|g)",bf(@formula(yp~x+phylo(1+x|g)),s),(;tree)),
("phylo+(1|h)",bf(@formula(ypi~x+phylo(1|g)+(1|h)),s),(;tree)),("relmat(1|g)",bf(@formula(yk~x+relmat(1|g)),s),(;K)),("relmat(1+x|g)",bf(@formula(yk~x+relmat(1+x|g)),s),(;K)),("relmat+(1|h)",bf(@formula(yk~x+relmat(1|g)+(1|h)),s),(;K)),
("(1|g), sigma~x",bf(@formula(yh~x+(1|g)),@formula(sigma~x)),(;)),("relmat, sigma~x",bf(@formula(yk~x+relmat(1|g)),@formula(sigma~x)),(;K)),("meta_V+(1|g)",bf(@formula(yi~x+(1|g)+meta_V(v)),s),(;)),
("2 resp (1|p|g)",B(@formula(yi~x+(1|p|g)),@formula(y2~x+(1|p|g))),(;)),("2 resp phylo",B(@formula(yi~x+phylo(1|g)),@formula(y2~x+phylo(1|g))),(;tree))]
best(h,k)=(h(); minimum(@elapsed(h()) for _ in 1:k))
for (nm,f,kw) in cs
 try
  go()=drm(f,Gaussian();data=D,method=:REML,kw...)
  ea=DR._REMLEngine(:fast); eb=DR._REMLEngine(:lbfgs)
  A=DR._with_reml_engine(go,ea); ta=best(()->DR._with_reml_engine(go,ea),5)
  B0=DR._with_reml_engine(go,eb); tb=best(()->DR._with_reml_engine(go,eb),G>32 ? 1 : 3)
  println(rpad(nm,18)," G=",G," new ",round(1e3ta,digits=1)," ms old ",round(1e3tb,digits=1)," ms | dll ",round(loglik(A)-loglik(B0),sigdigits=2)," maxdtheta ",round(maximum(abs,A.theta-B0.theta),sigdigits=2)," | ",ea.finished," ",eb.finished," | ",convergence_status(A)," ",convergence_status(B0))
 catch err; println(rpad(nm,18)," ERR ",first(sprint(showerror,err),300)); end
 flush(stdout)
end
