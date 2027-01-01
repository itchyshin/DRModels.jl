module Test2138ICC

using DRModels, Test

# Native drmTMB 0.9.0, main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b,
# Totoro, one core, pkgload::load_all(), 2027-01-01. For the data below
# use factor(g), factor(h) and name matrix rows (and K columns) with ids.
# Pass tree = ape::read.tree(text = ...), K = K, A = K or coords = coords
# inside the corresponding R marker. For each formula and REML flag:
#   fit <- drmTMB(form, gaussian(), data = d, REML = rem)
#   logLik(fit)
#   icc(fit, component = cc)  # cc in names(fit$sdpars$mu)
# Rows below are (estimate, SE, lower, upper) at 95%, g first then h,
# independent of the order in which the two packages store components.
function check_icc(fit, method, ll, g, h = nothing)
    @test fit.converged
    @test estimation_method(fit) === method
    @test fit.loglik ≈ ll atol = 1e-6
    if h !== nothing
        @test_throws "pass `component" icc(fit)
        @test_throws "no structured component" icc(fit; component = :unknown)
    end
    for (component, ref) in (h === nothing ? ((nothing, g),) : ((:g, g), (:h, h)))
        r = icc(fit; component)
        @test r.method === :delta
        @test r.level == 0.95
        @test r.status === :ok
        @test r.estimate ≈ ref[1] atol = 1e-6
        @test r.se ≈ ref[2] atol = 1e-6
        @test r.ci.lower ≈ ref[3] atol = 1e-6
        @test r.ci.upper ≈ ref[4] atol = 1e-6
    end
end

@testset "ICC against native drmTMB (#2138)" begin
    i = 1:192
    g = repeat(1:16, inner = 12)
    h = repeat(1:12, 16)
    x = cos.(1.7 .* i)
    y = @. 0.4 + 0.5*x + sin(0.8*g) + 0.6*cos(2.1*h) + exp(0.65*sin(2.3*g))*sin(1.13*i)
    ids = ["g" * lpad(j, 2, "0") for j in 1:16]
    data = (; y, x, g = ids[g], h)
    K = [0.4^abs(u-w) for u in 1:16, w in 1:16]
    coords = hcat(1:16, (1:16) .% 3) .* 1.0
    pairs = ["($(ids[j]):0.6,$(ids[j+1]):0.6):0.4" for j in 1:2:16]
    tree = augmented_phy("(" * join(pairs, ",") * ");")

    @testset "(1 | g)" begin
        form = bf(@formula(y ~ x + (1 | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML), :ML, -282.826820232168,
                  (0.303687606265, 0.093007603178, 0.121396053748, 0.485979158782))
        check_icc(drm(form, Gaussian(); data, method = :REML), :REML, -285.009042234435,
                  (0.318641645454, 0.097323959700, 0.127890189608, 0.509393101299))
    end

    @testset "(1 | g) + (1 | h)" begin
        form = bf(@formula(y ~ x + (1 | g) + (1 | h)))
        check_icc(drm(form, Gaussian(); data, method = :ML), :ML, -275.372242746887,
                  (0.352887329123, 0.097758631542, 0.161283932122, 0.544490726124),
                  (0.153574969426, 0.075085325516, 0.006410435647, 0.300739503204))
        check_icc(drm(form, Gaussian(); data, method = :REML), :REML, -277.474019402554,
                  (0.363873264877, 0.101165092136, 0.165593327798, 0.562153201956),
                  (0.158492904044, 0.078241375069, 0.005142626807, 0.311843181281))
    end

    @testset "relmat(1 | g)" begin
        form = bf(@formula(y ~ x + relmat(1 | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML, K), :ML, -279.728223179715,
                  (0.261183924552, 0.083581503841, 0.097367187251, 0.425000661853))
        check_icc(drm(form, Gaussian(); data, method = :REML, K), :REML, -281.672980528216,
                  (0.275795846154, 0.088177934692, 0.102970269926, 0.448621422382))
    end

    @testset "animal(1 | g)" begin
        form = bf(@formula(y ~ x + animal(1 | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML, A = K, ids), :ML, -279.728223179715,
                  (0.261183924552, 0.083581503841, 0.097367187251, 0.425000661853))
        check_icc(drm(form, Gaussian(); data, method = :REML, A = K, ids), :REML, -281.672980528216,
                  (0.275795846154, 0.088177934692, 0.102970269926, 0.448621422382))
    end

    @testset "phylo(1 | g)" begin
        form = bf(@formula(y ~ x + phylo(1 | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML, tree), :ML, -281.203553782760,
                  (0.277773755569, 0.088684001836, 0.103956305964, 0.451591205173))
        check_icc(drm(form, Gaussian(); data, method = :REML, tree), :REML, -283.298181499793,
                  (0.292801063985, 0.093259554988, 0.110015694994, 0.475586432976))
    end

    @testset "spatial(1 | g)" begin
        form = bf(@formula(y ~ x + spatial(1 | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML, coords, ids), :ML, -281.699260833631,
                  (0.447397997010, 0.110426987752, 0.230965078095, 0.663830915925))
        check_icc(drm(form, Gaussian(); data, method = :REML, coords, ids), :REML, -282.733136354298,
                  (0.468808573548, 0.112854778967, 0.247617271288, 0.689999875807))
    end

    @testset "relmat(1 | g) + (1 | h)" begin
        form = bf(@formula(y ~ x + relmat(1 | g) + (1 | h)))
        check_icc(drm(form, Gaussian(); data, method = :ML, K), :ML, -272.086130621877,
                  (0.301360421187, 0.088973320870, 0.126975916695, 0.475744925678),
                  (0.156832499027, 0.076317260919, 0.007253416227, 0.306411581827))
        check_icc(drm(form, Gaussian(); data, method = :REML, K), :REML, -274.009052520823,
                  (0.313449736478, 0.092942357048, 0.131286064027, 0.495613408930),
                  (0.159993411703, 0.078585780845, 0.005968111550, 0.314018711856))
    end

    @testset "phylo(1 | g) + (1 | h)" begin
        form = bf(@formula(y ~ x + phylo(1 | g) + (1 | h)))
        check_icc(drm(form, Gaussian(); data, method = :ML, tree), :ML, -273.677602592333,
                  (0.323119693286, 0.094136897263, 0.138614765034, 0.507624621538),
                  (0.154817488431, 0.075554191676, 0.006733993865, 0.302900982998))
        check_icc(drm(form, Gaussian(); data, method = :REML, tree), :REML, -275.714691983702,
                  (0.334762801594, 0.097887535792, 0.142906756905, 0.526618846282),
                  (0.159047130116, 0.078367085979, 0.005450464024, 0.312643796207))
    end

    @testset "(1 | g) on mean and log SD" begin
        form = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ (1 | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML), :ML, -279.507979727606,
                  (0.299781310197, 0.096412320488, 0.110816634375, 0.488745986019))
        @test_throws "method = :REML is not implemented" drm(form, Gaussian(); data, method = :REML)
    end

    @testset "(1 | p | g) on mean and log SD" begin
        form = bf(@formula(y ~ x + (1 | p | g)), @formula(sigma ~ (1 | p | g)))
        check_icc(drm(form, Gaussian(); data, method = :ML), :ML, -279.458902896646,
                  (0.299819489952, 0.096324716472, 0.111026514847, 0.488612465058))
        check_icc(drm(form, Gaussian(); data, method = :REML), :REML, -283.741065193699,
                  (0.340813791892, 0.105700799060, 0.133644032596, 0.547983551187))
    end

    @testset "no scalar ICC in either package" begin
        fixed = drm(bf(@formula(y ~ x)), Gaussian(); data)
        @test_throws "no structured variance" icc(fixed)
        varying = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x)), Gaussian(); data)
        @test_throws "homoscedastic" icc(varying)
    end
end

end
