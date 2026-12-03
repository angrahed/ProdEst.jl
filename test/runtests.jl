using ProdEst, Test, DelimitedFiles, LinearAlgebra, Random, Statistics, Tables
import ForwardDiff

const PE = ProdEst
const FIXTURES = joinpath(@__DIR__, "fixtures")

# The panel written by test/stata/make_panel.jl: an empty field is a missing value.
function loadpanel()
    raw, header = readdlm(joinpath(FIXTURES, "panel.csv"), ','; header = true)
    columns = map(axes(raw, 2)) do c
        Union{Missing,Float64}[x isa AbstractString ? missing : Float64(x) for x in raw[:, c]]
    end
    return NamedTuple{Tuple(Symbol.(vec(header)))}(columns)
end

# Results written by the do-files in test/stata, one file for each estimator.
function loadstata(file)
    raw = readdlm(joinpath(FIXTURES, file), ','; skipstart = 1)
    return Dict((string(raw[r, 1]), string(raw[r, 2]), string(raw[r, 3])) => Float64(raw[r, 4]) for r in axes(raw, 1))
end

const PANEL = loadpanel()
const STATA = loadstata("stata.csv")
const STATA_LP = loadstata("stata_lp.csv")
const STATA_ACF = loadstata("stata_acf.csv")
const STATA_MARKUPS = loadstata("stata_markups.csv")
const STATA_BB = loadstata("stata_bb.csv")
const STATA_GO = loadstata("stata_go.csv")
const VARS = (; output = :y, free = :l, proxy = :i, id = :id, time = :year)

problem(data, method; state = [:k], proxy = [:i], exit = nothing, controls = Symbol[]) =
    PE.Problem(PE.Spec(method), Tables.columns(data), :y, [:l], state, proxy, :id, :year, exit, controls)

function fitted(data, spec; kw...)
    pb = problem(data, spec; kw...)
    f = PE.Fit(pb)
    @test PE.estimate!(f, pb, nothing, nothing) === PE.estimated
    return pb, f
end

@testset "ProdEst" begin

@testset "panel" begin
    id = ["b", "a", "b", "a", "a", missing, "c"]
    t = [2, 1, 1, 3, 2, 1, 5]
    p = PE.Panel(id, t)
    @test p.rows == [2, 5, 4, 3, 1, 7]              # firms in the order of their identifiers, then periods
    @test p.firm == [1, 1, 1, 2, 2, 3]
    @test p.time == [1, 2, 3, 1, 2, 5]
    @test p.lag == [0, 1, 2, 0, 4, 0]
    @test p.nfirms == 3 && p.ninput == 7
    # The panel is the same whatever the order of the rows.
    order = [4, 7, 1, 6, 3, 2, 5]
    q = PE.Panel(id[order], t[order])
    @test q.firm == p.firm && q.time == p.time && q.lag == p.lag && order[q.rows] == p.rows
    # Identifiers that cannot be sorted are numbered in order of first appearance.
    mixed = PE.Panel(Any[2, "a", 2, 1], [1, 1, 2, 1])
    @test mixed.rows == [1, 3, 2, 4] && mixed.firm == [1, 1, 2, 3]
    gap = PE.Panel([1, 1, 1], [1, 2, 4])
    @test gap.lag == [0, 1, 0]                      # a gap breaks the link
    @test PE.Panel([1, 1], [2.0, 3.0]).lag == [0, 1]
    @test_throws ArgumentError PE.Panel([1, 1], [1, 1])
    @test_throws ArgumentError PE.Panel([1, 1], [1.5, 2.5])
    @test_throws ArgumentError PE.Panel([missing], [1])
    @test PE.tofloat([1, missing, Inf, -Inf, NaN, 2.5], collect(1:6))[[1, 6]] == [1.0, 2.5]
    @test all(isnan, PE.tofloat([1, missing, Inf, -Inf, NaN, 2.5], collect(1:6))[2:5])
end

@testset "polynomial series" begin
    for nvars in 1:4, degree in 1:5
        monos = PE.monomials(nvars, degree)
        @test length(monos) == binomial(nvars + degree, degree) - 1
        @test allunique(monos) && all(1 .<= sum.(monos) .<= degree)
    end
    Z = randn(Xoshiro(1), 50, 3)
    monos = PE.monomials(3, 4)
    M = zeros(50, 1 + length(monos))
    PE.polynomial!(M, 1, Z, monos)
    for (k, e) in enumerate(monos)
        @test M[:, 1+k] ≈ vec(prod(Z .^ e'; dims = 2))
    end
    @test PE.termname([2, 0, 1], ["k", "a", "i"]) == "k^2*i"
    b = PE.MarkovBasis(3, true)
    @test length(b) == 10 && (b.a[1], b.b[1]) == (0, 0)
    @test Set(zip(b.a, b.b)) == Set((a, c) for a in 0:3 for c in 0:3 if a + c <= 3)
    @test PE.MarkovBasis(3, false).b == 0:3 && all(iszero, PE.MarkovBasis(3, false).a)
end

@testset "least squares" begin
    rng = Xoshiro(2)
    X = randn(rng, 3000, 6)
    y = randn(rng, 3000)
    w = Float64.(rand(rng, 0:3, 3000))
    G, b, s = zeros(6, 6), zeros(6), PE.Scratch(6)
    PE.wcross!(G, b, X, y, w, s)
    @test Symmetric(G, :U) ≈ X' * (w .* X)
    @test b ≈ X' * (w .* y)
    d = zeros(6)
    x = PE.psdsolve!(zeros(6), PE.psdfactor!(copy(G), d), d, b)
    @test x ≈ (X' * (w .* X)) \ (X' * (w .* y))
    # A column that repeats another is dropped: its coefficient is zero and the fit is unchanged.
    Xc = hcat(X, X[:, 2] .- 2 .* X[:, 5])
    Gc, bc, dc = zeros(7, 7), zeros(7), zeros(7)
    PE.wcross!(Gc, bc, Xc, y, w, PE.Scratch(7))
    F = PE.psdfactor!(copy(Gc), dc)
    xc = PE.psdsolve!(zeros(7), F, dc, bc)
    @test F.rank == 6 && count(iszero, xc) == 1
    @test Xc * xc ≈ X * x
    inv = PE.psdinverse(Gc)
    @test inv * bc ≈ xc
end

@testset "probit and logit" begin
    rng = Xoshiro(3)
    X = hcat(ones(4000), randn(rng, 4000, 3))
    index = X * [-0.5, 0.8, -0.4, 0.2]
    w = Float64.(rand(rng, 0:2, 4000))
    for link in (:probit, :logit)
        y = Float64.(rand(rng, 4000) .< PE.cdf.(link, index))
        γ = zeros(4)
        bw = PE.BinaryWork(4000, 4)
        @test PE.fitbinary!(γ, X, y, w, link, bw, PE.Scratch(4))
        @test bw.η ≈ X * γ
        PE.likelihood!(bw, γ, X, y, w, link)                    # each row's score and curvature at the estimate
        @test maximum(abs, X' * bw.score) < 1e-8                 # the score equations hold
        loglik(g) = sum(w[i] * (y[i] == 1 ? log(PE.cdf(link, dot(X[i, :], g))) : log1p(-PE.cdf(link, dot(X[i, :], g))))
                        for i in 1:4000)
        @test ForwardDiff.gradient(loglik, γ) ≈ X' * bw.score atol = 1e-7
        H = zeros(4, 4)
        PE.wcross!(H, nothing, X, nothing, bw.curv, PE.Scratch(4))
        @test Symmetric(H, :U) ≈ -ForwardDiff.hessian(loglik, γ) rtol = 1e-8
        @test γ ≈ [-0.5, 0.8, -0.4, 0.2] atol = 0.15
        # Close to the solution one iteration is enough: the step that would follow it is taken
        # through the factor in hand, without a second Hessian.
        near = γ .+ 1e-5
        @test PE.fitbinary!(near, X, y, w, link, bw, PE.Scratch(4); maxiter = 1) && isapprox(near, γ; rtol = 1e-9)
        # Scores and curvature in the far tails stay finite.
        @test all(isfinite, PE.linkterms(link, -40.0, 1.0)) && all(isfinite, PE.linkterms(link, 40.0, 1.0))
    end
    # Perfect separation is reported, not returned as an estimate. Under the logit the Hessian
    # loses rank before the iterations run out and the line search stalls, which is not convergence.
    xs = collect(range(-1, 1; length = 200))
    for link in (:probit, :logit), K in (2, 4)
        X = reduce(hcat, [xs .^ j for j in 0:K-1])
        @test !PE.fitbinary!(zeros(K), X, Float64.(xs .> 0), ones(200), link, PE.BinaryWork(200, K), PE.Scratch(K))
    end
end

# The concentrated residual of the last step, written without any of the package's buffers.
function reference(β, mk, P, attrition)
    h = (mk.φlag .- mk.Slag * β .- mk.μh) ./ mk.σh
    v = attrition ? (P .- mk.μP) ./ mk.σP : ones(length(h))
    B = reduce(hcat, [mk.sw .* v .^ a .* h .^ b for (a, b) in zip(mk.basis.a, mk.basis.b)])
    target = mk.sw .* (mk.base .- mk.S * β)
    return target .- B * ((B'B) \ (B'target)) .+ mk.sw .* mk.shift
end

@testset "last step: residual and Jacobian" begin
    data = simulate_panel(firms = 300, periods = 8, seed = 4, exit = true, age = true, βa = -0.01)
    specs = ((OP(), [:i]), (OP(markov_degree = 2), [:i]), (OP(:prodest; attrition = true), [:i]), (LP(), [:m]),
             (ACF(degree = 2), [:m]), (ACF(degree = 2, innovation = :output), [:m]))
    for (spec, proxy) in specs, exit in (nothing, :exit), weighted in (false, true)
        pb = problem(data, spec; state = [:k, :age], proxy, exit)
        f = PE.Fit(pb)
        counts = weighted ? Float64.(rand(Xoshiro(5), 0:3, pb.panel.nfirms)) : nothing
        @test PE.estimate!(f, pb, counts, nothing) === PE.estimated
        mk = f.markov
        β = mk.β .+ (pb.moments ? [-0.03, 0.02, -0.003] : [0.02, -0.003])     # away from the solution
        Q = PE.evaluate!(mk, β; jacobian = true)
        ref = reference(β, mk, f.P, pb.attrition)
        @test mk.e ≈ ref rtol = 1e-8
        J = ForwardDiff.jacobian(b -> reference(b, mk, f.P, pb.attrition), β)
        @test mk.J ≈ J rtol = 1e-6
        # The criterion: the sum of squared residuals, or the moments' quadratic form.
        Z = mk.sw .* mk.Z
        criterion(b) = (r = reference(b, mk, f.P, pb.attrition); pb.moments ? dot(Z'r, (Z'Z) \ (Z'r)) : sum(abs2, r))
        @test Q ≈ criterion(β)
        @test mk.g ≈ ForwardDiff.gradient(criterion, β) ./ 2 rtol = 1e-6
        # At the solution the gradient vanishes.
        PE.evaluate!(mk, mk.β; jacobian = true)
        @test maximum(abs, mk.g) < 1e-7 * mk.scale
    end
end

@testset "search" begin
    data = simulate_panel(firms = 400, periods = 8, seed = 6)
    pb, f = fitted(data, OP())
    mk = f.markov
    best = copy(mk.β)
    for start in ([0.0], [0.2], [0.6], [1.0])                  # the same minimum from distant starts
        Q, ok = PE.search!(mk, start)
        @test ok && isapprox(mk.β, best; atol = 1e-8) && Q ≈ f.Q
    end
    # The criterion has a second, higher minimum at a negative coefficient. A search that starts
    # in its basin stays there; the estimate is the lower of the two.
    Q, ok = PE.search!(mk, [-0.2])
    @test ok && mk.β[1] < -0.5 && Q > f.Q + 1
    grid = [PE.evaluate!(mk, [b]) for b in range(-1.5, 2; length = 351)]
    @test minimum(grid) >= f.Q * (1 - 1e-12)
end

@testset "Stata's opreg" begin
    ref(spec, eq, name) = STATA[(spec, eq, name)]
    m = prodest(PANEL, OP(:opreg); VARS..., state = :k, exit = :exit)
    @test coefnames(m) == ["l", "k"]
    @test coef(m)[1] ≈ ref("opreg_k", "y", "l") rtol = 1e-12
    @test coef(m)[2] ≈ ref("opreg_k", "y", "k") rtol = 1e-6       # opreg stops nl at eps(1e-4)
    @test coef(m)[2] ≈ ref("tight_k", "NL", "STATE") rtol = 1e-4  # nl with numerical derivatives
    @test m.criterion ≈ ref("tight_k", "NL", "rss") rtol = 1e-11
    @test (m.nobs, m.nexit, m.npairs) == (ref("opreg_k", "N", "partlin"), ref("opreg_k", "N", "probit"), ref("opreg_k", "N", "nl"))

    m = prodest(PANEL, OP(:opreg); VARS..., state = [:k, :age], exit = :exit)
    @test coef(m)[1] ≈ ref("opreg_kage", "y", "l") rtol = 1e-12
    @test coef(m)[2] ≈ ref("opreg_kage", "y", "k") rtol = 1e-5
    @test coef(m)[3] ≈ ref("opreg_kage", "y", "age") rtol = 1e-4
    @test m.criterion ≈ ref("tight_kage", "NL", "rss") rtol = 1e-8
    @test (m.nobs, m.nexit, m.npairs) == (ref("opreg_kage", "N", "partlin"), ref("opreg_kage", "N", "probit"), ref("opreg_kage", "N", "nl"))
    # Our minimum is at least as low as Stata's.
    pb, f = fitted(PANEL, OP(:opreg); state = [:k, :age], exit = :exit)
    @test f.Q <= PE.evaluate!(f.markov, [ref("tight_kage", "NL", "STATE1"), ref("tight_kage", "NL", "STATE2")])
    # Standard errors: opreg's bootstrap (400 replications) against the analytic ones and ours.
    theirs = [ref("opreg_kage", "se", n) for n in ("l", "k", "age")]
    @test stderror(m) ≈ theirs rtol = 0.3
    mb = prodest(PANEL, OP(:opreg); VARS..., state = [:k, :age], exit = :exit, vce = Bootstrap(reps = 400))
    @test stderror(mb) ≈ theirs rtol = 0.15
    @test mb.failed == 0 && coef(mb) == coef(m)

    m = prodest(PANEL, OP(:opreg); VARS..., state = :k, exit = :exit, controls = :x)
    @test coefnames(m) == ["l", "k", "x"]
    @test coef(m)[[1, 3]] ≈ [ref("opreg_kx", "y", "l"), ref("opreg_kx", "y", "x")] rtol = 1e-12
    @test coef(m)[2] ≈ ref("opreg_kx", "y", "k") rtol = 1e-6
end

@testset "Stata's prodest" begin
    ref(spec, name) = STATA[(spec, "_", name)]
    boot = Bootstrap(reps = 3)
    for (spec, state, method) in (("prodest_k", [:k], OP(:prodest)),
                                  ("prodest_k_att", [:k], OP(:prodest; attrition = true)),
                                  ("prodest_kage_att", [:k, :age], OP(:prodest; attrition = true)),
                                  ("prodest_kage_p4", [:k, :age], OP(:prodest; degree = 4)))
        m = prodest(PANEL, method; VARS..., state, vce = boot)
        names = coefnames(m)
        @test coef(m)[1] ≈ ref(spec, "l") rtol = 1e-12
        # prodest run to convergence by Newton-Raphson on numerical derivatives.
        @test coef(m)[2:end] ≈ [ref(spec, n) for n in names[2:end]] rtol = 2e-6
        # Its default, Nelder-Mead, stops short of the minimum: within 30% here, no closer.
        @test coef(m)[2:end] ≈ [ref(spec * "_nm", n) for n in names[2:end]] rtol = 0.3
    end
    theirs = [STATA[("prodest_kage", "se", n)] for n in ("l", "k", "age")]
    m = prodest(PANEL, OP(:prodest); VARS..., state = [:k, :age], vce = Bootstrap(reps = 400))
    @test stderror(m) ≈ theirs rtol = 0.15
    # prodest can only bootstrap; the analytic standard errors agree with its bootstrap.
    @test stderror(prodest(PANEL, OP(:prodest); VARS..., state = [:k, :age])) ≈ theirs rtol = 0.15
end

@testset "Stata's levpet and prodest, method(lp)" begin
    ref(spec, name) = STATA_LP[(spec, "b", name)]
    lp = (; VARS..., proxy = :m)
    m = prodest(PANEL, LP(:levpet); lp..., state = :k)
    @test coefnames(m) == ["l", "k"] && m.method isa LP
    @test coef(m)[1] ≈ ref("levpet_k", "l") rtol = 1e-12
    # levpet's line search stops within 2% of the minimum of its criterion; prodest, run to
    # convergence on the same criterion, agrees to seven digits.
    @test coef(m)[2] ≈ ref("levpet_k", "k") rtol = 0.02
    @test coef(m)[2] ≈ ref("prodest_k", "k") rtol = 1e-7
    pb, f = fitted(PANEL, LP(); proxy = [:m])
    @test f.Q < PE.evaluate!(f.markov, [ref("levpet_k", "k")]) - 1e-3
    # Standard errors: levpet's bootstrap (200 replications) against the analytic ones.
    @test stderror(m) ≈ [STATA_LP[("levpet_k", "se", n)] for n in ("l", "k")] rtol = 0.15
    @test coef(prodest(PANEL, LP(); lp..., state = :k)) == coef(m)        # the default is levpet's specification

    for (spec, state, method) in (("prodest_k", [:k], LP(:prodest)),
                                  ("prodest_kage", [:k, :age], LP(:prodest)),
                                  ("prodest_kage_att", [:k, :age], LP(:prodest; attrition = true)))
        m = prodest(PANEL, method; lp..., state)
        names = coefnames(m)
        @test coef(m)[1] ≈ ref(spec, "l") rtol = 1e-12
        @test coef(m)[2:end] ≈ [ref(spec, n) for n in names[2:end]] rtol = 2e-6
        # Nelder-Mead, prodest's default, stops short of the minimum: the age coefficient it
        # reports for the second specification is 0.4 of the one at the minimum.
        @test coef(m)[2:end] ≈ [ref(spec * "_nm", n) for n in names[2:end]] rtol = 0.2
    end
    theirs = [STATA_LP[("prodest_kage", "se", n)] for n in ("l", "k", "age")]
    m = prodest(PANEL, LP(:prodest); lp..., state = [:k, :age])
    @test stderror(m) ≈ theirs rtol = 0.15
    @test stderror(prodest(PANEL, LP(:prodest); lp..., state = [:k, :age], vce = Bootstrap(reps = 400))) ≈ theirs rtol = 0.15

    # Two proxies. Investment and materials are close to collinear in this panel given capital,
    # and Stata drops a polynomial term from the first step that is kept here, so the two agree
    # to three digits only.
    m = prodest(PANEL, LP(:levpet); lp..., proxy = [:m, :i], state = :k)
    @test m.proxy == [:m, :i]
    @test coef(m) ≈ [ref("levpet_k_mi", "l"), ref("levpet_k_mi", "k")] rtol = 2e-3
    @test coef(m) ≈ [ref("prodest_k_mi", "l"), ref("prodest_k_mi", "k")] rtol = 2e-3
end

@testset "ACF: roots of the moment conditions" begin
    data = simulate_panel(firms = 1000, periods = 10, seed = 21, ρl = 0.3)
    acf = (; VARS..., proxy = :m, state = :k)
    m = prodest(data, ACF(); acf...)
    @test m.method isa ACF && coefnames(m) == ["l", "k"]
    @test coef(m) ≈ [0.6, 0.3] atol = 0.06                      # the true coefficients
    @test all(abs.(coef(m) .- [0.6, 0.3]) .< 4 .* stderror(m))
    roots = moment_roots(m)
    @test length(roots) >= 2 && count(r -> r.selected, roots) == 1
    chosen = only(r for r in roots if r.selected)
    @test chosen.coef == coef(m) && all(>=(0), chosen.response)
    # The other root makes productivity the labour shock: labour's coefficient is above one,
    # capital's near zero, and the innovation is negatively correlated with labour.
    false_root = only(r for r in roots if r.response[1] < 0 && abs(r.coef[1] - 1.26) < 0.1)
    @test abs(false_root.coef[2]) < 0.1
    # It is closer to OLS than the root reported, which is why a search from OLS can end there.
    pb, f = fitted(data, ACF(); proxy = [:m])
    @test norm(false_root.coef .- pb.start) < norm(coef(m) .- pb.start)
    # Both solve the moment conditions exactly.
    for r in roots
        @test PE.evaluate!(f.markov, r.coef) < 1e-12 * f.markov.scale
        @test maximum(abs, (f.markov.sw .* f.markov.Z)' * f.markov.e) < 1e-6
    end
    # A search from given coefficients reports the root it reaches, whatever its properties.
    ms = prodest(data, ACF(start = false_root.coef .+ 0.01); acf...)
    @test coef(ms) ≈ false_root.coef rtol = 1e-8
    @test length(moment_roots(ms)) == 1 && moment_roots(ms)[1].selected
    @test all(isfinite, stderror(ms))
    @test occursin("2 roots found", sprint(show, MIME"text/plain"(), m)) || length(roots) != 2
    @test !occursin("roots found", sprint(show, MIME"text/plain"(), ms))
    @test_throws ArgumentError prodest(data, ACF(start = [0.5]); acf...)
    # The moment conditions on output, as in acfest, give much the same estimate.
    my = prodest(data, ACF(innovation = :output); acf...)
    @test coef(my) ≈ coef(m) atol = 0.03
    # OP and LP minimise a criterion: no roots to report.
    @test isempty(moment_roots(prodest(data, LP(); acf...)))
end

@testset "Stata's prodest, acf and acfest" begin
    ref(spec, name) = STATA_ACF[(spec, "b", name)]
    acf = (; VARS..., proxy = :m)
    # prodest's criterion, computed in Stata at the two solutions it reports, against ours at the
    # same points: the two programs work with the same function.
    pb, f = fitted(PANEL, ACF(:prodest); proxy = [:m])
    mk = f.markov
    n = length(pb.y2)
    @test n == STATA_ACF[("prodest_k", "crit", "N")]
    neldermead, newton = [ref("prodest_k_nm", "l"), ref("prodest_k_nm", "k")], [ref("prodest_k", "l"), ref("prodest_k", "k")]
    @test PE.evaluate!(mk, neldermead) / n ≈ STATA_ACF[("prodest_k_nm", "crit", "value")] rtol = 1e-6
    @test PE.evaluate!(mk, newton) / n ≈ STATA_ACF[("prodest_k", "crit", "value")] rtol = 1e-4
    # Neither solves the moment conditions: Nelder-Mead, prodest's default, stays near OLS, and
    # Newton-Raphson stops short of the root that a search from its solution reaches here.
    @test STATA_ACF[("prodest_k_nm", "crit", "value")] > 1e-3 && STATA_ACF[("prodest_k", "crit", "value")] > 1e-9
    @test neldermead ≈ pb.start atol = 0.05
    ms = prodest(PANEL, ACF(:prodest; start = newton); acf..., state = :k)
    @test coef(ms) ≈ newton atol = 0.002
    pbs, fs = fitted(PANEL, ACF(:prodest; start = newton); proxy = [:m])
    @test fs.Q / n < 1e-20
    @test coef(prodest(PANEL, ACF(:prodest); acf..., state = :k)) ≈ coef(ms) rtol = 1e-8      # the root selected by default

    # With age as a second state variable prodest ends near the root where productivity is the
    # labour shock; so does acfest. The default here is the other root.
    for (spec, state, proxy, method) in (("prodest_kage", [:k, :age], :m, ACF(:prodest)),
                                         ("prodest_kage_att", [:k, :age], :m, ACF(:prodest; attrition = true)),
                                         ("prodest_op_kage", [:k, :age], :i, ACF(:prodest)))
        theirs = [ref(spec, n) for n in ("l", "k", "age")]
        with(start) = ACF(method.degree, method.markov_degree, method.attrition, method.link, method.timing,
                          method.innovation, method.lagfirst, start, method.translog, method.instruments)
        ms = prodest(PANEL, with(theirs); acf..., proxy, state)
        @test coef(ms) ≈ theirs atol = 0.03
        @test moment_roots(ms)[1].response[1] < 0 && coef(ms)[1] > 1.2 && abs(coef(ms)[2]) < 0.06
        m = prodest(PANEL, method; acf..., proxy, state)
        @test 0.5 < coef(m)[1] < 0.65 && 0.25 < coef(m)[2] < 0.32
        @test any(r -> isapprox(r.coef, coef(ms); rtol = 1e-6), moment_roots(m))        # the search lists Stata's root too
    end

    # acfest: the same root from its solution, to the precision of its Nelder-Mead search.
    for (spec, state, method) in (("acfest_k", [:k], ACF(:acfest)), ("acfest_kage", [:k, :age], ACF(:acfest)),
                                  ("acfest_kage_second", [:k, :age], ACF(:acfest; degree = 2)))
        theirs = [ref(spec, String(v)) for v in vcat(:l, state)]
        ms = prodest(PANEL, ACF(:acfest; degree = method.degree, start = theirs); acf..., state)
        @test coef(ms) ≈ theirs rtol = 5e-4
        @test moment_roots(ms)[1].response[1] < 0
        m = prodest(PANEL, method; acf..., state)
        @test 0.5 < coef(m)[1] < 0.7 && 0.25 < coef(m)[2] < 0.33
    end
    # acfest's bootstrap holds the first step fixed, so it understates the standard errors a little.
    theirs = [ref("acfest_kage", n) for n in ("l", "k", "age")]
    ms = prodest(PANEL, ACF(:acfest; start = theirs); acf..., state = [:k, :age])
    @test stderror(ms) ≈ [STATA_ACF[("acfest_kage", "se", n)] for n in ("l", "k", "age")] rtol = 0.25
end

@testset "translog" begin
    @test PE.products([1.0 2.0 3.0]) == [1.0 2.0 3.0 4.0 6.0 9.0]
    @test PE.productnames(["l", "k", "a"]) == ["l^2", "l*k", "l*a", "k^2", "k*a", "a^2"]
    @test [PE.productindex(i, j, 3) for i in 1:3, j in 1:3] == [1 2 3; 2 4 5; 3 5 6]

    truth = [0.6, 0.3, -0.03, 0.05, -0.02]
    data = simulate_panel(firms = 2000, periods = 10, seed = 31, ρl = 0.3, βll = truth[3], βlk = truth[4], βkk = truth[5])
    l, k = data.l, data.k
    acf = (; VARS..., proxy = :m, state = :k)
    m = prodest(data, ACF(translog = true); acf...)
    b = coef(m)
    @test coefnames(m) == ["l", "k", "l^2", "l*k", "k^2"]
    @test all(abs.(b .- truth) .< 4 .* stderror(m)) && isapprox(b[1:2], truth[1:2]; atol = 0.05)
    @test residuals(m) ≈ data.y .- b[1] .* l .- b[2] .* k .- b[3] .* l .^ 2 .- b[4] .* l .* k .- b[5] .* k .^ 2
    @test cor(Float64.(productivity(m)), data.omega) > 0.95

    # The elasticity of an input is the derivative of log output in it.
    θ = elasticity(m, :l)
    @test θ ≈ b[1] .+ 2b[3] .* l .+ b[4] .* k
    @test elasticity(m, "k") ≈ b[2] .+ b[4] .* l .+ 2b[5] .* k
    @test sqrt(mean(abs2, θ .- (truth[1] .+ 2truth[3] .* l .+ truth[4] .* k))) < 0.06
    rts = returns_to_scale(m)
    @test rts.estimate ≈ mean(θ) + mean(elasticity(m, :k))
    g = [1, 1, 2mean(l), mean(l) + mean(k), 2mean(k)]
    @test rts.stderror ≈ sqrt(g' * vcov(m) * g)
    @test returns_to_scale(m; inputs = :l).estimate ≈ mean(θ)
    @test occursin("Mean elasticities: l ", sprint(show, MIME"text/plain"(), m))

    # One instrument for each term: the term itself, with labour lagged.
    pb, f = fitted(data, ACF(translog = true); proxy = [:m])
    Z = pb.Zinst
    @test Z[:, 1] == pb.S2lag[:, 1] && Z[:, 2] == pb.S2[:, 2]
    @test Z[:, 3:5] == hcat(Z[:, 1] .^ 2, Z[:, 1] .* Z[:, 2], Z[:, 2] .^ 2)
    @test pb.S2[:, 3:5] == hcat(pb.S2[:, 1] .^ 2, pb.S2[:, 1] .* pb.S2[:, 2], pb.S2[:, 2] .^ 2)
    roots = moment_roots(m)
    chosen = only(r for r in roots if r.selected)
    @test chosen.coef == b && all(>=(0), chosen.response)
    for r in roots
        @test PE.evaluate!(f.markov, r.coef) < 1e-12 * f.markov.scale
    end
    ms = prodest(data, ACF(translog = true, start = b .+ 0.002); acf...)
    @test coef(ms) ≈ b rtol = 1e-7
    @test_throws ArgumentError prodest(data, ACF(translog = true, start = [0.6, 0.3]); acf...)

    # A Cobb-Douglas technology: the added terms are zero within their standard errors.
    plain = simulate_panel(firms = 2000, periods = 10, seed = 32, ρl = 0.3)
    m0 = prodest(plain, ACF(); acf...)
    mt = prodest(plain, ACF(translog = true); acf...)
    @test all(abs.(coef(mt)[3:5]) .< 3 .* stderror(mt)[3:5]) && isapprox(coef(mt)[1:2], coef(m0); atol = 0.03)
    @test all(==(coef(m0)[1]), elasticity(m0, :l)) && all(==(coef(m0)[2]), elasticity(m0, :k))
    @test returns_to_scale(m0).estimate ≈ sum(coef(m0))
    @test_throws ArgumentError elasticity(m0, :m)

    # Two states: every square and product, and elasticities that are missing where an input is.
    aged = simulate_panel(firms = 1500, periods = 10, seed = 33, ρl = 0.3, age = true, βa = -0.01)
    aged = merge(aged, (; k = [r % 40 == 0 ? missing : aged.k[r] for r in eachindex(aged.k)]))
    m2 = prodest(aged, ACF(translog = true); acf..., state = [:k, :age])
    @test coefnames(m2) == ["l", "k", "age", "l^2", "l*k", "l*age", "k^2", "k*age", "age^2"]
    # The coefficient on capital is its elasticity where labour, capital and age are all zero;
    # the elasticity at the firms' own inputs is the one to compare with 0.3.
    @test mean(skipmissing(elasticity(m2, :l))) ≈ 0.6 atol = 0.05
    @test mean(skipmissing(elasticity(m2, :k))) ≈ 0.3 atol = 0.05
    c = coef(m2)
    θk = elasticity(m2, :k)
    @test ismissing.(θk) == ismissing.(aged.k)
    @test isequal(θk, c[2] .+ c[5] .* aged.l .+ 2c[7] .* aged.k .+ c[8] .* aged.age)
    @test_throws ArgumentError prodest(aged, ACF(:prodest; translog = true); acf..., state = [:k, :age])

    @test !ACF().translog && ACF(translog = true).instruments === :products
    @test ACF(:prodest; translog = true).instruments === :prodest && ACF(:acfest; translog = true).instruments === :products
    @test_throws ArgumentError ACF(instruments = :lags)

    # The bootstrap starts each replication from the estimate.
    small = simulate_panel(firms = 400, periods = 8, seed = 34, ρl = 0.3)
    mb = prodest(small, ACF(translog = true); acf..., vce = Bootstrap(reps = 100, seed = 3))
    @test mb.failed == 0 && isapprox(stderror(mb), stderror(prodest(small, ACF(translog = true); acf...)); rtol = 0.35)
end

@testset "markups" begin
    data = simulate_panel(firms = 2000, periods = 10, seed = 41, ρl = 0.3)
    acf = (; VARS..., proxy = :m, state = :k)
    m = prodest(data, ACF(); acf...)
    μ = markups(m, data.share)
    ε = residuals(m) .- productivity(m)                         # the first-step residual
    @test μ ≈ coef(m)[1] ./ (data.share .* exp.(ε))
    @test markups(m, data.share; corrected = false) ≈ coef(m)[1] ./ data.share
    @test markups(m, data.share; input = :l) == μ && markups(m, data.share; input = "l") == μ
    # The simulated firm sets its share to θ / (markup · exp(η)), so the estimate is the true
    # markup times β̂/β, up to the error in the first-step residual.
    @test median(μ ./ data.markup) ≈ coef(m)[1] / 0.6 rtol = 0.01
    @test cor(Float64.(μ), data.markup) > 0.99
    # Without the correction the shock to output passes into the markup.
    raw = markups(m, data.share; corrected = false)
    @test std(log.(raw ./ data.markup)) > 3 * std(log.(μ ./ data.markup))
    @test cor(Float64.(raw), data.markup) < 0.9

    # Translog: the elasticity varies with the firm's inputs.
    curved = simulate_panel(firms = 5000, periods = 10, seed = 42, ρl = 0.3, βll = -0.03, βlk = 0.05, βkk = -0.02)
    mt = prodest(curved, ACF(translog = true); acf...)
    μt = markups(mt, curved.share)
    @test μt ≈ elasticity(mt, :l) ./ (curved.share .* exp.(residuals(mt) .- productivity(mt)))
    @test cor(Float64.(μt), curved.markup) > 0.97 && isapprox(mean(μt), mean(curved.markup); rtol = 0.05)
    θtrue = 0.6 .- 0.06 .* curved.l .+ 0.05 .* curved.k
    @test sqrt(mean(abs2, elasticity(mt, :l) .- θtrue)) < 0.03
    # A Cobb-Douglas form puts the variation in the elasticity into the markup.
    μc = markups(prodest(curved, ACF(); acf...), curved.share)
    @test median(abs.(μt ./ curved.markup .- 1)) < 0.75 * median(abs.(μc ./ curved.markup .- 1))

    # Any estimator supplies the elasticity.
    for model in (prodest(data, LP(); acf...), prodest(data, OP(); acf..., proxy = :i))
        @test markups(model, data.share) ≈ coef(model)[1] ./ (data.share .* exp.(residuals(model) .- productivity(model)))
    end

    # Rows without a usable share, or without a first-step fit, give missing.
    share = Vector{Union{Missing,Float64}}(data.share)
    share[1], share[2], share[3], share[4] = missing, 0.0, -0.2, NaN
    @test all(ismissing, markups(m, share)[1:4]) && markups(m, share)[5:end] == μ[5:end]
    gaps = simulate_panel(firms = 300, periods = 8, seed = 43, missing_proxy = 0.1)
    op = prodest(gaps, OP(); VARS..., state = :k)
    @test ismissing.(markups(op, gaps.share)) == ismissing.(gaps.i)
    @test !any(ismissing, markups(op, gaps.share; corrected = false))

    # The input must be free, and named when there are several.
    @test_throws DimensionMismatch markups(m, data.share[1:10])
    @test_throws ArgumentError markups(m, data.share; input = :k)
    @test_throws ArgumentError markups(m, data.share; input = :nope)
    energy = merge(data, (; e = 0.5 .* data.l .+ randn(Xoshiro(5), length(data.l))))
    two = prodest(energy, LP(); acf..., free = [:l, :e])
    @test_throws ArgumentError markups(two, data.share)
    @test markups(two, data.share; input = :e, corrected = false) ≈ coef(two)[2] ./ data.share
end

@testset "Stata's markupest" begin
    ref(spec, names) = [STATA_MARKUPS[(spec, "b", n)] for n in names]
    rows, header = readdlm(joinpath(FIXTURES, "stata_markups_rows.csv"), ','; header = true)
    column(name) = rows[:, findfirst(==(name), vec(header))]
    sample = Int.(column("row"))
    acf = (; VARS..., proxy = :m, state = :k)
    # markupest takes the share of the input in revenue to be exp(input)/exp(output).
    share = exp.(PANEL.l .- PANEL.y)
    at(model, b) = (copy = deepcopy(model); copy.coef .= b; copy)
    cobbdouglas, translog = ("l", "k"), ("l", "k", "lXl", "lXk", "kXk")
    # At the coefficients Stata reports, its markups: the elasticity, the share and the correction.
    for (names, method) in ((cobbdouglas, ACF(:prodest)), (translog, ACF(:prodest; translog = true)))
        model = prodest(PANEL, method; acf...)
        prefix = length(names) == 2 ? "cd" : "tl"
        for (spec, corrected) in (("$(prefix)_nm", true), (prefix, true), ("$(prefix)_raw", false))
            μ = markups(at(model, ref(replace(spec, "_raw" => ""), names)), share; corrected)
            @test !any(ismissing, μ[sample])
            @test μ[sample] ≈ column("mu_$spec") rtol = 1e-9
        end
    end

    # Its translog criterion, computed in Stata at the two solutions, against ours at the same points.
    pb, f = fitted(PANEL, ACF(:prodest; translog = true); proxy = [:m])
    mk = f.markov
    n = length(pb.y2)
    @test n == STATA_MARKUPS[("tl", "crit", "N")]
    neldermead, newton = ref("tl_nm", translog), ref("tl", translog)
    @test PE.evaluate!(mk, neldermead) / n ≈ STATA_MARKUPS[("tl_nm", "crit", "value")] rtol = 1e-7
    @test PE.evaluate!(mk, newton) / n ≈ STATA_MARKUPS[("tl", "crit", "value")] rtol = 1e-6
    # Neither solves the moment conditions. Nelder-Mead stays near OLS; Newton-Raphson stops short
    # of a root that a search from its solution reaches here, and at which labour falls when
    # productivity rises.
    @test STATA_MARKUPS[("tl_nm", "crit", "value")] > 1e-3 && STATA_MARKUPS[("tl", "crit", "value")] > 1e-6
    @test neldermead[1:2] ≈ pb.start[1:2] atol = 0.05
    ms = prodest(PANEL, ACF(:prodest; translog = true, start = newton); acf...)
    @test PE.evaluate!(mk, coef(ms)) / n < 1e-20 && moment_roots(ms)[1].response[1] < 0
    @test coef(ms)[1:2] ≈ newton[1:2] atol = 0.1
    # The default is another root.
    m = prodest(PANEL, ACF(:prodest; translog = true); acf...)
    @test all(>=(0), only(r for r in moment_roots(m) if r.selected).response) && 0.6 < coef(m)[1] < 0.9
    # The Cobb-Douglas case is the one already checked against prodest.
    @test ref("cd", cobbdouglas) == [STATA_ACF[("prodest_k", "b", n)] for n in cobbdouglas]
end

# Gross output: labour and materials free, capital the state. Materials respond to a price of
# their own, which makes their coefficient identifiable and belongs in the control function.
GROSS = (; output = :y, free = [:l, :m], state = :k, id = :id, time = :year)
grosspanel(; kw...) = simulate_panel(; periods = 10, ρl = 0.5, βl = 0.3, βk = 0.2, βm = 0.5, σm = 0.3, kw...)

@testset "gross output: a proxy that is also an input" begin
    truth = [0.3, 0.5, 0.2]                                     # labour, materials, capital
    data = grosspanel(firms = 2000, seed = 51)
    shock = data.y .- (1.0 .+ 0.3 .* data.l .+ 0.5 .* data.m .+ 0.2 .* data.k .+ data.omega)
    @test std(shock) ≈ 0.1 rtol = 0.05                          # materials are in output, with coefficient βm
    m = prodest(data, ACF(); GROSS..., proxy = [:m, :pm])
    b = coef(m)
    @test coefnames(m) == ["l", "m", "k"] && m.proxy == [:m, :pm] && m.free == [:l, :m]
    @test all(abs.(b .- truth) .< 4 .* stderror(m)) && isapprox(b, truth; atol = 0.08)
    @test residuals(m) ≈ data.y .- b[1] .* data.l .- b[2] .* data.m .- b[3] .* data.k
    @test cor(Float64.(productivity(m)), data.omega) > 0.9
    @test returns_to_scale(m).estimate ≈ sum(b)
    chosen = only(r for r in moment_roots(m) if r.selected)
    @test chosen.coef == b && all(>=(0), chosen.response)
    # Another root makes "productivity" the price of materials: their coefficient rises by the
    # inverse of their response to productivity (1/1.2), capital's falls, and materials fall
    # when this productivity rises.
    priced = [r for r in moment_roots(m) if r.response[2] < 0]
    @test !isempty(priced) && isapprox(priced[1].coef, [0.3, 0.5 + 1 / 1.2, 0.2 - 0.8 / 1.2]; atol = 0.08)

    # OLS puts capital's coefficient below zero here, and in some panels no multiple of it leads
    # to the root; the search then starts again from the roots it has (see `nearroots`). In each
    # of these panels the estimate is the root near the truth.
    for seed in 1:12
        panel = grosspanel(firms = 1000, seed = seed)
        fit = prodest(panel, ACF(); GROSS..., proxy = [:m, :pm])
        @test norm(coef(fit) .- truth) < 0.2 && all(>=(0), only(r for r in moment_roots(fit) if r.selected).response)
    end

    # Materials enter the polynomial of the first step once, whether or not they are the proxy.
    spec = PE.Spec(ACF())
    build(proxy) = PE.Problem(spec, Tables.columns(data), :y, [:l, :m], [:k], proxy, :id, :year, nothing, Symbol[])
    @test build([:m, :pm]).npoly == 34 && build([:m]).npoly == 19 && build([:i]).npoly == 34
    @test build([:m, :pm]).M ≈ build([:pm]).M
    # Investment reveals productivity whatever the price of materials, and gives the same estimate.
    @test coef(prodest(data, ACF(); GROSS..., proxy = :i)) ≈ b atol = 0.02

    # With the price left out of the control function, materials stand for productivity and the
    # price together, and labour takes up what they leave: its coefficient doubles.
    hidden = prodest(data, ACF(); GROSS..., proxy = :m)
    @test coef(hidden)[1] > 0.45 && coef(hidden)[3] < 0.05
    # Without a price shock materials are a function of capital and productivity, and a whole set
    # of coefficients solves the moment conditions: materials can take up productivity in any
    # proportion. Where the search stops is arbitrary; here materials have taken all of it, and
    # what is left as "productivity" has nothing to do with the true one.
    flat = grosspanel(firms = 2000, seed = 51, σm = 0.0)
    @test all(iszero, flat.pm) && flat.l == data.l && flat.k == data.k
    mf = prodest(flat, ACF(); GROSS..., proxy = :m)
    @test coef(mf)[2] > 1 && coef(mf)[3] < 0 && abs(cor(Float64.(productivity(mf)), flat.omega)) < 0.3

    # A translog form in the three inputs: nine coefficients, and elasticities near the truth on average.
    mt = prodest(data, ACF(translog = true); GROSS..., proxy = [:m, :pm])
    @test coefnames(mt) == ["l", "m", "k", "l^2", "l*m", "l*k", "m^2", "m*k", "k^2"]
    @test [mean(elasticity(mt, v)) for v in (:l, :m, :k)] ≈ truth atol = 0.08

    # The bootstrap and the analytic standard errors agree.
    small = grosspanel(firms = 600, periods = 8, seed = 54)
    ms = prodest(small, ACF(); GROSS..., proxy = [:m, :pm])
    mb = prodest(small, ACF(start = coef(ms)); GROSS..., proxy = [:m, :pm], vce = Bootstrap(reps = 200, seed = 2))
    @test coef(mb) ≈ coef(ms) rtol = 1e-7
    @test mb.failed == 0 && isapprox(stderror(mb), stderror(ms); rtol = 0.4)

    # Only ACF gives a proxy a coefficient, and only a proxy may be named twice.
    @test_throws ArgumentError prodest(data, LP(); GROSS..., proxy = :m)
    @test_throws ArgumentError prodest(data, OP(); GROSS..., free = [:l, :i], proxy = :i)
    @test_throws ArgumentError prodest(data, ACF(); GROSS..., proxy = [:m, :m])
    @test_throws ArgumentError prodest(data, ACF(); GROSS..., state = [:k, :m], proxy = :m)
    @test_throws ArgumentError prodest(data, ACF(:prodest; translog = true); GROSS..., proxy = :m)

    # The columns that gross output adds leave the others as they were.
    plain = simulate_panel(firms = 300, periods = 6, seed = 55)
    gross = simulate_panel(firms = 300, periods = 6, seed = 55, βm = 0.5, σm = 0.3, markdown = 1.3, σψ = 0.2)
    @test (gross.id, gross.l, gross.k, gross.omega, gross.markup) == (plain.id, plain.l, plain.k, plain.omega, plain.markup)
    @test isequal(gross.i, plain.i) && gross.m == plain.m .- gross.pm
    @test gross.y ≈ plain.y .+ 0.5 .* gross.m
    @test all(iszero, plain.pm) && all(iszero, plain.mshare) && all(==(1), plain.markdown)
    @test gross.share ≈ plain.share ./ gross.markdown
    @test std(log.(gross.markdown)) ≈ 0.2 rtol = 0.2
    @test_throws ArgumentError simulate_panel(markdown = 0.0)
    @test_throws ArgumentError simulate_panel(leontief = 1.0)
    @test_throws ArgumentError simulate_panel(leontief = 0.4, βm = 0.5)
end

@testset "Stata's prodest, acfest and markupest: gross output" begin
    ref(spec, names) = [STATA_GO[(spec, "b", n)] for n in names]
    go = (; output = :q, free = [:lg, :mg], state = :k, proxy = :mg, id = :id, time = :year)
    names = ("lg", "mg", "k")
    build(method, free = [:lg, :mg], proxy = [:mg]) =
        PE.Problem(PE.Spec(method), Tables.columns(PANEL), :q, free, [:k], proxy, :id, :year, nothing, Symbol[])
    function fit(pb)
        f = PE.Fit(pb)
        @test PE.estimate!(f, pb, nothing, nothing) === PE.estimated
        return f
    end

    # prodest's criterion at the two solutions it reports, against ours at the same points. Stata
    # computes it twice. Fitted by a QR decomposition, the cubic in lagged productivity gives our
    # number. prodest's own arithmetic inverts the cross-product of the raw powers of productivity,
    # which are nearly collinear, and is right to three or four digits.
    pb = build(ACF(:prodest))
    mk = fit(pb).markov
    n = length(pb.y2)
    @test n == STATA_GO[("prodest", "crit", "N")]
    neldermead, newton = ref("prodest_nm", names), ref("prodest", names)
    for (spec, b) in (("prodest_nm", neldermead), ("prodest", newton))
        @test PE.evaluate!(mk, b) / n ≈ STATA_GO[(spec, "critqr", "value")] rtol = 1e-9
        @test PE.evaluate!(mk, b) / n ≈ STATA_GO[(spec, "crit", "value")] rtol = 1e-3
        @test STATA_GO[(spec, "critqr", "value")] > 1e-7        # neither solves the moment conditions
    end
    @test neldermead ≈ pb.start atol = 0.02                     # Nelder-Mead stays near OLS
    # In this panel materials respond to a price that this specification leaves out. The only root
    # is near OLS as well, and at it both inputs fall when productivity rises.
    m = prodest(PANEL, ACF(:prodest); go...)
    @test coefnames(m) == ["lg", "mg", "k"] && isapprox(coef(m), pb.start; atol = 0.02)
    @test PE.evaluate!(mk, coef(m)) / n < 1e-20 && all(<(0), only(moment_roots(m)).response)

    # The price as a second proxy, to which prodest gives a coefficient. Newton-Raphson ends close
    # to a root that the search reaches from its solution, and reports by default.
    priced = (; go..., free = [:lg, :mg, :pm], proxy = [:mg, :pm])
    theirs = ref("prodest_price", ("lg", "mg", "pm", "k"))
    ms = prodest(PANEL, ACF(:prodest; start = theirs); priced...)
    @test isapprox(coef(ms), theirs; atol = 0.01) && length(moment_roots(ms)) == 1
    @test coef(prodest(PANEL, ACF(:prodest); priced...)) ≈ coef(ms) rtol = 1e-7

    # acfest stops near a minimum of its criterion that is not a root. The search from its
    # solution finds that minimum, says so, and ends lower.
    for (spec, method) in (("acfest", ACF(:acfest)), ("acfest_second", ACF(:acfest; degree = 2)))
        theirs = ref(spec, names)
        ms = @test_logs (:warn, r"no root") prodest(PANEL, ACF(:acfest; degree = method.degree, start = theirs); go...)
        @test isapprox(coef(ms), theirs; atol = 0.03) && isempty(moment_roots(ms))
        mka = fit(build(method)).markov
        @test 0 < PE.evaluate!(mka, coef(ms)) < PE.evaluate!(mka, theirs)
        @test maximum(abs, mka.g) < 1e-8 * mka.scale            # a stationary point of the criterion
    end

    # markupest: for gross output it divides the cost of the input by value added, output less
    # materials. Its markups at the coefficients it reports, from materials and from labour.
    rows, header = readdlm(joinpath(FIXTURES, "stata_go_rows.csv"), ','; header = true)
    column(name) = rows[:, findfirst(==(name), vec(header))]
    sample = Int.(column("row"))
    valueadded = exp.(PANEL.q) .- exp.(PANEL.mg)
    at(model, b) = (copy = deepcopy(model); copy.coef .= b; copy)
    for (spec, input, corrected) in (("markupest", :mg, true), ("markupest_raw", :mg, false), ("markupest_l", :lg, true))
        @test ref(spec, names) == neldermead                    # the same search from the same start
        share = exp.(getproperty(PANEL, input)) ./ valueadded
        μ = markups(at(m, neldermead), share; input, corrected)
        column_name = spec == "markupest" ? "mu_m" : spec == "markupest_raw" ? "mu_m_raw" : "mu_l"
        @test !any(ismissing, μ[sample])
        @test μ[sample] ≈ column(column_name) rtol = 1e-9
    end
end

@testset "markups: materials, standard errors and markdowns" begin
    # Gross output: materials' share gives the markup, and so does labour's when the wage is given.
    data = grosspanel(firms = 2000, seed = 51)
    m = prodest(data, ACF(); GROSS..., proxy = [:m, :pm])
    b, V = coef(m), vcov(m)
    ε = residuals(m) .- productivity(m)
    μ = markups(m, data.mshare; input = :m)
    @test μ ≈ b[2] ./ (data.mshare .* exp.(ε))
    @test median(μ ./ data.markup) ≈ b[2] / 0.5 rtol = 0.01
    @test cor(Float64.(μ), data.markup) > 0.99
    @test median(markups(m, data.share; input = :l) ./ data.markup) ≈ b[1] / 0.3 rtol = 0.01
    @test_throws ArgumentError markups(m, data.mshare)          # two free inputs: which one?
    @test_throws ArgumentError markups(m, data.mshare; input = :k)

    # Standard errors carry the coefficient's sampling error into each markup.
    r = markups(m, data.mshare; input = :m, stderror = true)
    @test r.estimate == μ && r.stderror ≈ μ .* (sqrt(V[2, 2]) / b[2])
    e = elasticity(m, :k; stderror = true)
    @test all(==(b[3]), e.estimate) && all(≈(sqrt(V[3, 3])), e.stderror)
    share = Vector{Union{Missing,Float64}}(data.mshare)
    share[1], share[2] = missing, 0.0
    r = markups(m, share; input = :m, stderror = true)
    @test all(ismissing, r.estimate[1:2]) && all(ismissing, r.stderror[1:2]) && !any(ismissing, r.stderror[3:end])
    # Under a translog form the error differs by row: the gradient of the elasticity is [1, 2l, k].
    curved = simulate_panel(firms = 1500, periods = 10, seed = 42, ρl = 0.3, βll = -0.03, βlk = 0.05, βkk = -0.02)
    mt = prodest(curved, ACF(translog = true); VARS..., proxy = :m, state = :k)
    et = elasticity(mt, :l; stderror = true)
    g(i) = [1, 0, 2curved.l[i], curved.k[i], 0]
    @test et.estimate == elasticity(mt, :l)
    @test et.stderror[1:50] ≈ [sqrt(g(i)' * vcov(mt) * g(i)) for i in 1:50]
    rt = markups(mt, curved.share; stderror = true)
    @test rt.stderror ≈ rt.estimate ./ et.estimate .* et.stderror

    # Value added from a technology that needs materials in fixed proportion. Labour's share alone
    # leaves the cost of materials out of marginal cost and doubles the markup; with their share
    # the formula recovers it.
    fixed = simulate_panel(firms = 2000, periods = 10, seed = 52, ρl = 0.3, leontief = 0.5)
    va = prodest(fixed, ACF(); VARS..., proxy = :m, state = :k)
    θ = coef(va)[1]
    εv = residuals(va) .- productivity(va)
    μv = markups(va, fixed.share; materials = fixed.mshare)
    @test μv ≈ 1 ./ (fixed.share .* exp.(εv) ./ θ .+ fixed.mshare .* exp.(εv))
    @test median(μv ./ fixed.markup) ≈ 1 atol = 0.04
    @test cor(Float64.(μv), fixed.markup) > 0.99
    naive = markups(va, fixed.share)
    @test 1.7 < median(naive ./ fixed.markup) < 2.3 && all(naive .> μv)
    @test markups(va, fixed.share; materials = fixed.mshare, corrected = false) ≈ 1 ./ (fixed.share ./ θ .+ fixed.mshare)
    @test markups(va, fixed.share; materials = zeros(length(fixed.share))) ≈ naive      # no materials, no change
    # Its standard error is the derivative of the markup in the elasticity times the coefficient's.
    rv = markups(va, fixed.share; materials = fixed.mshare, stderror = true)
    h = 1e-6
    shifted = deepcopy(va); shifted.coef[1] += h
    dμ = (markups(shifted, fixed.share; materials = fixed.mshare) .- μv) ./ h
    @test rv.stderror ≈ dμ .* stderror(va)[1] rtol = 1e-4
    gone = Vector{Union{Missing,Float64}}(fixed.mshare)
    gone[1], gone[2] = missing, -0.1
    @test all(ismissing, markups(va, fixed.share; materials = gone)[1:2]) && markups(va, fixed.share; materials = gone)[3:end] == μv[3:end]
    @test_throws DimensionMismatch markups(va, fixed.share; materials = fixed.mshare[1:5])

    # Markdowns: firms that pay less than labour's marginal revenue product.
    power = grosspanel(firms = 2000, seed = 53, markdown = 1.4, σψ = 0.2)
    mp = prodest(power, ACF(); GROSS..., proxy = [:m, :pm])
    bp, Vp = coef(mp), vcov(mp)
    ν = markdowns(mp, power.share, power.mshare; input = :l, flexible = :m)
    @test ν ≈ (bp[1] ./ power.share) ./ (bp[2] ./ power.mshare)
    @test ν ≈ markups(mp, power.share; input = :l) ./ markups(mp, power.mshare; input = :m)     # the shock to output cancels
    @test ν ./ power.markdown ≈ fill((bp[1] / 0.3) / (bp[2] / 0.5), length(ν))
    @test median(ν) ≈ 1.4 rtol = 0.2
    # Labour's share alone confounds the two: it gives the markup times the markdown.
    @test median(markups(mp, power.share; input = :l) ./ (power.markup .* power.markdown)) ≈ bp[1] / 0.3 rtol = 0.01
    rν = markdowns(mp, power.share, power.mshare; input = :l, flexible = :m, stderror = true)
    relative = sqrt(Vp[1, 1] / bp[1]^2 + Vp[2, 2] / bp[2]^2 - 2Vp[1, 2] / (bp[1] * bp[2]))
    @test rν.estimate == ν && rν.stderror ≈ ν .* relative
    @test markdowns(mp, 2 .* power.share, 2 .* power.mshare; input = :l, flexible = :m) ≈ ν     # only the ratio enters
    @test_throws ArgumentError markdowns(mp, power.share, power.mshare; input = :l, flexible = :l)
    @test_throws ArgumentError markdowns(mp, power.share, power.mshare; input = :k, flexible = :m)
    @test_throws DimensionMismatch markdowns(mp, power.share, power.mshare[1:3]; input = :l, flexible = :m)
end

# Firms drawn with replacement, each draw a firm of its own, and the rows drawn.
function resample(data, rng)
    G = maximum(data.id)
    byfirm = [Int[] for _ in 1:G]
    for (r, f) in enumerate(data.id)
        push!(byfirm[f], r)
    end
    rows, ids = Int[], Int[]
    for g in 1:G
        f = rand(rng, 1:G)
        append!(rows, byfirm[f])
        append!(ids, fill(g, length(byfirm[f])))
    end
    return merge(map(c -> c[rows], data), (; id = ids)), rows
end

@testset "aggregate markups and the comparison of two inputs" begin
    data = grosspanel(firms = 600, periods = 8, seed = 54, markdown = 1.2, σψ = 0.2)
    spec = (; GROSS..., proxy = [:m, :pm])
    m = prodest(data, ACF(); spec...)
    μ = Float64.(markups(m, data.mshare; input = :m))
    sales = exp.(data.y)
    n = length(μ)

    # Each firm's contribution to the coefficients: the analytic variance is their cross-product.
    @test size(m.influence) == (600, 3) && m.influence' * m.influence ≈ vcov(m)
    @test m.firm == data.id
    for model in (prodest(data, LP(); VARS..., proxy = :m, state = :k), prodest(data, OP(); VARS..., state = :k, proxy = :i),
                  prodest(data, ACF(translog = true); VARS..., proxy = :m, state = :k), prodest(data, BB(lag = 2); GROSS...),
                  prodest(data, BB(lag = 2, twostep = true, collapse = true); GROSS...))
        @test model.influence' * model.influence ≈ vcov(model) rtol = 1e-8
    end
    boot = prodest(data, ACF(start = coef(m)); spec..., vce = Bootstrap(reps = 50))
    @test isapprox(boot.influence, m.influence; rtol = 1e-6) && !(vcov(boot) ≈ vcov(m))    # kept beside the bootstrap variance

    # By year, with sales as weights.
    agg = aggregate_markups(m, data.mshare; input = :m, weights = sales, by = data.year)
    @test Tables.istable(agg) && agg.group == 1:8 && agg.rows == fill(600, 8) && agg.firms == fill(600, 8)
    for t in 1:8
        rows = findall(==(t), data.year)
        @test agg.mean[t] ≈ sum(sales[rows] .* μ[rows]) / sum(sales[rows])
        @test agg.harmonic[t] ≈ sum(sales[rows]) / sum(sales[rows] ./ μ[rows])
    end
    @test all(agg.harmonic .< agg.mean) && all(agg.mean_se .> 0) && all(agg.harmonic_se .> 0)
    # Over all rows; without weights the two are the plain means.
    all_ = aggregate_markups(m, data.mshare; input = :m)
    @test !haskey(all_, :group) && all_.rows == [n] && all_.firms == [600]
    @test all_.mean[1] ≈ mean(μ) && all_.harmonic[1] ≈ 1 / mean(1 ./ μ)
    # Rows without a weight or a group are left out: the first firm's rows for years 1, 2 and 3.
    w = Vector{Union{Missing,Float64}}(sales)
    w[1], w[2] = missing, 0.0
    years = Vector{Union{Missing,Int}}(data.year)
    years[3] = missing
    partial = aggregate_markups(m, data.mshare; input = :m, weights = w, by = years)
    @test data.id[1:3] == [1, 1, 1] && data.year[1:3] == [1, 2, 3]
    @test partial.rows == [599, 599, 599, 600, 600, 600, 600, 600] && partial.firms == partial.rows
    @test partial.mean[4:end] ≈ agg.mean[4:end] && partial.mean[1] ≈ sum(sales[r] * μ[r] for r in findall(==(1), data.year)[2:end]) /
                                                                     sum(sales[r] for r in findall(==(1), data.year)[2:end])
    @test_throws DimensionMismatch aggregate_markups(m, data.mshare; input = :m, weights = sales[1:9])
    @test_throws DimensionMismatch aggregate_markups(m, data.mshare; input = :m, by = data.year[1:9])
    # The variance has three parts: the firms drawn, the coefficients, and their covariance.
    Ψ, g = m.influence, [0, all_.mean[1] / coef(m)[2], 0]
    own = [sum(μ[r] - all_.mean[1] for r in findall(==(f), data.id)) / n for f in 1:600]
    c = 600 / 599
    @test all_.mean_se[1]^2 ≈ c * sum(abs2, own) + 2 * sqrt(c) * dot(own, Ψ * g) + g' * vcov(m) * g
    @test all_.mean_se[1] > all_.mean[1] * stderror(m)[2] / coef(m)[2] * 0.999
    # A model with bootstrap standard errors supplies the coefficients' part from them.
    @test aggregate_markups(boot, data.mshare; input = :m).mean_se[1]^2 ≈
          c * sum(abs2, own) + 2 * sqrt(c) * dot(own, Ψ * g) + g' * vcov(boot) * g rtol = 1e-6
    # Blundell and Bond's elasticity serves as well.
    bb = prodest(data, BB(lag = 2); GROSS...)
    ab = aggregate_markups(bb, data.mshare; input = :m, corrected = false)
    @test ab.mean[1] ≈ coef(bb)[2] * mean(1 ./ data.mshare) && ab.mean_se[1] > 0
    # It has no first-step residual to take out of revenue: its markup is θ / share wherever the
    # share is observed, whatever else the row lacks.
    holed = prodest(merge(data, (; k = [r == 5 ? missing : data.k[r] for r in eachindex(data.k)])), BB(lag = 2); GROSS...)
    @test markups(holed, data.mshare; input = :m)[5] ≈ coef(holed)[2] / data.mshare[5]
    @test isequal(markups(holed, data.mshare; input = :m), markups(holed, data.mshare; input = :m, corrected = false))

    # The two inputs' markups: labour's is higher by the markdown, and moves one for one with materials'.
    cmp = compare_markups(m, data.share, data.mshare; inputs = (:l, :m))
    y, x = log.(Float64.(markups(m, data.share; input = :l))), log.(μ)
    @test cmp.rows == n && cmp.firms == 600
    @test cmp.difference.estimate ≈ mean(y .- x)
    @test cmp.difference.estimate ≈ mean(log.(markdowns(m, data.share, data.mshare; input = :l, flexible = :m)))
    @test cmp.slope.estimate ≈ cov(x, y) / var(x) && isapprox(cmp.slope.estimate, 1; atol = 0.15)
    @test cmp.difference.z ≈ cmp.difference.estimate / cmp.difference.stderror
    @test cmp.slope.z ≈ (cmp.slope.estimate - 1) / cmp.slope.stderror && cmp.slope.p ≈ 2 * PE.normccdf(abs(cmp.slope.z))
    # Under Cobb-Douglas the slope's variance is the usual one of a regression, clustered by firm.
    u = (y .- mean(y)) .- cmp.slope.estimate .* (x .- mean(x))
    scores = [sum((x[r] - mean(x)) * u[r] for r in findall(==(f), data.id)) for f in 1:600]
    @test cmp.slope.stderror ≈ sqrt(c * sum(abs2, scores)) / sum(abs2, x .- mean(x))
    # Within years: both logs less their means for the year.
    within(v) = v .- [mean(v[data.year .== t]) for t in data.year]
    cy = compare_markups(m, data.share, data.mshare; inputs = (:l, :m), by = data.year)
    @test cy.slope.estimate ≈ dot(within(x), within(y)) / sum(abs2, within(x))
    @test cy.difference.estimate ≈ cmp.difference.estimate
    # Shares in exact proportion: a slope of one with nothing left over, and no test of it.
    exact = compare_markups(m, data.mshare, 2 .* data.mshare; inputs = (:l, :m))
    @test exact.slope.estimate ≈ 1 && isnan(exact.slope.z) && isnan(exact.slope.p)
    @test_throws ArgumentError compare_markups(m, data.share, data.mshare; inputs = (:l, :l))
    @test_throws ArgumentError compare_markups(m, data.share, data.mshare; inputs = (:l, :k))
    @test_throws ArgumentError compare_markups(m, data.share, data.mshare; inputs = (:l,))

    # The standard errors against a bootstrap over firms that estimates the model again each time.
    rng = Xoshiro(1)
    draws = zeros(300, 4)
    for r in axes(draws, 1)
        d, rows = resample(data, rng)
        fit = prodest(d, ACF(start = coef(m)); spec...)
        a = aggregate_markups(fit, d.mshare; input = :m, weights = sales[rows])
        k = compare_markups(fit, d.share, d.mshare; inputs = (:l, :m))
        draws[r, :] .= (a.mean[1], a.harmonic[1], k.difference.estimate, k.slope.estimate)
    end
    spread(v) = (quantile(v, 0.75) - quantile(v, 0.25)) / 1.349        # the s.d. of a normal with that interquartile range
    weighted = aggregate_markups(m, data.mshare; input = :m, weights = sales)
    analytic = [weighted.mean_se[1], weighted.harmonic_se[1], cmp.difference.stderror, cmp.slope.stderror]
    @test analytic ≈ [spread(draws[:, j]) for j in 1:4] rtol = 0.3
end

@testset "decomposition of the aggregate markup" begin
    # Two periods by hand. Firm A stays and raises its markup and its share, B leaves, C enters.
    d = markup_decomposition([1.2, 1.5, 1.3, 2.0], [1, 3, 2, 2]; id = ["A", "B", "A", "C"], time = [1, 1, 2, 2])
    @test Tables.istable(d) && d.time == [1, 2] && d.aggregate ≈ [1.425, 1.65]
    @test ismissing(d.change[1]) && ismissing(d.within[1]) && ismissing(d.net_entry[1])
    @test d.change[2] ≈ 0.225 && d.within[2] ≈ 0.025 && d.market_share[2] ≈ -0.05625 && d.cross[2] ≈ 0.025
    @test d.net_entry[2] ≈ (2.0 - 1.425) * 0.5 - (1.5 - 1.425) * 0.75
    # The order of the rows does not matter; rows without a markup or a weight drop out.
    shuffled = markup_decomposition([2.0, 1.2, missing, 1.3, 1.5, 9.0], [2, 1, 5, 2, 3, 0]; id = ["C", "A", "D", "A", "B", "E"],
                                    time = [2, 1, 2, 2, 1, 1])
    @test shuffled.aggregate ≈ d.aggregate && shuffled.net_entry[2] ≈ d.net_entry[2]
    @test_throws ArgumentError markup_decomposition([1.0, 2.0], [1, 1]; id = [1, 1], time = [1, 1])
    @test_throws ArgumentError markup_decomposition([missing], [1]; id = [1], time = [1])
    @test_throws DimensionMismatch markup_decomposition([1.0, 2.0], [1]; id = [1, 1], time = [1, 2])

    # A panel with exit: the parts add up to the change in every year.
    data = grosspanel(firms = 800, seed = 56, exit = true)
    m = prodest(data, ACF(); GROSS..., proxy = [:m, :pm])
    μ = markups(m, data.mshare; input = :m)
    sales = exp.(data.y)
    dec = markup_decomposition(μ, sales; id = data.id, time = data.year)
    agg = aggregate_markups(m, data.mshare; input = :m, weights = sales, by = data.year)
    @test dec.time == agg.group && dec.aggregate ≈ agg.mean
    @test dec.change[2:end] ≈ diff(dec.aggregate)
    @test dec.within[2:end] .+ dec.market_share[2:end] .+ dec.cross[2:end] .+ dec.net_entry[2:end] ≈ dec.change[2:end]
    # Firms only leave this panel: net entry is what the exiters took with them.
    last = [maximum(data.year[data.id .== f]) for f in data.id]
    t = 5
    gone = findall(r -> data.year[r] == t - 1 && last[r] == t - 1, eachindex(μ))
    share(rows) = sales[rows] ./ sum(sales[data.year .== t - 1])
    @test !isempty(gone) && dec.net_entry[t] ≈ -sum((μ[gone] .- dec.aggregate[t-1]) .* share(gone))
end

@testset "analytic variance is the derivative of the estimate in firm weights" begin
    cases = ((OP(), [:i], [:k], nothing, Symbol[]),
             (OP(), [:i], [:k, :age], :exit, Symbol[]),
             (OP(link = :logit, markov_degree = 2), [:i], [:k, :age], :exit, [:x]),
             (OP(:opreg), [:i], [:k], :exit, [:x]),
             (OP(attrition = true, degree = 2, markov_degree = 4), [:i], [:k, :age], nothing, Symbol[]),
             (OP(:prodest), [:i], [:k, :age], nothing, Symbol[]),
             (OP(:prodest; attrition = true), [:i], [:k], nothing, [:x]),
             (LP(), [:m], [:k], nothing, Symbol[]),
             (LP(), [:m], [:k, :age], :exit, [:x]),
             (LP(degree = 2, markov_degree = 4, link = :logit), [:m], [:k, :age], :exit, Symbol[]),
             (LP(objective = :nls), [:m], [:k, :age], nothing, Symbol[]),
             (LP(), [:m, :i], [:k], nothing, Symbol[]),
             (ACF(), [:m], [:k], nothing, Symbol[]),
             (ACF(), [:m], [:k, :age], :exit, [:x]),
             (ACF(innovation = :output), [:m], [:k, :age], nothing, [:x]),
             (ACF(:acfest), [:m], [:k], nothing, Symbol[]),
             (ACF(degree = 2, markov_degree = 2, link = :logit), [:i], [:k, :age], :exit, Symbol[]),
             (ACF(translog = true), [:m], [:k], nothing, Symbol[]),
             (ACF(translog = true), [:m], [:k, :age], :exit, [:x]),
             (ACF(translog = true, innovation = :output), [:m], [:k], nothing, [:x]),
             (ACF(:prodest; translog = true), [:m], [:k], nothing, Symbol[]))
    for (spec, proxy, state, exit, controls) in cases
        pb, f = fitted(PANEL, spec; proxy, state, exit, controls)
        Ψ = PE.influence(pb, f)
        scale = vec(maximum(abs, Ψ; dims = 1))
        g = PE.Fit(pb)
        for firm in pb.firms[1:60:end]
            w = ones(pb.panel.nfirms)
            w[firm] = 1 + 1e-3
            PE.estimate!(g, pb, w, nothing); up = PE.coefficients(pb, g)
            w[firm] = 1 - 1e-3
            PE.estimate!(g, pb, w, nothing); down = PE.coefficients(pb, g)
            @test maximum(abs.((up .- down) ./ 2e-3 .- Ψ[firm, :]) ./ scale) < 1e-4
        end
        V, G = PE.clustervcov(pb, f)
        @test V ≈ Ψ'Ψ * (G / (G - 1)) && issymmetric(V) && G == length(pb.firms)
    end
end

# A table in which each firm appears as many times as `counts` says, every copy under its own id.
function duplicated(data, counts)
    copies = reduce(vcat, [fill(r, Int(counts[data.id[r]])) for r in eachindex(data.id)])
    occurrence, seen = zeros(Int, length(copies)), Dict{Int,Int}()
    for r in eachindex(copies)
        occurrence[r] = seen[copies[r]] = get(seen, copies[r], 0) + 1
    end
    return merge(map(v -> v[copies], data), (; id = data.id[copies] .+ 10_000 .* occurrence))
end

@testset "bootstrap" begin
    data = simulate_panel(firms = 150, periods = 7, seed = 8, exit = true, age = true, βa = -0.01, missing_proxy = 0.05)
    spec = OP(degree = 2, markov_degree = 2)
    # A firm drawn twice counts the same as two copies of the firm.
    pb, f = fitted(data, spec; state = [:k, :age], exit = :exit)
    counts = Float64.(rand(Xoshiro(9), 0:3, pb.panel.nfirms))
    g = PE.Fit(pb)
    @test PE.estimate!(g, pb, counts, f) === PE.estimated
    pbs, fs = fitted(duplicated(data, counts), spec; state = [:k, :age], exit = :exit)
    @test PE.coefficients(pb, g) ≈ PE.coefficients(pbs, fs) rtol = 1e-7

    args = (; VARS..., state = [:k, :age], exit = :exit)
    a = prodest(data, spec; args..., vce = Bootstrap(reps = 40, seed = 1))
    b = prodest(data, spec; args..., vce = Bootstrap(reps = 40, seed = 1, threads = false))
    c = prodest(data, spec; args..., vce = Bootstrap(reps = 40, seed = 2))
    @test vcov(a) == vcov(b)                        # the same draws on one thread or many
    @test vcov(a) != vcov(c)
    @test coef(a) == coef(c)
    @test_throws ArgumentError Bootstrap(reps = 1)

    # The same for moment conditions. A replication starts from the estimate and stays at its root.
    data = simulate_panel(firms = 300, periods = 7, seed = 8, ρl = 0.3)
    pb, f = fitted(data, ACF(degree = 2); proxy = [:m])
    counts = Float64.(rand(Xoshiro(9), 0:3, pb.panel.nfirms))
    g = PE.Fit(pb)
    @test PE.estimate!(g, pb, counts, f) === PE.estimated
    weighted = PE.coefficients(pb, g)
    pbs, fs = fitted(duplicated(data, counts), ACF(degree = 2, start = weighted); proxy = [:m])
    @test weighted ≈ PE.coefficients(pbs, fs) rtol = 1e-6
    args = (; VARS..., proxy = :m, state = :k)
    a = prodest(data, ACF(degree = 2); args..., vce = Bootstrap(reps = 100, seed = 1))
    b = prodest(data, ACF(degree = 2); args..., vce = Bootstrap(reps = 100, seed = 1, threads = false))
    @test vcov(a) == vcov(b) && a.failed == 0
    @test stderror(a) ≈ stderror(prodest(data, ACF(degree = 2); args...)) rtol = 0.3

    # The firms drawn are the firms that have weight in some step: counting each of them once is
    # the sample itself, and each of them moves a weight. With `lagfirst` a firm seen in a single
    # period has no row in the first step, and its exit counts in the exit equation all the same.
    data = simulate_panel(firms = 600, periods = 4, seed = 5, exit = true, age = true, βa = -0.01, missing_proxy = 0.05, ρl = 0.5)
    for spec in (ACF(lagfirst = true), ACF(), OP(), OP(:opreg))
        pb = problem(data, spec; state = [:k, :age], proxy = spec isa OP ? [:i] : [:m], exit = :exit)
        g = PE.Fit(pb)
        once = zeros(pb.panel.nfirms)
        once[pb.firms] .= 1.0
        PE.weights!(g, pb, once)
        @test g.w1 == pb.in1 && g.wsel == pb.insel && all(==(1.0), g.markov.sw)
        PE.weights!(g, pb, collect(1.0:pb.panel.nfirms))
        reached = union(pb.firmz[(g.w1 .> 0) .| (g.wsel .> 0)], pb.firm2[g.markov.sw .> 0])
        @test sort(reached) == pb.firms
    end
    pb = problem(data, ACF(lagfirst = true); state = [:k, :age], proxy = [:m], exit = :exit)
    @test length(pb.firms) == 600 && length(unique(pb.firmz[pb.in1 .> 0])) < 600
    args = (; VARS..., proxy = :m, state = [:k, :age], exit = :exit)
    @test prodest(data, ACF(lagfirst = true); args..., vce = Bootstrap(reps = 100, seed = 9)).failed == 0

    # A seed gives the same result whatever the order of the rows.
    order = shuffle(Xoshiro(3), eachindex(data.y))
    shuffled = map(v -> v[order], data)
    a = prodest(data, LP(); args..., vce = Bootstrap(reps = 20, seed = 1))
    b = prodest(shuffled, LP(); args..., vce = Bootstrap(reps = 20, seed = 1))
    @test vcov(a) ≈ vcov(b) rtol = 1e-10
    named = merge(shuffled, (; id = string.("firm", shuffled.id)))
    @test vcov(prodest(named, LP(); args..., vce = Bootstrap(reps = 20, seed = 1))) ≈
          vcov(prodest(map(v -> v[invperm(order)], named), LP(); args..., vce = Bootstrap(reps = 20, seed = 1))) rtol = 1e-10

    # A replication that cannot be fitted says why. One firm with a single pair of rows leaves two
    # instruments with one row between them.
    pb, f = fitted(data, ACF(); proxy = [:m])
    alone = zeros(pb.panel.nfirms)
    alone[findfirst(c -> count(==(c), pb.firm2) == 1, 1:pb.panel.nfirms)] = 1.0
    g = PE.Fit(pb)
    @test PE.estimate!(g, pb, alone, f) === PE.instruments_collinear && g.outcome === PE.instruments_collinear
    @test f.outcome === PE.estimated && PE.Fit(pb).outcome === PE.unestimated
    @test PE.failure(PE.exit_unconverged) isa ErrorException && PE.failure(PE.search_unconverged) isa ErrorException
    @test PE.failure(PE.instruments_collinear) isa ArgumentError
    @test occursin("exit equation", PE.failure(PE.exit_unconverged).msg) && occursin("search", PE.failure(PE.search_unconverged).msg)
end

# The specifications of test/stata/make_fixtures_bb.do: the xtabond2 command each one mirrors has
# gmm(y l k, lag(3 .)) and the robust option unless the name says otherwise.
BB_SPECS = (("sys3", BB(), [:l], [:k]),
                  ("sys3_h2", BB(weights = :separate), [:l], [:k]),
                  ("sys3_h1", BB(weights = :identity), [:l], [:k]),
                  ("sys2", BB(lag = 2), [:l], [:k]),
                  ("sys3_two", BB(twostep = true), [:l], [:k]),
                  ("sys2_two_h2", BB(lag = 2, twostep = true, weights = :separate), [:l], [:k]),
                  ("sys3_collapse", BB(collapse = true), [:l], [:k]),
                  ("sys3_max4", BB(maxlag = 4), [:l], [:k]),
                  ("sys2_max3_collapse_two", BB(lag = 2, maxlag = 3, collapse = true, twostep = true), [:l], [:k]),
                  ("timing", BB(lag = (output = 3, free = 2, state = 1)), [:l], [:k]),
                  ("sys3_lmk", BB(), [:l, :m], [:k]),
                  ("sys3_notime", BB(timeeffects = false), [:l], [:k]))

@testset "Stata's xtabond2" begin
    vars = (; output = :y, id = :id, time = :year)
    for (spec, method, free, state) in BB_SPECS
        ref(kind, name) = STATA_BB[(spec, kind, name)]
        m = prodest(PANEL, method; vars..., free, state)
        u, t = unrestricted(m), diagnostics(m)
        inputs = String.(vcat(free, state))
        n = length(inputs)
        theirs = vcat(inputs, "L." .* inputs, "L.y")
        # The dynamic equation: coefficients, standard errors (Windmeijer's under two steps),
        # rows, firms and instruments.
        @test coefnames(u)[1:2n+1] == vcat(inputs, inputs .* "(t-1)", "y(t-1)")
        @test coef(u)[1:2n+1] ≈ [ref("b", v) for v in theirs] rtol = 1e-7
        @test stderror(u)[1:2n+1] ≈ [ref("se", v) for v in theirs] rtol = 1e-7
        @test (nobs(m), m.nfirms, u.ninstruments) == (ref("e", "N"), ref("e", "N_g"), ref("e", "j"))
        if method.timeeffects       # the two programs leave out different dummies; contrasts are comparable
            at(year) = coef(u)[findfirst(==("year = $year"), coefnames(u))]
            @test at(8) - at(5) ≈ ref("b", "yr8") - ref("b", "yr5") rtol = 1e-6
        end
        # Its specification tests.
        @test t.sargan.statistic ≈ ref("e", "sargan") rtol = 1e-8
        @test t.hansen.statistic ≈ ref("e", "hansen") rtol = 1e-8
        @test t.sargan.df == t.hansen.df == ref("e", "hansen_df") == u.ninstruments - length(coef(u))
        @test t.m1.statistic ≈ ref("e", "ar1") rtol = 1e-7
        @test t.m2.statistic ≈ ref("e", "ar2") rtol = 1e-6
        if spec != "timing"
            @test t.levels.statistic ≈ ref("levels", "difference") rtol = 1e-7
            @test t.levels.df == ref("levels", "df")
        end
        # Minimum distance, against Mata's optimiser run from eight starting values.
        @test coefnames(m) == vcat(inputs, "ρ")
        @test coef(m) ≈ vcat([ref("md", v) for v in inputs], ref("md", "rho")) atol = 1e-6
        @test stderror(m) ≈ vcat([ref("mdse", v) for v in inputs], ref("mdse", "rho")) rtol = 1e-6
        @test t.common_factor.statistic ≈ ref("md", "Q") rtol = 1e-8
        @test t.common_factor.df == n && m.criterion == t.common_factor.statistic
    end
    # The minimum-distance criterion can have two minima. A single search from the unrestricted
    # estimates, the usual practice, stops at the higher one in four of the twelve specifications.
    stalled = [spec for (spec, _) in BB_SPECS if STATA_BB[(spec, "md1", "Q")] > STATA_BB[(spec, "md", "Q")] + 1]
    @test stalled == ["sys3_h2", "sys3_h1", "timing", "sys3_notime"]

    # With a gmm() option for each variable, xtabond2 counts one instrument of the differenced
    # equations among those of the levels equations. Moving one column reproduces its test.
    sys = PE.System(BB(lag = (output = 3, free = 2, state = 1)), Tables.columns(PANEL), :y, [:l], [:k], :id, :year)
    ours = PE.fitsystem(sys, nothing; tests = true).levels
    @test ours.df == count(sys.levelgmm) == 21 && STATA_BB[("timing", "levels", "df")] == 22
    reproduced = 0
    for c in findall(.!sys.levelgmm)
        sys.levelgmm[c] = true
        moved = PE.fitsystem(sys, nothing; tests = true).levels
        sys.levelgmm[c] = false
        reproduced += moved.df == 22 && isapprox(moved.statistic, STATA_BB[("timing", "levels", "difference")]; rtol = 1e-7)
    end
    @test reproduced == 1
end

@testset "Blundell–Bond: minimum distance" begin
    rng = Xoshiro(51)
    for n in 1:3
        g(θ) = vcat(θ[1:n], -θ[n+1] .* θ[1:n], θ[n+1])
        truth = vcat(0.2 .+ 0.6 .* rand(rng, n), 0.6)
        A = randn(rng, 2n + 1, 2n + 1)
        Ω = (A'A + I) ./ 500
        # Coefficients that satisfy the restrictions come back as they are.
        θ, V, Q, converged = PE.mindistance(g(truth), Ω, n)
        @test converged && θ ≈ truth && abs(Q) < 1e-18
        # Others give a stationary point of the criterion, with the variance (G'Ω⁻¹G)⁻¹.
        π = g(truth) .+ 0.05 .* randn(rng, 2n + 1)
        θ, V, Q, converged = @inferred PE.mindistance(π, Ω, n)     # the types of the result are known to the compiler
        distance(t) = (d = π .- g(t); dot(d, Ω \ d))
        @test converged && Q ≈ distance(θ)
        @test maximum(abs, ForwardDiff.gradient(distance, θ)) < 1e-7 * (1 + Q)
        G = ForwardDiff.jacobian(g, θ)
        @test V ≈ inv(G' * (Ω \ G)) && issymmetric(V)
        # No point on a grid of ρ, with the best β for each, is lower.
        profile = map(range(-1.5, 1.5; length = 301)) do ρ
            B = vcat(Matrix(1.0I, n, n), -ρ .* Matrix(1.0I, n, n), zeros(1, n))
            target = π .- vcat(zeros(2n), ρ)
            distance(vcat((B' * (Ω \ B)) \ (B' * (Ω \ target)), ρ))
        end
        @test minimum(profile) >= Q * (1 - 1e-10)
    end
    # Two minima: the estimate is the lower one, which a search from the coefficient on lagged
    # output does not reach.
    π = [STATA_BB[("sys3_h1", "pi", string(i))] for i in 1:5]
    Ω = [STATA_BB[("sys3_h1", "Omega", "$(i)_$(j)")] for i in 1:5, j in 1:5]
    θ, _, Q, _ = PE.mindistance(π, Ω, 2)
    @test Q ≈ STATA_BB[("sys3_h1", "md", "Q")] rtol = 1e-8
    @test Q < STATA_BB[("sys3_h1", "md1", "Q")] - 20 && abs(θ[3] - STATA_BB[("sys3_h1", "md1", "rho")]) > 1
    # A singular variance has no inverse to weight by.
    @test !PE.mindistance(π, zeros(5, 5), 2)[4]
end

# A panel on which Blundell and Bond's assumptions hold and the proxy-variable estimators' do
# not: a firm effect in productivity, labour that adjusts slowly, shocks to labour and investment.
dynamicpanel(; kw...) = simulate_panel(; periods = 10, σα = 0.3, adjust = 0.5, ρl = 0.7, σl = 0.5, σi = 0.5, kw...)
TIMING = (output = 3, free = 2, state = 1)

@testset "Blundell–Bond: weights and the bootstrap" begin
    data = dynamicpanel(firms = 300, periods = 8, seed = 61)
    vars = (; output = :y, free = :l, state = :k, id = :id, time = :year)
    cols(d) = Tables.columns(d)
    # A firm drawn twice counts the same as two copies of the firm, in both steps.
    for method in (BB(), BB(twostep = true, collapse = true), BB(lag = 2, weights = :separate, timeeffects = false),
                   BB(lag = TIMING, weights = :identity, twostep = true))
        sys = PE.System(method, cols(data), :y, [:l], [:k], :id, :year)
        counts = Float64.(rand(Xoshiro(9), 0:3, sys.panel.nfirms))
        weighted = PE.fitsystem(sys, counts)
        copies = PE.System(method, cols(duplicated(data, counts)), :y, [:l], [:k], :id, :year)
        copied = PE.fitsystem(copies, nothing)
        @test weighted.b ≈ copied.b rtol = 1e-8
        @test weighted.V ≈ copied.V rtol = 1e-7
        out = zeros(3)
        @test PE.replicate!(out, sys, counts)
        @test out ≈ PE.restrict(copies, copied)[1] rtol = 1e-7
    end
    method = BB(lag = TIMING, collapse = true)
    a = prodest(data, method; vars..., vce = Bootstrap(reps = 100, seed = 1))
    b = prodest(data, method; vars..., vce = Bootstrap(reps = 100, seed = 1, threads = false))
    c = prodest(data, method; vars..., vce = Bootstrap(reps = 100, seed = 2))
    analytic = prodest(data, method; vars...)
    @test vcov(a) == vcov(b) && vcov(a) != vcov(c) && a.failed == 0
    @test coef(a) == coef(analytic) && vcov(unrestricted(a)) == vcov(unrestricted(analytic))
    @test stderror(a) ≈ stderror(analytic) rtol = 0.35
    @test occursin("bootstrap over firms, 100 replications", sprint(show, MIME"text/plain"(), a))
    # A seed gives the same result whatever the order of the rows.
    order = shuffle(Xoshiro(4), eachindex(data.y))
    shuffled = prodest(map(v -> v[order], data), method; vars..., vce = Bootstrap(reps = 100, seed = 1))
    @test vcov(shuffled) ≈ vcov(a) rtol = 1e-10
end

@testset "Blundell–Bond: a firm effect in productivity" begin
    truth = [0.6, 0.3, 0.7]
    vars = (; output = :y, free = :l, state = :k, id = :id, time = :year)
    # With many firms the estimates are close to the truth, whichever instruments are used.
    large = dynamicpanel(firms = 20_000, seed = 71)
    for method in (BB(), BB(collapse = true), BB(lag = TIMING, collapse = true), BB(lag = TIMING, twostep = true))
        m = prodest(large, method; vars...)
        @test coef(m) ≈ truth atol = 0.04
        @test all(abs.(coef(m) .- truth) .< 4 .* stderror(m))
        @test diagnostics(m).common_factor.p > 0.001
    end
    # The proxy-variable estimators take the firm effect for a return to capital, and the shock
    # to investment makes it a poor proxy.
    lp = prodest(large, LP(); vars..., proxy = :m)
    acf = prodest(large, ACF(); vars..., proxy = :m)
    op = prodest(large, OP(); vars..., proxy = :i)
    @test coef(lp)[2] > 0.4 && coef(acf)[2] > 0.38 && coef(op)[1] > 0.7
    # Without the firm effect they are consistent, and far more precise.
    plain = dynamicpanel(firms = 5000, seed = 72, σα = 0.0)
    lp0 = prodest(plain, LP(); vars..., proxy = :m)
    bb0 = prodest(plain, BB(lag = TIMING, collapse = true); vars...)
    @test coef(lp0) ≈ truth[1:2] atol = 0.02
    @test all(stderror(lp0) .< 0.5 .* stderror(bb0)[1:2])

    # In panels of 1,000 firms the instruments are many and weak. One for each lag and period
    # biases labour's coefficient towards least squares; collapsing them, and dating them by
    # the timing of the inputs, removes most of the bias.
    function montecarlo(reps, method)
        est, se = Vector{Float64}[], Vector{Float64}[]
        for r in 1:reps
            m = prodest(dynamicpanel(firms = 1000, seed = 200 + r), method; vars...)
            push!(est, coef(m)); push!(se, stderror(m))
        end
        E, S = reduce(hcat, est), reduce(hcat, se)
        return (; bias = vec(mean(E; dims = 2)) .- truth, sd = vec(std(E; dims = 2)), se = vec(mean(S; dims = 2)),
                  cover = vec(mean(abs.(E .- truth) .<= 1.96 .* S; dims = 2)))
    end
    full = montecarlo(100, BB())
    few = montecarlo(100, BB(lag = TIMING, collapse = true))
    @test full.bias[1] > 0.08 && full.cover[1] < 0.5
    @test all(abs.(few.bias) .< 0.06) && abs(few.bias[1]) < 0.4 * full.bias[1]
    @test all(0.8 .< few.se ./ few.sd .< 1.4) && all(few.cover .>= 0.75)

    # Where each input is a function of capital, productivity and an unpredictable shock, as in
    # the default panel, lagged inputs predict nothing that lagged productivity and capital do
    # not, and the dynamic equation is not identified: more firms do not help.
    static = simulate_panel(firms = 20_000, periods = 10, seed = 73)
    m = prodest(static, BB(); vars...)
    @test abs(coef(m)[1] - 0.6) > 0.2 && diagnostics(m).common_factor.p < 0.01
end

@testset "Blundell–Bond: interface" begin
    data = dynamicpanel(firms = 400, periods = 8, seed = 81)
    vars = (; output = :y, free = :l, state = :k, id = :id, time = :year)
    m = prodest(data, BB(); vars...)
    @test m isa ProductionModel && m.method isa BB && !m.attrition && isempty(m.proxy) && isempty(m.controls)
    @test coefnames(m) == ["l", "k", "ρ"] && responsename(m) == "y"
    @test (nobs(m), m.npairs, m.nfirms) == (400 * 7, 400 * 6, 400)
    @test stderror(m) == sqrt.(diag(vcov(m))) && confint(m)[:, 1] < coef(m) < confint(m)[:, 2]
    @test isempty(moment_roots(m)) && m.markovcoef == [coef(m)[3]]

    # The dynamic equation and its tests.
    u = unrestricted(m)
    @test coefnames(u) == vcat(["l", "k", "l(t-1)", "k(t-1)", "y(t-1)"], ["year = $t" for t in 3:8], "constant")
    @test nobs(u) == nobs(m) && responsename(u) == "y" && size(vcov(u)) == (12, 12)
    @test coeftable(u).rownms == coefnames(u) && size(confint(u)) == (12, 2)
    # Eight periods and instruments dated t-3: for each of y, l and k, 1 + 2 + ... + 5 lagged
    # levels for the differenced equations of periods 4 to 8 and a lagged difference for each
    # of their levels equations; then six period effects and the constant.
    @test u.ninstruments == 3 * (15 + 5) + 7
    @test unrestricted(prodest(data, BB(collapse = true); vars...)).ninstruments == 3 * (5 + 1) + 7
    @test unrestricted(prodest(data, BB(maxlag = 4); vars...)).ninstruments == 3 * (9 + 5) + 7
    @test unrestricted(prodest(data, BB(lag = TIMING); vars...)).ninstruments == (15 + 5) + (21 + 6) + (27 + 7) + 7
    @test unrestricted(prodest(data, BB(timeeffects = false); vars...)).ninstruments == 3 * (15 + 5) + 1
    t = diagnostics(m)
    @test keys(t) == (:common_factor, :m1, :m2, :hansen, :sargan, :levels)
    @test t.hansen.df == t.sargan.df == u.ninstruments - 12 && t.levels.df == 15 && t.common_factor.df == 2
    @test all(0 <= x.p <= 1 for x in t) && t.m1.statistic < -5      # differencing makes the errors a moving average
    # The restricted estimate lies where the unrestricted one puts it, within sampling error.
    b = coef(u)
    @test coef(m)[1] ≈ b[1] atol = 4 * stderror(u)[1]
    @test coef(m)[3] ≈ b[5] atol = 4 * stderror(u)[5]

    # Productivity is output less the inputs' contribution; nothing separates the shock to output from it.
    tfp = data.y .- coef(m)[1] .* data.l .- coef(m)[2] .* data.k
    @test productivity(m) ≈ tfp && residuals(m) ≈ tfp
    rts = returns_to_scale(m)
    @test rts.estimate ≈ coef(m)[1] + coef(m)[2]
    @test rts.stderror ≈ sqrt(vcov(m)[1, 1] + vcov(m)[2, 2] + 2vcov(m)[1, 2])
    @test all(==(coef(m)[2]), elasticity(m, :k))
    @test markups(m, data.share) ≈ coef(m)[1] ./ data.share
    @test markups(m, data.share) == markups(m, data.share; corrected = false)

    text = sprint(show, MIME"text/plain"(), m)
    @test occursin("Blundell–Bond production function", text) && occursin("Common factor restrictions: χ²(2)", text)
    @test occursin("Instruments: 67; levels dated t-3 and earlier", text) && occursin("one-step, analytic", text)
    @test occursin("l = ", sprint(show, m))
    timed = prodest(data, BB(lag = TIMING, collapse = true, twostep = true, maxlag = 5); vars...)
    @test occursin("collapsed; levels dated t-3 to t-5 for output, t-2 to t-5 for free inputs, t-1 to t-5 for states",
                   sprint(show, MIME"text/plain"(), timed))
    @test occursin("t-2 and earlier for free inputs", sprint(show, MIME"text/plain"(), prodest(data, BB(lag = TIMING); vars...)))
    @test occursin("two-step, analytic", sprint(show, MIME"text/plain"(), timed))
    @test occursin("Dynamic equation for y", sprint(show, MIME"text/plain"(), u))

    # Row order, the type of the table and of the identifiers do not matter.
    order = shuffle(Xoshiro(82), eachindex(data.y))
    shuffled = map(v -> v[order], data)
    ms = prodest(Tables.rowtable(shuffled), BB(); vars...)
    @test isapprox(coef(ms), coef(m); rtol = 1e-8) && isapprox(vcov(ms), vcov(m); rtol = 1e-6)
    @test productivity(ms) ≈ productivity(m)[order]
    named = merge(data, (; id = string.("firm", data.id)))
    @test coef(prodest(named, BB(); output = "y", free = "l", state = "k", id = "id", time = "year")) ≈ coef(m) rtol = 1e-8
    # With one lag for all, free inputs and states are treated alike.
    @test coef(prodest(data, BB(); vars..., free = [:l, :k], state = nothing)) ≈ coef(m) rtol = 1e-10
    @test coef(prodest(data, BB(lag = (output = 3, free = 3)); vars...)) == coef(m)

    # A missing value takes out the rows that need it: its own period and the two after, as a
    # level, a lag and a lagged difference. Productivity is missing only where the value is.
    gap = merge(data, (; l = [data.id[r] == 7 && data.year[r] == 4 ? missing : data.l[r] for r in eachindex(data.l)]))
    mg = prodest(gap, BB(); vars...)
    @test nobs(mg) == nobs(m) - 2 && mg.npairs == m.npairs - 3
    @test ismissing.(productivity(mg)) == ismissing.(gap.l)

    @test BB().lag == (3, 3, 3) && BB(lag = 2).lag == (2, 2, 2) && BB(lag = TIMING).lag == (3, 2, 1)
    @test BB().weights === :joint && !BB().collapse && !BB().twostep && BB().timeeffects && BB(maxlag = 5).maxlag == 5
    @test_throws ArgumentError BB(lag = 0)
    @test_throws ArgumentError BB(lag = (output = 1,))
    @test_throws ArgumentError BB(lag = (labour = 2,))
    @test_throws ArgumentError BB(lag = "three")
    @test_throws ArgumentError BB(maxlag = 2)
    @test_throws ArgumentError BB(weights = :h3)
    @test_throws ArgumentError prodest(data, BB(); vars..., proxy = :m)
    @test_throws ArgumentError prodest(data, BB(); vars..., exit = :exit)
    @test_throws ArgumentError prodest(data, BB(); vars..., controls = :age)
    @test_throws ArgumentError prodest(data, BB(); output = :y, id = :id, time = :year)
    @test_throws ArgumentError prodest(data, BB(); vars..., state = :l)
    @test_throws ArgumentError prodest(data, BB(); vars..., free = :nope)
    @test_throws ArgumentError prodest(map(v -> v[data.year .<= 2], data), BB(); vars...)
    # Age rises by one each period: it is collinear with its lag and the constant.
    aged = dynamicpanel(firms = 400, periods = 8, seed = 81, age = true)
    @test_throws ArgumentError prodest(aged, BB(); vars..., state = [:k, :age])
    # The accessors of the dynamic equation belong to this estimator; the others need a proxy.
    lp = prodest(data, LP(); vars..., proxy = :m)
    @test_throws ArgumentError unrestricted(lp)
    @test_throws ArgumentError diagnostics(lp)
    @test_throws ArgumentError prodest(data, LP(); vars...)
    @test_throws ArgumentError simulate_panel(adjust = 1.0)
end

@testset "Monte Carlo: bias and coverage" begin
    function montecarlo(reps, spec, state, exit; kw...)
        truth = Dict("l" => 0.6, "k" => 0.3, "age" => -0.01, "l^2" => -0.03, "l*k" => 0.05, "k^2" => -0.02)
        est, se, names = Vector{Float64}[], Vector{Float64}[], String[]
        for r in 1:reps
            d = simulate_panel(; seed = 100 + r, firms = 500, periods = 8, kw...)
            m = prodest(d, spec; VARS..., proxy = spec isa OP ? :i : :m, state, exit)
            names = coefnames(m)
            push!(est, coef(m)); push!(se, stderror(m))
        end
        E, S = reduce(hcat, est), reduce(hcat, se)
        t = [truth[n] for n in names]
        return (; bias = vec(mean(E; dims = 2)) .- t, sd = vec(std(E; dims = 2)), se = vec(mean(S; dims = 2)),
                  cover = vec(mean(abs.(E .- t) .<= 1.96 .* S; dims = 2)))
    end
    # No exit: one state, then two.
    r = montecarlo(200, OP(), [:k], nothing)
    @test all(abs.(r.bias) .< 3 .* r.sd ./ sqrt(200))
    @test all(0.8 .< r.se ./ r.sd .< 1.2) && all(0.90 .<= r.cover .<= 0.99)
    r = montecarlo(200, OP(), [:k, :age], nothing; age = true, βa = -0.01)
    @test all(abs.(r.bias) .< 3 .* r.sd ./ sqrt(200))
    @test all(0.8 .< r.se ./ r.sd .< 1.2) && all(0.90 .<= r.cover .<= 0.99)
    # Materials as the proxy, with the criterion of Levinsohn and Petrin.
    for (state, kw) in (([:k], (;)), ([:k, :age], (; age = true, βa = -0.01)))
        r = montecarlo(200, LP(), state, nothing; kw...)
        @test all(abs.(r.bias) .< 3 .* r.sd ./ sqrt(200))
        @test all(0.8 .< r.se ./ r.sd .< 1.2) && all(0.90 .<= r.cover .<= 0.99)
    end
    # Ackerberg, Caves and Frazer, with a persistent labour shock.
    r = montecarlo(200, ACF(), [:k], nothing; ρl = 0.3)
    @test all(abs.(r.bias) .< 3 .* r.sd ./ sqrt(200))
    @test all(0.8 .< r.se ./ r.sd .< 1.2) && all(0.90 .<= r.cover .<= 0.99)
    # A translog technology.
    r = montecarlo(200, ACF(translog = true), [:k], nothing; ρl = 0.3, βll = -0.03, βlk = 0.05, βkk = -0.02)
    @test all(abs.(r.bias) .< 3 .* r.sd ./ sqrt(200))
    @test all(0.8 .< r.se ./ r.sd .< 1.2) && all(0.90 .<= r.cover .<= 0.99)
    # Exit that depends on capital: ignoring it biases the capital coefficient downwards;
    # the correction removes the bias.
    r0 = montecarlo(200, OP(attrition = false), [:k, :age], nothing; exit = true, age = true, βa = -0.01)
    @test r0.bias[2] < -5 * r0.sd[2] / sqrt(200)
    r1 = montecarlo(200, OP(), [:k, :age], :exit; exit = true, age = true, βa = -0.01)
    @test all(abs.(r1.bias[2:3]) .< 0.35 .* abs.(r0.bias[2:3])) && all(abs.(r1.bias) .< 0.5 .* r1.sd)
    @test all(0.8 .< r1.se ./ r1.sd .< 1.25) && all(0.90 .<= r1.cover .<= 0.99)
end

@testset "interface" begin
    data = simulate_panel(firms = 200, periods = 8, seed = 11, exit = true, age = true, βa = -0.01, missing_proxy = 0.1)
    args = (; VARS..., state = [:k, :age])
    m = prodest(data, OP(); args..., exit = :exit)
    @test m isa ProductionModel && m.attrition
    @test coefnames(m) == ["l", "k", "age"] && responsename(m) == "y"
    @test stderror(m) == sqrt.(diag(vcov(m))) && size(confint(m)) == (3, 2)
    @test confint(m)[:, 1] < coef(m) < confint(m)[:, 2]
    @test nobs(m) == count(!ismissing, data.i)
    @test coeftable(m).rownms == coefnames(m)
    @test occursin("Olley–Pakes", sprint(show, MIME"text/plain"(), m)) && occursin("l = ", sprint(show, m))
    rts = returns_to_scale(m; inputs = [:l, :k])
    @test rts.estimate ≈ coef(m)[1] + coef(m)[2]
    @test rts.stderror ≈ sqrt(vcov(m)[1, 1] + vcov(m)[2, 2] + 2vcov(m)[1, 2])
    @test returns_to_scale(m).estimate ≈ sum(coef(m))
    @test_throws ArgumentError returns_to_scale(m; inputs = [:nope])

    # Series line up with the input rows.
    ω, r = productivity(m), residuals(m)
    @test length(ω) == length(r) == length(data.y)
    @test ismissing.(ω) == ismissing.(data.i) && !any(ismissing, r)
    @test r ≈ data.y .- coef(m)[1] .* data.l .- coef(m)[2] .* data.k .- coef(m)[3] .* data.age
    @test cor(collect(skipmissing(ω)), data.omega[.!ismissing.(ω)]) > 0.97

    # Row order and the type of the table do not matter.
    order = shuffle(Xoshiro(12), eachindex(data.y))
    shuffled = map(v -> v[order], data)
    ms = prodest(Tables.rowtable(shuffled), OP(); args..., exit = :exit)
    @test isapprox(coef(ms), coef(m); rtol = 1e-9) && isapprox(vcov(ms), vcov(m); rtol = 1e-6)
    @test isequal(productivity(ms), productivity(m)[order]) || collect(skipmissing(productivity(ms))) ≈ collect(skipmissing(productivity(m)[order]))
    # String identifiers and names given as strings.
    named = merge(data, (; id = string.("firm", data.id)))
    @test coef(prodest(named, OP(); output = "y", free = "l", proxy = "i", id = "id", time = "year",
                       state = ["k", "age"], exit = "exit")) ≈ coef(m) rtol = 1e-9

    # Attrition: an exit column turns it on; inferred exit needs no column.
    @test !prodest(data, OP(); args...).attrition
    @test !prodest(data, OP(attrition = false); args..., exit = :exit).attrition
    # No firm in this panel has a gap, so the last row marks exit exactly.
    inferred = prodest(data, OP(attrition = true); args...)
    @test inferred.attrition && inferred.nexit == m.nexit == count(<(8), data.year[.!ismissing.(data.i)])
    @test coef(inferred) ≈ coef(m) rtol = 1e-10
    # Rows with a missing proxy still serve as the later row of a pair, unless restricted.
    @test prodest(data, OP(restrict = true); args...).npairs < prodest(data, OP(); args...).npairs

    # A collinear control is dropped; the other coefficients are unchanged.
    extra = merge(data, (; c1 = Float64.(data.year .== 3), c2 = 2.0 .* (data.year .== 3)))
    one = prodest(extra, OP(); args..., controls = :c1)
    two = prodest(extra, OP(); args..., controls = [:c1, :c2])
    @test coef(two)[1:3] ≈ coef(one)[1:3] rtol = 1e-8

    @test_throws ArgumentError prodest(data, OP(); args..., free = :nope)
    @test_throws ArgumentError prodest(data, OP(); args..., state = :l)
    @test_throws ArgumentError prodest(merge(data, (; k = fill(1.0, length(data.k)))), OP(); args...)
    @test_throws ArgumentError prodest(merge(data, (; exit = fill(2.0, length(data.k)))), OP(); args..., exit = :exit)
    @test_throws ArgumentError prodest(merge(data, (; exit = zeros(length(data.k)))), OP(); args..., exit = :exit)
    @test_throws ArgumentError prodest(merge(data, (; id = string.(data.l))), OP(); args..., free = :id)
    @test_throws ArgumentError OP(degree = 0)
    @test_throws ArgumentError OP(link = :cloglog)
    @test_throws ArgumentError OP(objective = :prodest)
    @test_throws ArgumentError OP(objective = :lp, restrict = false)
    @test_throws ArgumentError OP(:levpet)
    @test_throws ArgumentError LP(:opreg)
    @test OP(:opreg).degree == 2 && OP(:prodest; degree = 5).degree == 5
    @test !OP().restrict && OP(objective = :lp).restrict && OP(:prodest).objective === :lp
    @test LP().objective === :lp && LP().restrict && LP(:levpet) == LP(attrition = false)
    @test LP(:prodest; attrition = true).link === :logit && LP(objective = :nls).restrict == false

    # Levinsohn-Petrin: materials as the proxy.
    lp = prodest(data, LP(); args..., proxy = :m)
    @test lp.method isa LP && lp.proxy == [:m] && nobs(lp) == length(data.y)      # no row lacks materials
    @test occursin("Levinsohn–Petrin", sprint(show, MIME"text/plain"(), lp))
    @test !any(ismissing, productivity(lp)) && cor(Float64.(productivity(lp)), data.omega) > 0.97
    # With several proxies the polynomial is in all of them. Investment, materials and capital
    # are linear in capital, productivity and age here, so two proxies and capital span the same
    # polynomials as one proxy with capital and age: the first step is the same.
    two = prodest(data, LP(); args..., proxy = [:m, :i], state = :k)
    one = prodest(data, LP(); args..., proxy = :i, state = [:k, :age])
    @test two.proxy == [:m, :i] && isapprox(coef(two)[1], coef(one)[1]; rtol = 1e-8)
    # Ackerberg-Caves-Frazer: every coefficient from the last step.
    acf = prodest(data, ACF(); args..., proxy = :m)
    @test acf.method isa ACF && coefnames(acf) == ["l", "k", "age"]
    @test occursin("Ackerberg–Caves–Frazer", sprint(show, MIME"text/plain"(), acf))
    @test residuals(acf) ≈ data.y .- coef(acf)[1] .* data.l .- coef(acf)[2] .* data.k .- coef(acf)[3] .* data.age
    @test cor(Float64.(productivity(acf)), data.omega) > 0.9
    @test ACF().innovation === :productivity && !ACF().lagfirst && isempty(ACF().start)
    @test ACF(:acfest).innovation === :output && ACF(:acfest).lagfirst && ACF(:prodest).link === :logit
    @test ACF(:acfest; degree = 2).degree == 2 && ACF(start = (0.5, 0.3)).start == [0.5, 0.3]
    @test_throws ArgumentError ACF(innovation = :revenue)
    @test_throws ArgumentError ACF(:levpet)
    @test_throws ArgumentError ACF(degree = 0)
    @test_throws ArgumentError prodest(data, LP(); args..., proxy = Symbol[])
    @test_throws ArgumentError prodest(data, LP(); args..., proxy = [:m, :k])
    # A state that the others and the constant reproduce has no coefficient of its own. The
    # criterion is flat along a line, and the search used to stop on it and report a point.
    for (k2, method, proxy) in ((2 .* data.k, OP(), :i), (data.k .+ 6.9, LP(), :m), (2 .* data.k, ACF(), :m), (data.k .+ 6.9, ACF(), :m))
        @test_throws "is a linear combination of the other $(method isa ACF ? "inputs" : "states") and the constant" prodest(
            merge(data, (; k2)), method; args..., proxy, state = [:k, :k2])
    end
    # The square of a dummy is the dummy.
    @test_throws "is a linear combination of the other inputs" prodest(merge(data, (; age = Float64.(data.age .> 8))),
                                                                       ACF(translog = true); args..., proxy = :m)
    # So does an instrument that repeats another: lagged labour as a state beside labour.
    lagged = merge(data, (; llag = [r > 1 && data.id[r-1] == data.id[r] ? data.l[r-1] : missing for r in eachindex(data.l)]))
    @test_throws "is a linear combination of the other instruments" prodest(lagged, ACF(); args..., proxy = :m, state = [:k, :llag])
    # Instruments independent on all pairs can be dependent on the subsample the search explores:
    # an instrument that is zero on every other pair. The subsample is then refused, not searched.
    rng = Xoshiro(5)
    S, Slag = randn(rng, 40, 2), randn(rng, 40, 2)
    Z = hcat(randn(rng, 40), [isodd(r) ? randn(rng) : 0.0 for r in 1:40])
    mk = ProdEst.Markov(ProdEst.MarkovBasis(2, false), S, Slag, Z)
    @test ProdEst.instruments!(mk)
    @test ProdEst.subsample(mk, collect(2:2:40)) === nothing
    @test ProdEst.subsample(mk, collect(1:2:40)) isa ProdEst.Markov
end

end
