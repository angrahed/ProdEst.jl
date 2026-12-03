# Bias of the estimates and coverage of the analytic 95% intervals on simulated panels.
# Run from this directory:  julia --project=.. montecarlo.jl [panels]
# Each design draws `panels` panels (300 by default) of 1,000 firms over ten periods from
# simulate_panel, with true coefficients 0.6 on labour, 0.3 on capital and -0.01 on age, and
# estimates by Olley-Pakes (investment as the proxy), Levinsohn-Petrin or Ackerberg-Caves-Frazer
# (materials). For the last it also counts the panels in which the search found the root where
# productivity is the labour shock, and those in which that root lies closer to OLS than the
# root reported.
# The designs for Blundell-Bond give productivity a firm effect, which the other estimators rule
# out, and give the inputs the persistent variation of their own that it needs: labour closes half
# the gap to its target each period, and labour and investment carry persistent shocks. They also
# report how often the test of the common factor restrictions rejects at 5%.
# The next designs are for markups. The simulated firms charge markups that differ between them,
# and report labour's share of revenue; the designs compare the markups of De Loecker and
# Warzynski, from a Cobb-Douglas and from a translog production function, with the true ones.
# The last designs are for gross output, with true coefficients 0.3 on labour, 0.5 on materials
# and 0.2 on capital. Materials are an input and, in most of them, the proxy; they respond to a
# price of their own, which is or is not in the control function. Each design also reports the
# aggregate markup from materials' share against its value in a panel of 200,000 firms, with the
# coverage of its standard error, and the comparison of the labour and materials markups.
using ProdEst, Printf, Statistics, LinearAlgebra, Logging

const TRUTH = Dict("l" => 0.6, "k" => 0.3, "age" => -0.01, "ρ" => 0.7)
const VARS = (; output = :y, free = :l, id = :id, time = :year)

function design(label, panels, method, state, exit; kw...)
    estimates, errors, names, failed = Vector{Float64}[], Vector{Float64}[], String[], 0
    found, closer, rejected = 0, 0, 0
    for seed in 1:panels
        data = simulate_panel(; seed, firms = 1000, periods = 10, kw...)
        m = try
            method isa BB ? prodest(data, method; VARS..., state) :
                            prodest(data, method; VARS..., proxy = method isa OP ? :i : :m, state, exit)
        catch
            failed += 1
            continue
        end
        names = coefnames(m)
        push!(estimates, coef(m)); push!(errors, stderror(m))
        method isa BB && (rejected += diagnostics(m).common_factor.p < 0.05)
        shock = [r for r in moment_roots(m) if r.response[1] < 0 && r.coef[1] > 1]
        if !isempty(shock)
            found += 1
            X = hcat(ones(length(data.y)), data.l, (getproperty(data, v) for v in state)...)
            ols = (X \ data.y)[2:end]
            closer += minimum(norm(r.coef .- ols) for r in shock) < norm(coef(m) .- ols)
        end
    end
    E, S = reduce(hcat, estimates), reduce(hcat, errors)
    println(label, failed > 0 ? " ($failed panels did not converge)" : "")
    method isa ACF && @printf("  labour-shock root found in %d of %d panels; closer to OLS than the estimate in %d\n", found, panels, closer)
    method isa BB && @printf("  common factor restrictions rejected at 5%% in %d of %d panels\n", rejected, panels - failed)
    for (j, name) in enumerate(names)
        b, s, t = E[j, :], S[j, :], TRUTH[name]
        @printf("  %-4s true %6.3f  mean %7.4f  s.d. %.4f  mean s.e. %.4f  coverage %.3f\n", name, t, mean(b), std(b),
                mean(s), mean(abs.(b .- t) .<= 1.96 .* s))
    end
end

panels = isempty(ARGS) ? 300 : parse(Int, ARGS[1])
aged = (; age = true, βa = -0.01)
design("OP. No exit; capital", panels, OP(), [:k], nothing)
design("OP. No exit; capital and age", panels, OP(), [:k, :age], nothing; aged...)
design("LP. No exit; capital", panels, LP(), [:k], nothing)
design("LP. No exit; capital and age", panels, LP(), [:k, :age], nothing; aged...)
design("ACF. No exit; capital", panels, ACF(), [:k], nothing)
design("ACF. No exit; capital; persistent labour shock", panels, ACF(), [:k], nothing; ρl = 0.3)
design("ACF. No exit; capital and age", panels, ACF(), [:k, :age], nothing; aged...)
design("ACF, moments on output. No exit; capital", panels, ACF(innovation = :output), [:k], nothing)
design("OP. Exit; capital and age; no correction", panels, OP(attrition = false), [:k, :age], nothing; exit = true, aged...)
design("OP. Exit; capital and age; corrected", panels, OP(), [:k, :age], :exit; exit = true, aged...)
design("OP. Exit; capital and age; corrected, Stata's timing", panels, OP(timing = :lagged), [:k, :age], :exit; exit = true, aged...)
design("LP. Exit; capital and age; no correction", panels, LP(attrition = false), [:k, :age], nothing; exit = true, aged...)
design("LP. Exit; capital and age; corrected", panels, LP(), [:k, :age], :exit; exit = true, aged...)
design("ACF. Exit; capital and age; no correction", panels, ACF(attrition = false), [:k, :age], nothing; exit = true, aged...)
design("ACF. Exit; capital and age; corrected", panels, ACF(), [:k, :age], :exit; exit = true, aged...)
design("OP. Exit; capital only; no correction", panels, OP(attrition = false), [:k], nothing; exit = true)
design("OP. Exit; capital only; corrected", panels, OP(), [:k], :exit; exit = true)

# Blundell and Bond: a firm effect in productivity, and inputs with dynamics of their own.
dynamics = (; adjust = 0.5, ρl = 0.7, σl = 0.5, σi = 0.5)
effect = (; dynamics..., σα = 0.3)
timing = (output = 3, free = 2, state = 1)
design("BB. Firm effect; input dynamics", panels, BB(), [:k], nothing; effect...)
design("BB, two steps. Firm effect; input dynamics", panels, BB(twostep = true), [:k], nothing; effect...)
design("BB, collapsed. Firm effect; input dynamics", panels, BB(collapse = true), [:k], nothing; effect...)
design("BB, lags by timing. Firm effect; input dynamics", panels, BB(lag = timing), [:k], nothing; effect...)
design("BB, lags by timing, collapsed. Firm effect; input dynamics", panels, BB(lag = timing, collapse = true), [:k], nothing; effect...)
design("OP. Firm effect; input dynamics", panels, OP(), [:k], nothing; effect...)
design("LP. Firm effect; input dynamics", panels, LP(), [:k], nothing; effect...)
design("ACF. Firm effect; input dynamics", panels, ACF(), [:k], nothing; effect...)
design("BB. Firm effect; input dynamics; 5,000 firms", min(panels, 100), BB(), [:k], nothing; effect..., firms = 5000)
design("BB, lags by timing, collapsed. Firm effect; input dynamics; 5,000 firms", min(panels, 100), BB(lag = timing, collapse = true),
       [:k], nothing; effect..., firms = 5000)
design("BB. Firm effect; input dynamics; one panel of 200,000 firms", 1, BB(), [:k], nothing; effect..., firms = 200_000)
design("BB, lags by timing, collapsed. No firm effect; input dynamics", panels, BB(lag = timing, collapse = true), [:k], nothing; dynamics...)
design("LP. No firm effect; input dynamics", panels, LP(), [:k], nothing; dynamics...)
design("ACF. No firm effect; input dynamics", panels, ACF(), [:k], nothing; dynamics...)
# Olley and Pakes fail on these panels for a second reason: the shock to investment. These designs separate the two.
design("OP. No firm effect; input dynamics", panels, OP(), [:k], nothing; dynamics...)
design("OP. No firm effect; input dynamics without the investment shock", panels, OP(), [:k], nothing; dynamics..., σi = 0.0)
design("OP. Firm effect; input dynamics without the investment shock", panels, OP(), [:k], nothing; effect..., σi = 0.0)
# The default panel: each input is a function of capital, productivity and an unpredictable shock.
design("BB. No firm effect; no input dynamics", panels, BB(), [:k], nothing)
design("BB. No firm effect; no input dynamics; 5,000 firms", min(panels, 100), BB(), [:k], nothing; firms = 5000)

# Markups. `curvature` holds the true coefficients on l², l·k and k².
function markupdesign(label, panels, firms; curvature = (0.0, 0.0, 0.0))
    truth = [0.6, 0.3, curvature...]
    vars = (; VARS..., state = :k, proxy = :m)
    E, S = fill(NaN, 5, panels), fill(NaN, 5, panels)
    several = 0                                     # panels with more than one root that passes the sign rule
    stats = fill(NaN, 7, panels)
    for seed in 1:panels
        data = simulate_panel(; seed, firms, periods = 10, ρl = 0.3, βll = curvature[1], βlk = curvature[2], βkk = curvature[3])
        cd = prodest(data, ACF(); vars...)
        tl = prodest(data, ACF(translog = true); vars...)
        E[:, seed], S[:, seed] = coef(tl), stderror(tl)
        several += count(r -> all(>=(0), r.response), moment_roots(tl)) > 1
        θ = truth[1] .+ 2truth[3] .* data.l .+ truth[4] .* data.k
        μcd, μtl, raw = (Float64.(markups(m, data.share; corrected)) for (m, corrected) in ((cd, true), (tl, true), (cd, false)))
        stats[:, seed] = [cor(μcd, data.markup), cor(μtl, data.markup), cor(raw, data.markup), mean(μcd) / mean(data.markup),
                          mean(μtl) / mean(data.markup), sqrt(mean(abs2, elasticity(tl, :l) .- θ)),
                          sqrt(mean(abs2, coef(cd)[1] .- θ))]
    end
    println(label)
    for (j, name) in enumerate(("l", "k", "l^2", "l*k", "k^2"))
        b, e, t = E[j, :], S[j, :], truth[j]
        @printf("  %-4s true %6.3f  mean %7.4f  s.d. %.4f  mean s.e. %.4f  coverage %.3f\n", name, t, mean(b), std(b),
                mean(e), mean(abs.(b .- t) .<= 1.96 .* e))
    end
    m = vec(mean(stats; dims = 2))
    @printf("  more than one root with labour rising in the innovation: %d of %d panels; largest error in labour's coefficient %.3f\n",
            several, panels, maximum(abs, E[1, :] .- truth[1]))
    @printf("  correlation with the true markup: Cobb-Douglas %.3f, translog %.3f, Cobb-Douglas without the correction %.3f\n", m[1], m[2], m[3])
    @printf("  mean markup over the true mean: Cobb-Douglas %.3f (s.d. %.3f), translog %.3f (s.d. %.3f)\n", m[4], std(stats[4, :]),
            m[5], std(stats[5, :]))
    @printf("  root mean squared error of labour's elasticity: Cobb-Douglas %.4f, translog %.4f\n", m[7], m[6])
end

curved = (-0.03, 0.05, -0.02)
markupdesign("Markups. Cobb-Douglas technology; 1,000 firms", panels, 1000)
markupdesign("Markups. Translog technology; 500 firms", panels, 500; curvature = curved)
markupdesign("Markups. Translog technology; 1,000 firms", panels, 1000; curvature = curved)
markupdesign("Markups. Translog technology; 5,000 firms", min(panels, 100), 5000; curvature = curved)

# Gross output. `proxy` is what the control function holds besides the inputs; `power` the median
# markdown of the wage, with s.d. 0.2 in logs across firms when it is not one.
function grossdesign(label, panels, method, proxy; firms = 1000, power = 1.0, kw...)
    truth = Dict("l" => 0.3, "m" => 0.5, "k" => 0.2, "ρ" => 0.7)
    setup = (; periods = 10, βl = 0.3, βk = 0.2, βm = 0.5, ρl = 0.5, σm = 0.3, markdown = power, σψ = power == 1 ? 0.0 : 0.2, kw...)
    big = simulate_panel(; seed = 0, firms = 200_000, setup...)
    W = exp.(big.y)
    target = [sum(W .* big.markup) / sum(W), sum(W) / sum(W ./ big.markup), log(power), 1.0]
    vars = (; VARS..., free = [:l, :m], state = :k)
    names, estimates, errors, failed, rootless, negative = String[], Vector{Float64}[], Vector{Float64}[], 0, 0, 0
    stats, spread, fit = Vector{Float64}[], Vector{Float64}[], Float64[]
    for seed in 1:panels
        data = simulate_panel(; seed, firms, setup...)
        m = try
            with_logger(NullLogger()) do
                method isa BB ? prodest(data, method; vars...) : prodest(data, method; vars..., proxy)
            end
        catch
            failed += 1
            continue
        end
        if method isa ACF && isempty(moment_roots(m))     # a minimum that is not a root has no standard errors
            rootless += 1
            continue
        end
        # The elasticity of each input at the mean of the inputs, which is its coefficient unless the form is translog.
        scale = [returns_to_scale(m; inputs = v) for v in (:l, :m, :k)]
        names = method isa BB ? ["l", "m", "k", "ρ"] : ["l", "m", "k"]
        push!(estimates, vcat([r.estimate for r in scale], method isa BB ? coef(m)[end] : Float64[]))
        push!(errors, vcat([r.stderror for r in scale], method isa BB ? stderror(m)[end] : Float64[]))
        if any(v -> count(>(0), elasticity(m, v)) < 2, (:l, :m))       # no markup to speak of
            negative += 1
            continue
        end
        a = aggregate_markups(m, data.mshare; input = :m, weights = exp.(data.y))
        c = compare_markups(m, data.share, data.mshare; inputs = (:l, :m))
        push!(stats, [a.mean[1], a.harmonic[1], c.difference.estimate, c.slope.estimate])
        push!(spread, [a.mean_se[1], a.harmonic_se[1], c.difference.stderror, c.slope.stderror])
        push!(fit, cor(Float64.(markups(m, data.mshare; input = :m)), data.markup))
    end
    notes = String[]
    failed > 0 && push!(notes, "$failed panels did not converge")
    rootless > 0 && push!(notes, "$rootless panels without a root, left out")
    negative > 0 && push!(notes, "$negative panels with an elasticity below zero, left out of the markups")
    println(label, isempty(notes) ? "" : " (" * join(notes, "; ") * ")")
    isempty(estimates) && return
    E, S = reduce(hcat, estimates), reduce(hcat, errors)
    for (j, name) in enumerate(names)
        b, e, t = E[j, :], S[j, :], truth[name]
        @printf("  %-4s true %6.3f  mean %7.4f  s.d. %.4f  mean s.e. %.4f  coverage %.3f\n", name, t, mean(b), std(b),
                mean(e), mean(abs.(b .- t) .<= 1.96 .* e))
    end
    isempty(stats) && return
    A, D = reduce(hcat, stats), reduce(hcat, spread)
    for (j, name) in enumerate(("aggregate markup, sales-weighted", "aggregate markup, cost-weighted", "mean log markdown of labour",
                                "slope of labour's markup on materials'"))
        j == 4 && power == 1 && continue            # without markdowns the two markups are proportional: no slope to test
        a, e, t = A[j, :], D[j, :], target[j]
        @printf("  %-38s true %6.3f  mean %7.4f  s.d. %.4f  mean s.e. %.4f  coverage %.3f\n", name, t, mean(a), std(a), mean(e),
                mean(abs.(a .- t) .<= 1.96 .* e))
    end
    @printf("  mean log markdown differs from zero at 5%% in %d of %d panels; correlation of the markup with the true one %.3f\n",
            count(abs.(A[3, :]) .> 1.96 .* D[3, :]), size(A, 2), mean(fit))
end

timed = (output = 3, free = 2, state = 1)
grossdesign("ACF, gross output. Price of materials in the control function", panels, ACF(), [:m, :pm])
grossdesign("ACF, gross output. Investment as the proxy", panels, ACF(), :i)
grossdesign("ACF, gross output. Price of materials left out of the control function", panels, ACF(), :m)
grossdesign("ACF, gross output. No price shock to materials", panels, ACF(), :m; σm = 0.0)
grossdesign("ACF, gross output. Price as persistent as productivity", panels, ACF(), [:m, :pm]; ρm = 0.7)
grossdesign("ACF, gross output. Price in the control function; 5,000 firms", min(panels, 100), ACF(), [:m, :pm]; firms = 5000)
grossdesign("ACF, gross output. Price in the control function; markdown of 1.4", panels, ACF(), [:m, :pm]; power = 1.4)
# A translog form in three inputs has nine coefficients. The rows for l, m and k are then the
# elasticities at the mean of the inputs.
grossdesign("ACF, gross output, translog. Price in the control function", panels, ACF(translog = true), [:m, :pm])
grossdesign("ACF, gross output, translog. Price in the control function; 5,000 firms", min(panels, 100), ACF(translog = true), [:m, :pm];
            firms = 5000)
# Blundell and Bond's estimator has no control function to put the price in.
grossdesign("BB, gross output, lags by timing, collapsed. Firm effect; input dynamics", panels, BB(lag = timed, collapse = true), nothing;
            effect...)

# Value added from a technology that needs materials in fixed proportion: the markup from labour's
# share alone, and with the share of materials beside it.
function fixeddesign(label, panels; part = 0.5)
    setup = (; periods = 10, ρl = 0.3, leontief = part)
    big = simulate_panel(; seed = 0, firms = 200_000, setup...)
    target = mean(big.markup)
    stats = fill(NaN, 5, panels)
    for seed in 1:panels
        data = simulate_panel(; seed, firms = 1000, setup...)
        m = prodest(data, ACF(); VARS..., state = :k, proxy = :m)
        a = aggregate_markups(m, data.share; materials = data.mshare)
        naive = aggregate_markups(m, data.share)
        stats[:, seed] = [a.mean[1], a.mean_se[1], naive.mean[1], cor(Float64.(markups(m, data.share; materials = data.mshare)), data.markup),
                          cor(Float64.(markups(m, data.share)), data.markup)]
    end
    println(label)
    @printf("  mean markup, true %.3f: with materials' share %.4f (s.d. %.4f, mean s.e. %.4f, coverage %.3f); from labour's share alone %.4f\n",
            target, mean(stats[1, :]), std(stats[1, :]), mean(stats[2, :]), mean(abs.(stats[1, :] .- target) .<= 1.96 .* stats[2, :]),
            mean(stats[3, :]))
    @printf("  correlation with the true markup: with materials' share %.3f; from labour's share alone %.3f\n", mean(stats[4, :]),
            mean(stats[5, :]))
end
fixeddesign("Markups. Value added, materials in fixed proportion, half of marginal cost at the median firm", panels)
