# A data-generating process that satisfies the assumptions of Olley and Pakes (1996), of
# Levinsohn and Petrin (2003) and, with a persistent labour shock, of Ackerberg, Caves and Frazer (2015).
# A firm effect in productivity breaks those and satisfies Blundell and Bond (2000), whose estimator
# also needs inputs that adjust slowly or carry persistent shocks of their own. With materials as
# an input the panel is one of gross output.

"""
    simulate_panel(; firms = 1000, periods = 10, seed = 1, βl = 0.6, βk = 0.3, βa = 0.0, β0 = 1.0,
                     βll = 0.0, βlk = 0.0, βkk = 0.0, ρ = 0.7, σξ = 0.2, σα = 0.0, ση = 0.1, σl = 0.3,
                     ρl = 0.0, adjust = 0.0, σi = 0.0, ρi = 0.7, βm = 0.0, σm = 0.0, ρm = 0.9,
                     markup = 1.25, σμ = 0.15, markdown = 1.0, σψ = 0.0, leontief = 0.0, age = false,
                     exit = false, exit_level = -0.45, exit_slope = 0.1, missing_proxy = 0.0, burnin = 20)

A panel of firms with value added `y = β0 + βl·l + βk·k + βa·age + ω + η`, to which `βll`, `βlk`
and `βkk` add the translog terms `βll·l² + βlk·l·k + βkk·k²`. With `βm > 0` materials are an
input too and `y` is gross output, `β0 + βl·l + βk·k + βm·m + ω + η`.

Productivity ω is AR(1) with persistence `ρ` and innovation s.d. `σξ`; `η` is noise with s.d.
`ση`. With `σα > 0` each firm also has a permanent level of productivity α, with that s.d. across
firms, and ω is α plus the AR(1) term. Expected productivity then depends on α as well as on last
period's ω, which the proxy-variable estimators rule out and [`BB`](@ref) allows; the firm's
choices respond to ω as before, and its capital starts at the level its α sustains. Investment and the use of materials are strictly increasing in ω given the state, so either
can serve as the proxy; capital accumulates from investment. Labour responds to ω and k and
carries a shock of its own with s.d. `σl`, such as a firm-specific wage: without variation of this
kind the first step of [`OP`](@ref) and [`LP`](@ref) cannot identify `βl` (Ackerberg, Caves and
Frazer, 2015). The shock has persistence `ρl`. [`ACF`](@ref) needs `ρl > 0`: its instrument for
labour is lagged labour, which predicts labour, given lagged productivity and capital, only
through a persistent shock.

[`BB`](@ref) asks more: every input, lagged a few periods, must predict itself beyond what
productivity and the other inputs predict (Bond and Söderbom, 2005). Two options supply that.
With `adjust > 0` labour moves only part of the way to its target each period, as a firm that
pays to hire and fire would: it is `adjust` times last period's labour plus `1 - adjust` times
the target above. With `σi > 0` investment carries a shock of its own, such as the firm's cost of
funds, with that s.d. and persistence `ρi`. Investment then reflects two unobservables and no
longer reveals productivity, so it fails as the proxy of [`OP`](@ref); materials still serve.

Materials rise with productivity and capital. With `σm > 0` they also fall with a shock of their
own, the price the firm pays for them, which has that s.d. and persistence `ρm`; the `pm` column
holds it. A gross-output function needs this shock. Without it materials are an exact function
of capital and productivity, and no instrument moves them while holding those two fixed, so their
coefficient is not identified (Ackerberg, Caves and Frazer, 2015; Gandhi, Navarro and Rivers,
2020). The price must also be more or less persistent than productivity: with `ρm = ρ` any mix of
the two is a first-order process and passes for productivity. With the shock, materials reveal
productivity only once the price is known: as the proxy they need `pm` beside them,
`proxy = [:m, :pm]`.

With `age = true` age is a state variable: older firms invest less, use less material and exit
less, and age enters output with coefficient `βa`. Otherwise the `age` column is unrelated to
everything else.

With `exit = true` a firm leaves before producing when its new productivity falls below a
threshold that declines in its capital at rate `exit_slope` (and in its age), so small firms
exit more readily; `exit` is 1 in the firm's last period. `missing_proxy` sets that share of
investment observations to missing, at random, as when firms invest nothing.

Each firm charges a markup of price over marginal cost, the `markup` column. Its median is
`markup`; it differs between firms with s.d. `σμ` in logs, and within a firm it is lower when the
labour shock is high, since a firm that charges more sells and hires less. The `share` column is
the wage bill over revenue that such a firm would report, the output elasticity of labour
divided by the markup and by `exp(η)`: the firm hires before it learns η. [`markups`](@ref)
recovers `markup` from `share` and a fitted model. The `mshare` column is spending on materials
over revenue, `βm` divided by the markup and by `exp(η)`, from which a gross-output model
recovers the same markup.

A firm with power over the wage pays less than labour's marginal revenue product. The `markdown`
column is the ratio of the two, with median `markdown` and s.d. `σψ` in logs across firms, and
it divides `share`: labour's share then understates its elasticity by the markup times the
markdown, and [`markdowns`](@ref) recovers the markdown from the two shares.

With `leontief = c` between 0 and 1 output needs materials in fixed proportion, which is the
technology that makes a function of labour and capital alone a production function. `c` is the
part of marginal cost that is materials at the median firm (it differs between firms). `share`
is then `θ·(1 - c)` and `mshare` is `c`, each over the markup and `exp(η)`, so labour's share
alone overstates the markup by `1/(1 - c)`; `markups(m, share; materials = mshare)` allows for
it. `leontief` needs `βm = 0`. None of these columns affects the others.

Returns a column table with `id`, `year`, `y`, `l`, `k`, `age`, `i` (log investment), `m` (log
materials), `exit`, the true `omega`, `share`, `markup`, `pm`, `mshare` and `markdown`.
"""
function simulate_panel(; firms::Int = 1000, periods::Int = 10, seed::Int = 1, βl = 0.6, βk = 0.3, βa = 0.0,
                     β0 = 1.0, βll = 0.0, βlk = 0.0, βkk = 0.0, ρ = 0.7, σξ = 0.2, σα = 0.0, ση = 0.1, σl = 0.3,
                     ρl = 0.0, adjust = 0.0, σi = 0.0, ρi = 0.7, βm = 0.0, σm = 0.0, ρm = 0.9, markup = 1.25,
                     σμ = 0.15, markdown = 1.0, σψ = 0.0, leontief = 0.0, age::Bool = false, exit::Bool = false,
                     exit_level = -0.45, exit_slope = 0.1, missing_proxy = 0.0, burnin::Int = 20)
    age || βa == 0 || throw(ArgumentError("βa needs age = true"))
    markup > 0 || throw(ArgumentError("markup must be positive"))
    markdown > 0 || throw(ArgumentError("markdown must be positive"))
    0 <= adjust < 1 || throw(ArgumentError("adjust must be at least 0 and below 1"))
    0 <= leontief < 1 || throw(ArgumentError("leontief must be at least 0 and below 1"))
    leontief == 0 || βm == 0 || throw(ArgumentError("leontief needs βm = 0: materials are then no substitute for the other inputs"))
    rng = Xoshiro(seed)
    # Markups draw from a generator of their own, so that the other columns do not depend on them.
    rngμ = Xoshiro(seed % UInt64, 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9, 0x94d049bb133111eb)
    rngα = Xoshiro(seed % UInt64, 0xd6e8feb86659fd93, 0xa5a5a5a5a5a5a5a5, 0x2545f4914f6cdd1d)    # as do firm effects
    rngκ = Xoshiro(seed % UInt64, 0x3c6ef372fe94f82b, 0x510e527fade682d1, 0x9b05688c2b3e6c1f)    # and investment shocks
    rngm = Xoshiro(seed % UInt64, 0x7f4a7c159e3779b9, 0x1ce4e5b9bf58476d, 0x133111eb94d049bb)    # the price of materials
    rngψ = Xoshiro(seed % UInt64, 0x6659fd93d6e8feb8, 0x5a5a5a5a5a5a5a5a, 0x4f6cdd1d2545f491)    # markdowns, materials' part of cost
    δ = 0.1
    λ = age ? 0.03 : 0.0                    # effect of a year of age on investment and on the exit threshold
    id, year = Int[], Int[]
    y, l, k, ages, inv, mat, exits, omega, shares, mus, prices, mshares, downs = (Float64[] for _ in 1:13)
    for firm in 1:firms
        premium = σμ * randn(rngμ)          # the firm's markup relative to the median, in logs
        ψ = markdown * exp(σψ * randn(rngψ))                                    # its markdown of the wage
        c = leontief == 0 ? 0.0 : logistic(logit(leontief) + 0.3 * randn(rngψ))  # materials' part of its marginal cost
        pm = σm * randn(rngm)               # the price it pays for materials, in logs, relative to the mean
        α = σα * randn(rngα)                # its permanent productivity
        ω = α + randn(rng) * σξ / sqrt(1 - ρ^2)
        kap = 2α / 0.3 + randn(rng)         # around the level at which investment replaces depreciation
        a = rand(rng, 1:15) - burnin
        ν = 0.0                             # labour shock, drawn from its stationary distribution in period 1
        κ = σi * randn(rngκ)                # investment shock
        lab = 0.0
        for t in (1-burnin):periods
            rate = log(δ) + 2.0 * ω - 0.3 * kap - λ * (a - 10) + κ
            κ = ρi * κ + σi * sqrt(1 - ρi^2) * randn(rngκ)
            ωnext = ρ * ω + (1 - ρ) * α + σξ * randn(rng)
            knext = kap + log(1 - δ + exp(rate))
            leaves = exit && t >= 1 && ωnext < exit_level - exit_slope * knext - λ * (a + 1 - 10)
            if t >= 1
                ν = t == 1 ? σl * randn(rng) : ρl * ν + σl * sqrt(1 - ρl^2) * randn(rng)
                target = 0.5 * kap + 1.5 * ω + ν
                lab = (t == 1 || adjust == 0) ? target : adjust * lab + (1 - adjust) * target
                push!(id, firm); push!(year, t)
                push!(l, lab); push!(k, kap); push!(ages, a); push!(omega, ω)
                η = ση * randn(rng)
                materials = 0.5 + 0.8 * kap + 1.2 * ω - λ * (a - 10) - pm
                push!(y, β0 + βl * lab + βk * kap + βll * lab^2 + βlk * lab * kap + βkk * kap^2 + βm * materials +
                         βa * a + ω + η)
                θ = βl + 2βll * lab + βlk * kap
                θ > 0 || throw(ArgumentError("the translog terms make labour's output elasticity negative for some firms"))
                μ = markup * exp(premium - 0.25ν)
                push!(mus, μ); push!(shares, θ * (1 - c) / (μ * ψ * exp(η)))
                push!(mshares, (leontief == 0 ? βm : c) / (μ * exp(η)))
                push!(inv, rand(rng) < missing_proxy ? NaN : rate + kap)
                push!(mat, materials); push!(prices, pm); push!(downs, ψ)
                push!(exits, leaves ? 1.0 : 0.0)
                pm = ρm * pm + σm * sqrt(1 - ρm^2) * randn(rngm)
            end
            leaves && break
            ω, kap, a = ωnext, knext, a + 1
        end
    end
    return (; id, year, y, l, k, age = ages, i = [isnan(v) ? missing : v for v in inv], m = mat, exit = exits, omega,
            share = shares, markup = mus, pm = prices, mshare = mshares, markdown = downs)
end
