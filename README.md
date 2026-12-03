<p align="center">
  <img src="docs/src/assets/logo.svg" alt="ProdEst.jl logo: three isoquants, with the Julia dots at the cost-minimising input mixes" width="200">
</p>

<h1 align="center">ProdEst.jl</h1>

<p align="center"><em>Production functions, productivity and markups from firm panels, in Julia</em></p>

<p align="center">
  <a href="https://github.com/angrahed/ProdEst.jl/actions/workflows/CI.yml"><img src="https://github.com/angrahed/ProdEst.jl/actions/workflows/CI.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-4063D8.svg" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/julia-1.10%20or%20later-9558B2.svg" alt="Julia 1.10 or later">
</p>

ProdEst.jl estimates production functions from panels of firms by four
methods: the proxy-variable estimators of Olley and Pakes (1996), Levinsohn
and Petrin (2003) and Ackerberg, Caves and Frazer (2015), and the system GMM
estimator of Blundell and Bond (2000). The production function can be one of
value added or, with the third, of gross output. From a fitted model it
computes firm-level productivity, output elasticities and the markups of De
Loecker and Warzynski (2012), and from those markdowns, aggregate markups
with standard errors, and the decomposition of their changes.

Presets reproduce the specification of each Stata command, and the test
suite checks 37 specifications against the output of `opreg`, `levpet`,
`acfest`, `prodest`, `markupest` and `xtabond2`. On the benchmarks below the
proxy-variable estimators run 70 to 450 times faster than the Stata commands
at the same number of bootstrap replications, and 100 to 1,100 times faster
with analytic standard errors; Blundell–Bond runs 12 to 85 times faster than
`xtabond2`. Where a Stata optimiser stops short of a solution, or at the wrong
one, this package reports the solution and the README says where the two part.

Standard errors are analytic by default. They are clustered by firm and come
from the three steps of the estimator stacked into one system, so they cost
less than the estimate itself; the Stata commands bootstrap, and refit the
model once for every replication. A bootstrap over firms is available too. It
reweights the sample, copies no data and uses every thread.

## Contents

- [Installation](#installation) and [quick start](#quick-start)
- [Functions](#functions)
- [The estimators](#the-estimators) and [choosing one](#choosing-an-estimator)
- [Arguments](#arguments)
- [The roots of ACF's moment conditions](#the-roots-of-acfs-moment-conditions)
- [Attrition](#attrition)
- [Gross output](#gross-output)
- [Blundell and Bond](#blundell-and-bond)
- [Standard errors](#standard-errors)
- [Productivity](#productivity)
- [Markups](#markups): [value added](#value-added), [aggregates](#aggregates),
  [markdowns](#markdowns-and-two-inputs-compared) and
  [what revenue data allow](#what-revenue-data-allow)
- [Simulated data](#simulated-data)
- [Reproducing the Stata commands](#reproducing-the-stata-commands)
- [Benchmarks](#benchmarks) and [tests](#tests)
- [Repository layout](#repository-layout), [citing and licence](#citing-and-licence) and [references](#references)

## Installation

The package is not registered. Add it from GitHub:

```julia
pkg> add https://github.com/angrahed/ProdEst.jl
```

or, with a local clone, `pkg> dev path/to/ProdEst.jl`. It needs Julia 1.10 or
later. The tests pass on Julia 1.12. On 1.10 one translog test misses its
tolerance (an error of 0.064 against a limit of 0.06), because 1.10 draws
different random numbers from the same seed.

## Quick start

`table` is any Tables.jl table, such as a `DataFrame` or a `NamedTuple` of
vectors, with one row per firm and period. Output and inputs are in logs.
`simulate_panel` draws a panel that satisfies the assumptions of the three
proxy-variable estimators, here with true coefficients of 0.6 on labour, 0.3 on capital and
−0.01 on age:

```julia
using ProdEst

panel = simulate_panel(firms = 1000, periods = 10, exit = true, age = true, βa = -0.01)
vars = (; output = :y, free = :l, state = [:k, :age], id = :id, time = :year)

op = prodest(panel, OP(); vars..., proxy = :i, exit = :exit)    # investment as the proxy
lp = prodest(panel, LP(); vars..., proxy = :m, exit = :exit)    # materials as the proxy
acf = prodest(panel, ACF(); vars..., proxy = :m, exit = :exit)  # labour's coefficient from the last step
```

```
Levinsohn–Petrin production function
  Output: y                      Rows, first step:   9255
  Proxy:  m                      Rows, last step:    8255
  Firms:  1000                   Attrition:          probit, 8363 rows
  Standard errors: analytic, clustered by firm

──────────────────────────────────────────────────────────────────────
       Estimate  Std. Error       z  Pr(>|z|)   Lower 95%    Upper 95%
──────────────────────────────────────────────────────────────────────
l     0.60428    0.00350526  172.39    <1e-99   0.59741     0.611151
k     0.300155   0.013983     21.47    <1e-99   0.272749    0.327561
age  -0.0100494  0.00240789   -4.17    <1e-04  -0.0147688  -0.00533005
──────────────────────────────────────────────────────────────────────
```

```julia
coef(lp); stderror(lp); vcov(lp); confint(lp); coeftable(lp)
ω = productivity(lp)                       # log productivity, one value per row of the table
returns_to_scale(lp; inputs = [:l, :k])    # sum of the coefficients, with its standard error
moment_roots(acf)                          # every solution of ACF's moment conditions that was found
μ = markups(acf, panel.share)              # price over marginal cost, from labour's share of revenue
```

## Functions

| Function | What it returns |
|---|---|
| `prodest(table, method; output, free, state, proxy, id, time, ...)` | A fitted `ProductionModel` |
| `OP()`, `LP()`, `ACF()`, `BB()` | The estimators of Olley and Pakes, Levinsohn and Petrin, Ackerberg, Caves and Frazer, and Blundell and Bond, with their options |
| `Cluster()`, `Bootstrap(; reps, seed, threads)` | Analytic standard errors clustered by firm, the default, or a bootstrap over firms |
| `coef`, `stderror`, `vcov`, `confint`, `coeftable`, `nobs`, `coefnames` | The usual StatsAPI accessors |
| `productivity(m)` | Log productivity for each row of the table |
| `residuals(m)` | Output less the contribution of the inputs and controls, for each row |
| `elasticity(m, input; stderror)` | The output elasticity of an input, for each row |
| `returns_to_scale(m; inputs)` | The sum of the elasticities and its standard error |
| `moment_roots(m)` | Every root of ACF's moment conditions that the search found |
| `unrestricted(m)`, `diagnostics(m)` | For `BB`, the dynamic equation before the common factor restrictions, and its specification tests |
| `markups(m, share; input, corrected, materials, stderror)` | Price over marginal cost, for each row |
| `markdowns(m, share, flexible_share; input, flexible, stderror)` | An input's marginal revenue product over its price, for each row |
| `aggregate_markups(m, share; weights, by, ...)` | Weighted and harmonic means of the markups, by group, with standard errors |
| `compare_markups(m, share, other_share; inputs, by)` | Two inputs' markups compared, with tests that they agree |
| `markup_decomposition(μ, weights; id, time)` | Each period's change in the aggregate markup, split into within, reallocation and net entry |
| `simulate_panel(; ...)` | A simulated panel with known coefficients, markups and markdowns |

Each has a docstring; `?markups` at the REPL prints it.

## The estimators

Value added is `y = β₀ + βₗ·l + βₖ·k + ω + η` in logs, where the firm knows
its productivity `ω` when it hires labour `l`, and its capital `k` was fixed a
period earlier. A proxy that rises with productivity given capital reveals
`ω`: investment for Olley and Pakes, `OP`, and an intermediate input such as
materials or electricity for Levinsohn and Petrin, `LP`. Estimation takes
three steps:

1. Regress output on the free inputs, any controls and a polynomial in the
   proxy and the state variables, over rows where the proxy is observed. This
   gives the coefficients on the free inputs and the fitted control function φ̂.
2. Optionally, fit a probit of exit on a polynomial in the same variables,
   which gives each firm's propensity to exit, P̂.
3. Choose the state coefficients so that a polynomial in lagged productivity,
   φ̂ − βₖ·k, and in P̂ explains what the states leave unexplained.

Productivity is then ω̂ = φ̂ − β̂ₖ·k.

The two estimators differ in the proxy and, by default, in the criterion of
the last step. `OP` runs non-linear least squares of output, net of the free
inputs, on the states and the polynomial. `LP` follows its authors: the
polynomial is fitted to current productivity, and the state coefficients
minimise the squared difference between net output and that fit. Either
criterion can be used with either proxy (`objective = :nls` or `:lp`). Firms
that invest nothing drop out of `OP`, which is the reason to prefer `LP` when
many do.

Both take labour's coefficient from the first step, and so need labour to vary
independently of the proxy and capital. A firm that chooses labour knowing its
productivity may leave no such variation. Ackerberg, Caves and Frazer, `ACF`,
put labour inside the polynomial of step 1, which then only separates expected
output Φ̂ from the shock `η`. Every coefficient comes from the last step. For
candidate coefficients, productivity is Φ̂ − βₗ·l − βₖ·k; the innovation ξ is
what a polynomial in its lag leaves unexplained; and the estimates make ξ
uncorrelated with capital and with lagged labour. The proxy can be an
intermediate input or investment.

`ACF(translog = true)` adds l², l·k and k² to the production function, so that
the output elasticity of an input differs across firms, as De Loecker and
Warzynski (2012) allow when they estimate markups. Each added term has one
more moment condition, with the term itself as the instrument and labour
lagged: l(t−1)², l(t−1)·k(t) and k(t)².

With materials named among the free inputs as well as in the proxy, `ACF`
estimates a gross-output function, `q = β₀ + βₗ·l + βₘ·m + βₖ·k + ω + η`, with
lagged materials as the instrument for materials. "Gross output" below sets
out what that asks of the data.

All three assume that last period's productivity is all that predicts this
period's. A firm that is permanently more productive than its rivals breaks
that assumption, and the proxy-variable estimators then credit part of its
advantage to its capital. Blundell and Bond, `BB`, allow such a firm effect
α, beside a productivity shock with persistence ρ and measurement error, and
use no proxy. Subtracting ρ times last period's production function from
this period's gives

    y = βₗ·l − ρβₗ·l(t−1) + βₖ·k − ρβₖ·k(t−1) + ρ·y(t−1) + γ(t) + (1−ρ)·α + w,

in which the past does not predict `w`. `BB` estimates this equation in two
forms at once: in first differences, which remove α, with lagged levels of
output and the inputs as instruments; and in levels, with their lagged
differences as instruments. The five coefficients are free at first, and
minimum distance then recovers βₗ, βₖ and ρ from them. In return for the
firm effect the estimator needs lagged inputs that predict current ones;
"Blundell and Bond" below shows what happens when they do not.

## Choosing an estimator

| If | Use | Because |
|---|---|---|
| Labour is chosen once productivity is known | `ACF()`, materials as the proxy | `OP` and `LP` take labour's coefficient from the first step, which then needs labour to move independently of the proxy and capital |
| Many firms invest nothing | Materials, not investment, as the proxy | Rows with zero investment drop out of `OP` |
| Small firms exit more readily | `exit = :exit`, with a second state variable such as age | With capital as the only state the corrected estimate is erratic: a standard deviation of 0.112 across simulated panels, against 0.011 uncorrected |
| Some firms are permanently more productive than others | `BB(lag = (output = 3, free = 2, state = 1), collapse = true)` | `LP` and `ACF` put capital at 0.43 and 0.41 where the truth is 0.3; `BB` needs inputs that move persistently for reasons of their own |
| The aim is markups | `ACF()` on gross output, materials free, with whatever moves materials (their price, say) among the proxies, or investment as the proxy | With the price left out the aggregate markup comes out at 1.86 against a true 1.26 |
| Only value added is available, and materials are used in fixed proportion | `markups(m, share; materials = mshare)` | Labour's share alone puts the mean markup at 2.59 where the truth is 1.27 |

The figures come from the simulations described in the sections below. Whichever
estimator you choose, read `moment_roots(m)` for `ACF` and `diagnostics(m)`
for `BB` before relying on the estimate.

## Arguments

`prodest(table, method; output, free, state, proxy, id, time, exit, controls, vce)`
takes column names:

- `output`: log value added, or log gross output with `ACF` (see "Gross
  output").
- `free`: inputs chosen once productivity is known, such as labour; give
  several as a vector.
- `state`: inputs fixed beforehand, such as capital and age. An input that is a
  linear combination of the others and the constant is refused.
- `proxy`: log investment for `OP`; a log intermediate input for `LP`, or
  several; either for `ACF`. Rows where a proxy is missing or not finite (the log of zero) drop
  out of the first step. With `ACF` a proxy may also be among `free`, which
  gives it a coefficient.
- `id`, `time`: firm and period. Periods are integers, one apart for
  consecutive rows; a gap in a firm's history breaks the link between rows.
- `exit`: 1 in a firm's last period, 0 otherwise. Giving it turns on the
  correction for attrition.
- `controls`: variables that shift output and enter every step linearly, such
  as year dummies. A collinear control is dropped.
- `vce`: `Cluster()`, the default, or `Bootstrap(reps = 200, seed = 1234)`.

`OP` and `LP` take the specification:

- `degree = 3`: degree of the polynomial in the proxy and the states.
- `markov_degree = 3`: degree of the polynomial in lagged productivity and the
  exit propensity.
- `attrition`: `true` corrects for exit even without an `exit` column, taking
  a firm to exit after its last row in the table; `false` never corrects.
- `link = :probit` or `:logit`, for the exit equation.
- `objective = :nls` (the default for `OP`) or `:lp` (the default for `LP`).
- `timing`, `restrict`: see "Reproducing the Stata commands".

`ACF` takes `degree`, `markov_degree`, `attrition`, `link` and `timing`, and:

- `translog = true` for a translog production function in the free inputs and
  the states; the coefficients on the squares and products follow the inputs'
  own, under names such as `l^2` and `l*k`.
- `innovation = :productivity` puts the moment conditions on ξ, as the authors
  do; `:output` puts them on ξ plus the shock to output, as `acfest` does.
- `start`: coefficients, in the order of `coefnames`, from which to run a
  single search; see the next section.
- `lagfirst`: see "Reproducing the Stata commands".

`BB` takes `output`, `free`, `state`, `id`, `time` and `vce`. It has no
proxy, exit equation or controls, and these options:

- `lag = 3`: the most recent lag used as an instrument. Levels dated
  t−3 and earlier instrument the differenced equations and differences dated
  t−2 the levels equations, which allows for measurement error in every
  variable; `lag = 2` assumes there is none. A named tuple sets the lag by
  kind of variable, as in `lag = (output = 3, free = 2, state = 1)`.
- `maxlag`: the deepest lag used; by default every lag the panel has.
- `collapse = true`: one instrument for each variable and lag, where the
  default has one for each variable, lag and period.
- `twostep = true`: the two-step estimator, with the correction of Windmeijer
  (2005) to its standard errors.
- `weights = :joint`, `:separate` or `:identity`: the weight matrix of the
  first step; see "Reproducing the Stata commands".
- `timeeffects = true`: a dummy for each period.

`OP` and `LP` are for value added: their proxy has no coefficient, and the
gross-output form of `levpet, revenue` is not implemented. `ACF` covers the
gross-output forms of `acfest` (without `va`) and of `prodest, acf` (without
`valueadded`).

## The roots of ACF's moment conditions

ACF's two moment conditions usually hold at more than one point. One solution
is the production function. At another, "productivity" is the shock to the
firm's demand for labour (its wage, say): that shock is also unpredictable
from the past, so the moment conditions hold there too, with a labour
coefficient near one and a capital coefficient near zero. Ackerberg, Caves and
Frazer note this second solution, and Kim, Luo and Su (2019) show that it is
where a search that starts from OLS often ends.

`prodest` does three things about it. It starts the search from seven
multiples of the OLS coefficients, on the grounds that OLS overstates labour
and understates capital, and keeps every root it reaches. It discards roots
at which a free input falls when productivity rises unexpectedly; the
labour-shock root fails this, because there the "innovation" is a wage
increase. And it reports the remaining root closest to OLS. `moment_roots(m)`
lists what was found, with the correlation between the innovation and each
free input, and `ACF(start = ...)` reports the root reached from coefficients
you supply, whatever its properties.

On the panel of the quick start the search finds three roots:

```julia
julia> moment_roots(acf)
 (coef = [1.2688, -0.0294, -0.0100], response = [-0.48], selected = false)
 (coef = [0.5983, -1.2410, -0.1465], response = [0.47], selected = false)
 (coef = [0.6161, 0.2884, -0.0106], response = [0.45], selected = true)
```

The first is the labour-shock root. In 300 simulated panels without exit
(`benchmark/montecarlo.jl`) it was found in every one, and every time it lay
closer to OLS than the root reported; the estimates nonetheless averaged 0.599
on labour and 0.301 on capital, against true values of 0.6 and 0.3. The Stata
commands start one search at OLS. On the test panel `acfest` ends at the
labour-shock root, and `prodest, acf` stops near it or does not leave OLS
(see "Reproducing the Stata commands").

The rule rests on two judgements: that a firm does not cut a free input when
productivity turns out higher than expected, and that OLS is a sensible
reference point. Look at `moment_roots` before relying on an estimate, most of
all when several roots have a positive response.

## Attrition

Firms with little capital leave after a bad productivity draw that larger
firms would ride out, so the survivors among small firms are unusually
productive and the capital coefficient is biased downwards. The correction
adds the propensity to exit to the last step.

The table gives the capital coefficient, whose true value is 0.3, across 300
simulated panels of 1,000 firms and ten periods in which exit depends on
capital and age (`benchmark/montecarlo.jl`):

| States | Correction | Mean | Standard deviation |
|---|---|---|---|
| Capital and age | none | 0.281 | 0.013 |
| Capital and age | default | 0.298 | 0.014 |
| Capital and age | Stata's timing | 0.291 | 0.016 |
| Capital | none | 0.266 | 0.011 |
| Capital | default | 0.264 | 0.112 |

The correction asks more of the data than the uncorrected estimator. The
propensity and lagged productivity are both functions of last period's proxy
and state variables, and so is this period's capital. With capital as the
only state variable those two functions pin down capital exactly; its
coefficient is then identified by the polynomial's functional form alone, and
the estimates are erratic (last row above). A second state variable that
moves exit and the proxy, as age does here, restores identification.

By default the exit equation relates exit after period t to the state in
period t, which is the propensity the model calls for when `exit` marks a
firm's last period. Rows in the panel's final period are left out of that
equation, because survival beyond the panel is not observed.

## Gross output

Name the intermediate input among the free inputs as well as in `proxy`, and
`ACF` gives it a coefficient:

```julia
panel = simulate_panel(firms = 1000, periods = 10, βl = 0.3, βk = 0.2, βm = 0.5, ρl = 0.5, σm = 0.3,
                       markdown = 1.3, σψ = 0.2)
go = prodest(panel, ACF(); output = :y, free = [:l, :m], state = :k, proxy = [:m, :pm], id = :id, time = :year)
```

```
Ackerberg–Caves–Frazer production function
  Output: y                      Rows, first step:   10000
  Proxy:  m, pm                  Rows, last step:    9000
  Firms:  1000                   Attrition:          not corrected
  Standard errors: analytic, clustered by firm
  Moment conditions: 2 roots found; see moment_roots

──────────────────────────────────────────────────────────────
   Estimate  Std. Error      z  Pr(>|z|)  Lower 95%  Upper 95%
──────────────────────────────────────────────────────────────
l  0.307839   0.0316121   9.74    <1e-21   0.24588    0.369797
m  0.467515   0.0398401  11.73    <1e-31   0.38943    0.5456
k  0.207343   0.0357206   5.80    <1e-08   0.137331   0.277354
──────────────────────────────────────────────────────────────
```

Materials enter the polynomial of the first step once, and the last step has
a moment condition for them, with lagged materials as the instrument.

That instrument has something to work with only if materials vary for a
reason of their own that persists. Given productivity, capital and labour,
something must move this period's materials that last period's materials
predict. In the simulated panel it is the price each firm pays for them
(`pm`, with persistence 0.9 against productivity's 0.7). The first step
assumes in turn that materials reveal productivity once everything else in
its polynomial is held fixed, so the price has to be in the polynomial too, as
a second proxy. The two requirements pull against each other, and Ackerberg,
Caves and Frazer (2015) and Gandhi, Navarro and Rivers (2020) warn against
this use of the estimator for that reason. The table gives mean estimates on
simulated panels of 1,000 firms (300 panels a row; 100 for the last), in
which the true coefficients are 0.3, 0.5 and 0.2 and the true sales-weighted
markup is 1.26:

| Design | Labour | Materials | Capital | Aggregate markup |
|---|---|---|---|---|
| Price in the control function | 0.296 | 0.496 | 0.206 | 1.25 |
| Investment as the proxy; price not observed | 0.296 | 0.496 | 0.206 | 1.25 |
| Price left out of the control function | 0.589 | 0.751 | −0.125 | 1.86 |
| No price shock | 0.268 | 1.276 | −0.406 | 3.28 |
| Price as persistent as productivity | 0.270 | 0.544 | −0.815 | 1.40 |
| Price in the control function; 5,000 firms | 0.300 | 0.498 | 0.201 | 1.25 |

With the price in the control function the estimates are centred on the
truth, and the 95% intervals cover it in 95% of panels for each coefficient
and for the aggregate markup. Investment as the proxy does as well without
the price, since investment does not respond to it. Left out, the price
passes for productivity: the estimates sit at OLS and the aggregate markup
comes out at 1.86. Without a price shock the moment conditions hold along
two lines of coefficient vectors, and the search stops at an arbitrary point
of them (materials' coefficient has a standard deviation of 0.79 across
panels). A
price exactly as persistent as productivity fails in the same way, because
any mix of the two is then a first-order process and passes for
productivity.

A markup that differs between firms works like such a price: the firm that
charges more sells less, and buys less material at the same productivity.
Unless what drives the markup is in the control function, which is where De
Loecker, Eeckhout and Unger (2020) put a firm's market shares, the third row
is the one that applies.

Three coefficients bring more roots. Beside the root at which "productivity"
is the labour shock there is one at which it is the price of materials, with
materials at 1.33 and capital at −0.47 in the panel above. OLS puts capital's
coefficient below zero in these panels, and starting values scaled from OLS
missed the root near the truth in three of the first 40. When no root passes the
sign rule, the search therefore starts again from points built out of the
roots it has: each free input's coefficient comes from the root at which that
input responds most to the innovation, since a root that mistakes one input's
shock for productivity tends to be about right on the others. With that, the
estimates in the first row have the spread their standard errors imply: 0.036
for labour across panels, against a mean standard error of 0.036.

`translog = true` adds every square and product of the three inputs, nine
coefficients in all, and on these panels the search does not find the right
root reliably. The elasticity of materials at the mean of the inputs averages
0.69 at 1,000 firms and 0.70 at 5,000, against 0.5, with a standard deviation
of 0.33 across panels. A root near the truth exists in the panels examined
(a search from the Cobb–Douglas estimates, with the added terms at zero,
reached one in three of the five tried), so this is a failure of the search and not of
identification. Until it is fixed, check a translog gross-output model
against the Cobb–Douglas one: `returns_to_scale(m; inputs = :m)` gives the
elasticity at the mean, and `ACF(translog = true, start = ...)` searches from
coefficients of your choosing.

`BB` takes materials as a free input too, but has no control function to put
their price in. With a firm effect and the input dynamics of "Blundell and
Bond" below, `BB(lag = (output = 3, free = 2, state = 1), collapse = true)`
puts materials at 1.15, capital at −0.32 and ρ at 0.82 on average. At those
coefficients what is left of output is the price of materials, a first-order
process as productivity is, and the dynamic equation cannot tell one from the
other. By the argument of Bond and Söderbom (2005) it would take materials
that adjust at a cost; the simulator has none, and that case is untested.

## Blundell and Bond

`simulate_panel` can give productivity a firm effect (`σα`) and the inputs
the dynamics that this estimator relies on: labour that closes only part of
the gap to its target each period (`adjust`), and persistent shocks to labour
(`ρl`) and to investment (`σi`).

```julia
panel = simulate_panel(firms = 1000, periods = 10, σα = 0.3, adjust = 0.5, ρl = 0.7, σl = 0.5, σi = 0.5)
vars = (; output = :y, free = :l, state = :k, id = :id, time = :year)
bb = prodest(panel, BB(lag = (output = 3, free = 2, state = 1), collapse = true); vars...)
```

```
Blundell–Bond production function
  Output: y                      Rows, levels equations:      9000
  Firms:  1000                   Rows, differenced equations: 8000
  Instruments: 36, collapsed; levels dated t-3 and earlier for output, t-2 and earlier for free inputs, t-1 and earlier for states
  Standard errors: one-step, analytic, clustered by firm
  Common factor restrictions: χ²(2) = 4.40, p = 0.111
  Serial correlation in differences: order 1 z = -11.67, p = 0.000; order 2 z = 2.27, p = 0.024
  Overidentification: Hansen χ²(22) = 23.77, p = 0.359; levels instruments χ²(3) = 2.20, p = 0.533

──────────────────────────────────────────────────────────────
   Estimate  Std. Error      z  Pr(>|z|)  Lower 95%  Upper 95%
──────────────────────────────────────────────────────────────
l  0.601921   0.0425654  14.14    <1e-44   0.518494   0.685347
k  0.315722   0.0748119   4.22    <1e-04   0.169094   0.462351
ρ  0.689255   0.0369483  18.65    <1e-76   0.616838   0.761673
──────────────────────────────────────────────────────────────
```

```julia
unrestricted(bb)           # the dynamic equation, before the restrictions are imposed
diagnostics(bb)            # the tests in the header, as numbers
returns_to_scale(bb)       # 0.918, standard error 0.100: constant returns are not rejected
productivity(bb)           # y − β̂ₗ·l − β̂ₖ·k for every row of the table
```

The true coefficients are 0.6, 0.3 and 0.7. `LP` on the same panel puts
capital at 0.425, with a standard error of 0.004.

The header carries the tests that Blundell and Bond report. The common
factor test asks whether the five free coefficients fit the pattern
(β, −ρβ, ρ). Differencing makes the errors a moving average, so first-order
serial correlation is expected; second-order correlation (z = 2.27 here) is
what the unanticipated shock to output produces, and the reason output
enters the instrument set from t−3. Hansen's test covers all the
overidentifying restrictions, and the last test covers only the lagged
differences in the levels equations, the assumption that system GMM adds to
GMM on first differences.

### What the simulations show

The panels drawn above are built to break the proxy-variable estimators.
Each firm has a permanent level of productivity (`σα = 0.3`), which `OP`,
`LP` and `ACF` rule out, and investment carries a shock of its own
(`σi = 0.5`), so it no longer reveals productivity. The table gives mean
estimates over 300 such panels of 1,000 firms and ten periods
(`benchmark/montecarlo.jl`), the share of 95% intervals that cover the truth
for labour and capital, and how often the common factor test rejects at 5%.
The last rows draw the same panels without the firm effect. `timing` is
`(output = 3, free = 2, state = 1)`.

| Estimator | Labour (0.6) | Capital (0.3) | ρ (0.7) | Coverage | Test rejects |
|---|---|---|---|---|---|
| `OP()` | 0.777 | 0.307 | | 0.00, 0.73 | |
| `LP()` | 0.600 | 0.428 | | 0.96, 0.00 | |
| `ACF()` | 0.628 | 0.409 | | 0.78, 0.00 | |
| `BB()` | 0.727 | 0.308 | 0.645 | 0.08, 0.89 | 88% |
| `BB(twostep = true)` | 0.727 | 0.289 | 0.657 | 0.12, 0.89 | 82% |
| `BB(collapse = true)` | 0.654 | 0.220 | 0.691 | 0.80, 0.90 | 19% |
| `BB(lag = timing)` | 0.678 | 0.354 | 0.647 | 0.12, 0.47 | 32% |
| `BB(lag = timing, collapse = true)` | 0.629 | 0.324 | 0.678 | 0.85, 0.91 | 8% |
| `BB()`, 5,000 firms | 0.647 | 0.314 | 0.677 | 0.44, 0.85 | 61% |
| `BB(lag = timing, collapse = true)`, 5,000 firms | 0.607 | 0.309 | 0.694 | 0.96, 0.95 | 9% |
| `LP()`, no firm effect | 0.600 | 0.300 | | 0.96, 0.95 | |
| `ACF()`, no firm effect | 0.598 | 0.301 | | 0.96, 0.98 | |
| `BB(lag = timing, collapse = true)`, no firm effect | 0.625 | 0.321 | 0.682 | 0.88, 0.93 | 10% |

The firm effect misleads the proxy-variable estimators however many firms
there are. `LP` and `ACF` read it as a return to capital and put that
coefficient at 0.43 and 0.41; on the same panels without it they return
0.300 and 0.301, and their intervals cover at the nominal rate. `OP` fails
for a second reason. Its proxy is investment, which here moves with a shock
of its own as well as with productivity: without the firm effect `OP` still
puts labour at 0.767 and capital at 0.216, and without the shock as well it
returns 0.600 and 0.300. With the shock removed and the firm effect kept,
its capital coefficient is 0.436. `BB` is consistent: on one panel of 200,000
firms its default returns 0.60, 0.30 and 0.70.

In panels of ordinary size the default instrument set is too large. With
1,000 firms and ten periods it has 114 instruments, labour's coefficient
averages 0.727, and the common factor test rejects in 88% of panels although
the restrictions hold. Instruments this numerous and this weak pull the
estimate towards least squares (Roodman, 2009b). Collapsing them, and dating
them by when each input is chosen, leaves 36 instruments, a labour
coefficient of 0.629 and a test that rejects in 8% of panels; at 5,000 firms
the intervals cover at close to their nominal rate. The two-step estimator
does not help.

Identification is the larger risk. In the panel that `simulate_panel` draws
by default, labour is a function of capital, productivity and a shock that
does not persist, so lagged labour says nothing about today's labour that
lagged capital and productivity do not. The dynamic equation is then not
identified (Bond and Söderbom, 2005), and more firms do not help: `BB()`
averages 0.89 on labour and 0.19 on capital with 1,000 firms and 0.89 and 0.18
with 5,000, and the common factor test rejects in every panel. The benchmark
panels and the test panel are of this kind. A rejection of the common factor
restrictions, or coefficients on an input and its lag that are each many
standard errors wide, are the signs to look for in real data.

Where there is no firm effect the proxy-variable estimators are far more
precise. On the panels above without one, the standard deviation of the
capital coefficient is 0.010 for `LP` and 0.065 for
`BB(lag = timing, collapse = true)`.

The minimum-distance criterion can have two minima. `prodest` evaluates it
on a grid of ρ and reports the lowest; a single search from the unrestricted
estimates, the usual practice, can stop at the other (see "Reproducing the
Stata commands").

`BB` has no controls beyond the period effects and no correction for
attrition. An input that is collinear with its own lag and the constant, as
a firm's age is, cannot be included.

## Standard errors

`Cluster()` treats the polynomial terms as parameters and stacks the three
steps into one set of estimating equations: the normal equations of the first
step, the score of the exit equation and the first-order conditions of the
last step. Each firm's contribution to the coefficients follows from a
first-order expansion of that system, which carries the sampling error of the
first step and of the exit equation into the state coefficients; the variance
is the sum of the outer products of those contributions. Ackerberg, Chen and
Hahn (2012) show that this parametric formula is a valid variance for a
semiparametric two-step estimator. It covers LP's criterion and ACF's moment
conditions as well as least squares, so the estimators that `levpet` and
`prodest` can only bootstrap have analytic standard errors here.

Two checks back it. The test suite compares every firm's analytic
contribution with a numerical derivative of the estimate with respect to that
firm's weight, in 17 specifications, and the two agree to four digits or
more. And on simulated panels the 95% intervals cover the truth at close to
the nominal rate:

| Design | Estimator | Labour | Capital | Age |
|---|---|---|---|---|
| No exit; capital | OP | 0.950 | 0.937 | |
| | LP | 0.950 | 0.940 | |
| No exit; capital and age | OP | 0.943 | 0.940 | 0.940 |
| | LP | 0.943 | 0.940 | 0.940 |
| Exit, corrected; capital and age | OP | 0.947 | 0.960 | 0.963 |
| | LP | 0.947 | 0.960 | 0.963 |
| No exit; capital | ACF | 0.960 | 0.953 | |
| No exit; capital and age | ACF | 0.960 | 0.950 | 0.947 |
| Exit, corrected; capital and age | ACF | 0.967 | 0.953 | 0.953 |

These are shares of 300 panels in which the interval covers the true
coefficient. `OP` and `LP` agree closely here because simulated investment
and materials carry the same information about productivity.

`Bootstrap()` resamples firms. A firm drawn twice counts twice, which is the
same as giving each firm an integer weight, so a replication redraws the
weights and refits the three steps from the estimate. Results do not depend on
the number of threads, nor on the order of the rows: firms are drawn in the
order of their identifiers.

`BB` is linear GMM, and its analytic variance is the standard one: clustered
by firm for the one-step estimator, with the correction of Windmeijer (2005)
for the two-step estimator, and carried through the minimum-distance step to
the coefficients of the production function. As in `xtabond2`, there is no
adjustment for the number of clusters. `Bootstrap()` repeats both steps.

## Productivity

`productivity(m)` returns ω̂ = φ̂ − s'β̂ for every row of the input table (for
`ACF`, Φ̂ less the contribution of the free inputs and the states), and
`missing` where a proxy, a state or a control is missing. It includes the
constant of the production function and leaves out `η`, the shock to output
the firm did not anticipate. `residuals(m)` returns output less the
contribution of all inputs and controls; it is defined where the proxy is
missing, and includes `η`.

`BB` has no first step to take `η` out. Its `productivity` and `residuals`
are the same series, output less the contribution of the inputs, which holds
the period effect, the firm effect, the persistent shock and `η` together.

## Markups

`markups(m, share)` returns price over marginal cost for each row of the
table, by the method of De Loecker and Warzynski (2012). A firm that
minimises cost uses an input it can adjust freely until the input's output
elasticity θ equals the markup times the input's share of revenue, so

    μ = θ / (share · exp(ε̂)).

`share` is spending on the input over revenue, one number for each row.
Dividing by exp(ε̂), with ε̂ the residual of the first step, takes out of
revenue the shock the firm had not seen when it chose the input;
`corrected = false` leaves it in. θ is the input's coefficient under
Cobb–Douglas, when every difference between firms comes from the share, and
`elasticity(m, input)` under a translog form. Any model supplies it; a `BB`
model has no first step, and its markups are θ / share.

```julia
μ = markups(go, panel.mshare; input = :m)                    # from materials, in the gross-output model above
r = markups(go, panel.mshare; input = :m, stderror = true)   # r.estimate and r.stderror
```

The input must be a free one: capital was set earlier and adjusts at a cost,
so its share does not reveal the markup. Most studies use materials in a
gross-output function, as here, because labour too adjusts at a cost and its
price may be the firm's to set.

With `stderror = true` each markup comes with a standard error, which carries
the sampling error of the coefficients into it and takes the share and ε̂ as
given. The first row above is 1.44 (0.12). Under Cobb–Douglas every markup
has the relative error of the coefficient, here 8.5%, and the errors of two
firms' markups are perfectly correlated: they say how well the level of
markups is known, and nothing about the ranking of firms.

### Value added

A function of labour and capital alone is a production function when output
needs materials in fixed proportion. A unit of output then costs the labour
that makes it and the materials that go into it, and the markup is (De
Loecker and Scott, 2016)

    μ = 1 / (share · exp(ε̂) / θ + materials · exp(ε̂)),

with `materials` their share of revenue: `markups(va, share; materials =
mshare)`. Labour's share alone leaves the materials out of marginal cost.
On 300 simulated panels in which materials are half of marginal cost at the
median firm, the mean markup from labour's share alone is 2.59 against a true
1.27, and its correlation with the true markups across firms is 0.73. With
`materials` the mean is 1.27, the correlation 1.00, and the 95% interval of
`aggregate_markups` covers the true mean in 94% of panels. Leave `materials`
out for a gross-output model, where materials are an input like any other.

### Aggregates

```julia
sales = exp.(panel.y)
aggregate_markups(go, panel.mshare; input = :m, weights = sales, by = panel.year)
```

returns a column table with a row for each year (the first four of ten):

| `group` | `firms` | `mean` | `mean_se` | `harmonic` | `harmonic_se` |
|---|---|---|---|---|---|
| 1 | 1000 | 1.186 | 0.101 | 1.151 | 0.098 |
| 2 | 1000 | 1.184 | 0.101 | 1.149 | 0.098 |
| 3 | 1000 | 1.181 | 0.100 | 1.144 | 0.097 |
| 4 | 1000 | 1.175 | 0.100 | 1.139 | 0.097 |

`mean` is the weighted mean, which with sales as weights is the aggregate
markup of De Loecker, Eeckhout and Unger (2020). `harmonic` is the weighted
harmonic mean. With sales as weights it is total sales over total cost, where
a firm's cost is its sales over its markup: the cost-weighted mean that
Edmond, Midrigan and Xu (2023) show to be the wedge on aggregate output, and
the lower of the two.

The standard errors are clustered by firm. They treat the firms as a sample,
and add to that the sampling error of the coefficients and the covariance
between the two, using each firm's analytic contribution to the coefficients.
(A model fitted with `Bootstrap()` supplies the coefficients' own variance
from its bootstrap; ε̂ is taken as given.) The coefficients dominate: with the
firms and their shares held fixed the standard error above is still 0.101,
8.5% of the aggregate, which is the relative error of materials'
coefficient. That error is common to every year, since under Cobb–Douglas
each aggregate is proportional to the coefficient: it moves the level of the
series and leaves its shape almost untouched. In the simulations of "Gross
output" the 95% intervals cover the true aggregate (its value in a panel of
200,000 firms) in 95% of 300 panels, for either mean.

`markup_decomposition(μ, sales; id = panel.id, time = panel.year)` splits each
year's change in the sales-weighted aggregate as De Loecker, Eeckhout and
Unger do: `within` (the change at last year's market shares), `market_share`
and `cross` (which they add up and call reallocation) and `net_entry`. The
four add up to the change. It takes the markups as a plain vector, so they
can come from several models, one for each industry.

### Markdowns, and two inputs compared

For any input chosen freely, the elasticity over the share equals the markup
times the input's own markdown, the ratio of its marginal revenue product to
its price. Materials bought at a given price have a markdown of one, so the
ratio of the two inputs' figures is labour's markdown (Yeh, Macaluso and
Hershbein, 2022):

```julia
ν = markdowns(go, panel.share, panel.mshare; input = :l, flexible = :m)
```

Only the ratio of the two shares enters, and the shock to output cancels. In
the panel above the median firm pays 1/1.3 of labour's marginal revenue
product; the median of `ν` is 1.42, high by the ratio of the errors in the
two coefficients, and the first firm's is 1.27 (0.17).

`compare_markups(go, panel.share, panel.mshare; inputs = (:l, :m), by =
panel.year)` puts the two series side by side, after Raval (2023). If both
inputs were chosen freely at given prices, a firm's two markups would be the
same number. The function reports the mean difference of their logs, which
is the mean log markdown, with a test that it is zero, and the slope of a
regression of one log on the other within years, with a test that it is one.
Here the difference is 0.35 (0.14), a markdown of 1.42, and the slope 1.06
(0.04). Raval finds negative slopes in every data set he examines: plants
that spend more of their revenue on labour spend less of it on materials.
In 300 simulated panels without markdowns the test of a zero difference
rejects at the 5% level in 13; with a median markdown of 1.4 it rejects in
190, and the interval covers the true mean log markdown in 96%. It tests the
production function as much as the labour market. With the price of materials
left out of the control function it rejects in 226 of 294 panels in which no
firm has any power over the wage.

### What revenue data allow

All of this takes output to be a quantity. With revenue deflated by an
industry price index in its place, the estimated elasticity is that of
revenue, and Bond, Hashemi, Kaplan and Zoch (2021) show that the ratio above
then carries no information about the level of the markup. De Ridder, Grassi
and Morzenti (2026) compare markups from revenue and from quantity for the
same firms and conclude that revenue data recover how markups change and
differ, and not how high they are.

## Simulated data

`simulate_panel` draws the panels behind every number in this README. Its
firms choose labour, materials and investment knowing their productivity,
may exit, charge markups that differ between them and report their shares of
revenue, so every estimator can be checked against a known truth. Its
keywords, with their defaults:

| Keywords | Defaults | What they set |
|---|---|---|
| `firms`, `periods`, `seed`, `burnin` | 1000, 10, 1, 20 | The size of the panel, the random seed, and the periods simulated before the first one kept |
| `β0`, `βl`, `βk`, `βa` | 1.0, 0.6, 0.3, 0.0 | The constant and the coefficients on labour, capital and age |
| `βll`, `βlk`, `βkk` | 0.0 | Translog terms in labour and capital |
| `βm` | 0.0 | The coefficient on materials; above zero, `y` is gross output |
| `ρ`, `σξ`, `ση` | 0.7, 0.2, 0.1 | The persistence of productivity, the s.d. of its innovation, and the s.d. of the shock to output |
| `σα` | 0.0 | The s.d. across firms of a permanent firm effect in productivity |
| `σl`, `ρl`, `adjust` | 0.3, 0.0, 0.0 | The s.d. and persistence of a shock to labour, and how slowly labour moves to its target |
| `σi`, `ρi` | 0.0, 0.7 | The s.d. and persistence of a shock to investment |
| `σm`, `ρm` | 0.0, 0.9 | The s.d. and persistence of the price of materials, which moves materials apart from productivity |
| `markup`, `σμ` | 1.25, 0.15 | The median markup and its s.d. in logs across firms |
| `markdown`, `σψ` | 1.0, 0.0 | The median markdown of the wage and its s.d. in logs across firms |
| `leontief` | 0.0 | Materials' part of marginal cost when output needs them in fixed proportion |
| `age`, `exit`, `exit_level`, `exit_slope` | false, false, −0.45, 0.1 | Age as a state variable, and exit when productivity falls below a threshold that declines with capital |
| `missing_proxy` | 0.0 | The share of investment observations set to missing |

It returns a column table with `id`, `year`, log output `y`, labour `l`,
capital `k`, `age`, log investment `i`, log materials `m`, `exit`, the true
productivity `omega`, labour's share of revenue `share`, the true `markup`,
the price of materials `pm`, materials' share of revenue `mshare` and the
true `markdown`. `?simulate_panel` describes how each is drawn.

## Reproducing the Stata commands

Presets set the specification of each command; further keywords override a
preset, as in `OP(:prodest; attrition = true)`.

| | `OP()` | `OP(:opreg)` | `OP(:prodest)` | `LP()`, `LP(:levpet)` | `LP(:prodest)` |
|---|---|---|---|---|---|
| Stata command | | `opreg` | `prodest, method(op) va` | `levpet` | `prodest, method(lp) va` |
| Polynomial degree, first and last step | 3, 3 | 2, 2 | 3, 3 | 3, 3 | 3, 3 |
| Criterion, last step | least squares | least squares | LP's | LP's | LP's |
| Exit equation | probit; exit after t on the state in t | probit; exit in t on the state in t−1 | logit; as `opreg`; exit inferred | as `OP()`; `levpet` has none | as `OP(:prodest)` |
| Later row of a pair | proxy may be missing | proxy observed | proxy observed | proxy observed | proxy observed |

The defaults depart from the Stata commands in two ways that affect the
estimates.

The commands relate exit in period t to the state in t−1. When `exit` marks a
firm's last period, that is the probability of leaving a year later than the
one the selection correction needs. `timing = :lagged` reproduces it.

`opreg` and `prodest` keep a pair of consecutive rows only if investment is
observed in the later one. Positive investment signals high productivity, so
this selects on the shock the last step treats as unpredictable. `OP()` keeps
those rows; `restrict = true` drops them. (LP's criterion needs the proxy in
both rows, and intermediate inputs are rarely missing.)

Stata's optimisers also stop short of the minimum of their own criteria, so a
preset returns the minimum and not the number Stata prints. On the test panel
`levpet`'s line search reports a capital coefficient of 0.2724, and its
criterion is lowest at 0.2770. `prodest`'s default, Nelder–Mead from OLS plus
random noise, strays further: on the 90,000-row benchmark panel, where the
true coefficient is 0.3, it reports 0.099 for OP and 0.318 for LP, and both
criteria are lowest at 0.277.

On the test panel `opreg` matches to six digits or more (its `nl` step stops
at a tolerance of 1e-4), and so does `prodest` once it is run to convergence
with `optimizer(nr)` from its own solution. First-step coefficients match to
twelve digits; the one exception is `levpet` and `prodest` with two proxies on
the test panel, where Stata drops a nearly collinear polynomial term that is
kept here. `prodest`'s `control()` option is not reproduced: it re-estimates
the coefficients on controls in the last step, where this package takes them
from the first, as `opreg` does with one state variable.

The presets for ACF:

| | `ACF()` | `ACF(:prodest)` | `ACF(:acfest)` |
|---|---|---|---|
| Stata command | | `prodest, acf va` | `acfest, va nodum` |
| Moment conditions on | the innovation ξ | ξ | ξ plus the shock to output |
| Rows in the first step | all with complete data | all with complete data | those with a previous period |
| Exit equation | as `OP()` | as `OP(:prodest)` | none in `acfest` |

A preset fixes the moment conditions, not the root: every preset reports the
root chosen by the rule above. To compare with Stata's number, pass it as
`start`. On the test panel, with capital and age as states and true
coefficients of 0.6 on labour and 0.3 on capital, `acfest` reports 1.279 and
−0.040: the labour-shock root, which the search from that start reproduces to
five digits. `ACF(:acfest)` reports 0.563 and 0.284.

`prodest, acf` does not solve its moment conditions. Its criterion is zero at
a root; Stata evaluates it at 2.0e-3 where the default optimiser stops, which
is next to the OLS starting values, and at 1.1e-8 where `optimizer(nr)` stops.
(The test suite computes the same two values, which shows that the criterion
here is `prodest`'s.) With capital and age it stops near the labour-shock
root, at 1.266 and −0.024, about one standard error from the root itself.

`acfest` puts year dummies in its first step unless told `nodum`; here they
would be `controls`. Its `overid` option, which adds instruments, is not
implemented.

For gross output, `prodest q, free(l) proxy(m) state(k) acf` and `acfest q,
free(l) state(k) proxy(m)` give the proxy a coefficient; here that is
`free = [:l, :m], proxy = :m` with `ACF(:prodest)` or `ACF(:acfest)`. Given
two proxies, `prodest` gives both a coefficient, as `free = [:l, :m, :pm],
proxy = [:m, :pm]` does. Neither command can hold a variable in the control
function without making it an input, which is what the price of materials
calls for in "Gross output" above.

The test panel carries a gross-output function with such a price, so the
specification without it has no well-placed root, and the comparison is of
criteria. At the two points where `prodest` stops, its criterion and the one
here agree to eleven digits when Stata fits the cubic in lagged productivity
by a QR decomposition. `prodest` itself inverts the cross-product of the raw
powers of productivity, which are nearly collinear, and its own arithmetic
gives 2.3786e-6 where the accurate value is 2.3791e-6. With the price as a
second proxy its Newton–Raphson search ends within 0.005 of a root that is
the default estimate here. `acfest` stops within 0.03 of a minimum of its
criterion that is not a root; a search from its solution finds the minimum
and warns that no root was found.

`markupest`, for gross output, divides the cost of an input by value added
(output less materials, in levels), where De Loecker and Warzynski divide by
revenue. Given that share, `markups` returns its numbers to nine digits, from
materials and from labour, with the correction and without.

`BB` follows `xtabond2` (Roodman, 2009a). With year dummies `yr*`,

    xtabond2 y L.y l L.l k L.k yr*, gmm(y l k, lag(3 .)) iv(yr*, eq(level)) robust

is the dynamic equation of `prodest(table, BB(); output = :y, free = :l,
state = :k, id = :id, time = :year)`, and the options correspond as follows:

| `BB` | `xtabond2` |
|---|---|
| `lag = 2` | `gmm(y l k, lag(2 .))` |
| `lag = (output = 3, free = 2, state = 1)` | `gmm(y, lag(3 .)) gmm(l, lag(2 .)) gmm(k, lag(1 .))` |
| `maxlag = 4` | `gmm(y l k, lag(3 4))` |
| `collapse = true` | `gmm(y l k, lag(3 .) collapse)` |
| `twostep = true` | `twostep` |
| `weights = :joint`, `:separate`, `:identity` | `h(3)`, its default; `h(2)`; `h(1)` |
| `timeeffects = false` | no `yr*` in the equation or in `iv()` |

The three weight matrices differ in what they take the errors of a firm's
equations to look like before any are estimated: uncorrelated across all
equations (`:identity`); a moving average in the differenced equations and
uncorrelated in the levels equations, with nothing linking the two
(`:separate`); or the same with the covariances between a differenced
equation and the two levels equations it is made of (`:joint`).

On the test panel, across twelve specifications, the coefficients of the
dynamic equation, their standard errors, the Sargan and Hansen statistics
and the two serial-correlation tests agree with `xtabond2` to seven digits
or more. Two things differ.

The test of the levels instruments agrees when the command has one `gmm()`
option. With one for each variable, `xtabond2` counts an instrument of the
differenced equations among those of the levels equations (22 where there
are 21); the test suite reproduces its figure by moving that instrument.

`xtabond2` stops at the dynamic equation. For the minimum-distance step the
fixtures use Mata's optimiser on the criterion, started from eight values of
ρ, and the two programs then agree to six digits. A single search from the
unrestricted estimates stops at the higher of two minima in four of the
twelve specifications. Since the dynamic equation is not identified on this
panel, neither minimum means much there, and the common factor test rejects
at both.

## Benchmarks

The panels are simulated: 1,000, 10,000 and 100,000 firms over ten periods,
with exit, age as a second state variable and investment missing in 5% of
rows. Stata's time is for the whole command, which estimates and then
bootstraps. ProdEst.jl is timed twice on the same specification: with the
bootstrap at Stata's number of replications, and with analytic standard
errors. Both ran on the ten cores of an Apple M5 (Stata 19 MP, Julia 1.12);
Julia times are the fastest of three runs after a first call.

| Rows | Specification | Stata command | Stata | Bootstrap | Speed-up | Analytic | Speed-up |
|---|---|---|---|---|---|---|---|
| 9,067 | `OP(:opreg)` | `opreg` | 5.1 s | 0.034 s | 150× | 0.011 s | 478× |
| (50 replications) | `OP(:prodest)` | `prodest, method(op)` | 3.4 s | 0.014 s | 251× | 0.006 s | 587× |
| | `OP(:prodest; attrition = true)` | `prodest, method(op) attrition` | 9.3 s | 0.044 s | 213× | 0.012 s | 770× |
| | `LP(:levpet)` | `levpet` | 5.2 s | 0.012 s | 446× | 0.005 s | 1,089× |
| | `LP(:prodest)` | `prodest, method(lp)` | 2.9 s | 0.019 s | 147× | 0.007 s | 436× |
| | `ACF(:prodest)` | `prodest, method(lp) acf` | 5.5 s | 0.033 s | 171× | 0.015 s | 372× |
| | `ACF(:acfest)` | `acfest` | 7.6 s | 0.029 s | 263× | 0.013 s | 580× |
| 90,504 | `OP(:opreg)` | `opreg` | 38.2 s | 0.29 s | 130× | 0.083 s | 459× |
| (50 replications) | `OP(:prodest)` | `prodest, method(op)` | 47.7 s | 0.18 s | 261× | 0.052 s | 910× |
| | `OP(:prodest; attrition = true)` | `prodest, method(op) attrition` | 94.0 s | 0.44 s | 213× | 0.096 s | 978× |
| | `LP(:levpet)` | `levpet` | 23.6 s | 0.15 s | 153× | 0.043 s | 549× |
| | `LP(:prodest)` | `prodest, method(lp)` | 22.7 s | 0.19 s | 119× | 0.056 s | 405× |
| | `ACF(:prodest)` | `prodest, method(lp) acf` | 70.9 s | 0.32 s | 224× | 0.100 s | 710× |
| | `ACF(:acfest)` | `acfest` | 67.9 s | 0.30 s | 229× | 0.089 s | 765× |
| 902,007 | `OP(:opreg)` | `opreg` | 83.4 s | 1.21 s | 69× | 0.80 s | 104× |
| (10 replications) | `OP(:prodest)` | `prodest, method(op)` | 71.3 s | 0.77 s | 92× | 0.51 s | 139× |
| | `OP(:prodest; attrition = true)` | `prodest, method(op) attrition` | 296.5 s | 1.66 s | 178× | 0.98 s | 302× |
| | `LP(:levpet)` | `levpet` | 49.5 s | 0.70 s | 71× | 0.42 s | 117× |
| | `LP(:prodest)` | `prodest, method(lp)` | 72.2 s | 0.92 s | 78× | 0.57 s | 128× |
| | `ACF(:prodest)` | `prodest, method(lp) acf` | 174.8 s | 1.45 s | 121× | 0.75 s | 233× |
| | `ACF(:acfest)` | `acfest` | 138.0 s | 1.33 s | 104× | 0.71 s | 195× |

The largest panel was run with ten replications to keep Stata's time
manageable; at that count the estimate itself is most of Julia's time, and
the gap widens with more replications. All `prodest` commands had
`valueadded`, `acfest` had `va nodum`, and `levpet` takes a single capital
variable, so its specification leaves out age. The ACF rows compare time, not
estimates: Stata ends at a different point from the root reported here (see
"Reproducing the Stata commands"), and `acfest`'s bootstrap does not repeat
the first step. In a new Julia session the package loads in
0.3 seconds and the first estimate on the smallest panel takes 0.1 seconds.

`xtabond2` computes its standard errors analytically, so the comparison for
`BB` is command against command, on capital and labour:

| Rows | Specification | `xtabond2` | ProdEst.jl | Speed-up |
|---|---|---|---|---|
| 9,067 | `BB()` | 0.22 s | 0.0043 s | 52× |
|  | `BB(twostep = true)` | 0.35 s | 0.0050 s | 69× |
|  | `BB(collapse = true)` | 0.043 s | 0.0032 s | 13× |
| 90,504 | `BB()` | 1.2 s | 0.034 s | 35× |
|  | `BB(twostep = true)` | 3.5 s | 0.041 s | 84× |
|  | `BB(collapse = true)` | 0.39 s | 0.031 s | 13× |
| 902,007 | `BB()` | 12 s | 0.34 s | 36× |
|  | `BB(twostep = true)` | 34 s | 0.41 s | 85× |
|  | `BB(collapse = true)` | 3.7 s | 0.30 s | 12× |

`xtabond2` ran with Mata set to favour speed over memory, the faster of its
two modes. Julia's time includes the minimum-distance step, which `xtabond2`
does not have. The coefficients of the dynamic equation differ between the
two by less than 1e-8. These rows too compare time and not estimates: the
benchmark panels lack the input dynamics that identify the equation.

The scripts are in `benchmark`: `make_data.jl` writes the panels,
`stata_bench.do`, `stata_bench_lp.do`, `stata_bench_acf.do` and
`stata_bench_bb.do` time Stata, and `bench.jl` and `bench_bb.jl` time Julia
and print the comparison.

## Tests

`pkg> test ProdEst` runs 1,309 tests in a little over a minute. They cover the panel
index, the polynomial series and the least-squares, probit and logit solvers;
the residual, criterion and Jacobian of the last step against automatic
differentiation; the roots of ACF's moment conditions; and the match with
`opreg`, `levpet`, `acfest`, `prodest`, `markupest` and `xtabond2`. They also check the
analytic variance against numerical derivatives, bootstrap weights against
duplicated firms, and bias and coverage in a Monte Carlo study. For `BB` they
check the minimum-distance step against automatic differentiation and a grid
of ρ, and the estimates against the truth on a panel of 20,000 firms with a
firm effect. For gross output and markups they check the estimates against
the truth on simulated panels, each firm's contribution to the coefficients
against the reported variance for every estimator, the standard errors of
the aggregate markup and of the comparison of two inputs against a bootstrap
that estimates the model again in each replication, and the decomposition
against a case worked by hand. `test/stata` holds the scripts that produced
the Stata fixtures.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | The package |
| `test/runtests.jl` | The test suite |
| `test/fixtures/` | The simulated test panel and the Stata results on it |
| `test/stata/` | The scripts that wrote them: `make_panel.jl` for the panel, and a do-file for each group of Stata commands |
| `benchmark/` | The timing scripts for Julia and Stata, the Monte Carlo study, and their results in `benchmark/results/` |
| `docs/` | The logo, `docs/src/assets/logo.svg`, and `make_logo.jl`, which draws it |

## Citing and licence

ProdEst.jl is released under the MIT licence; see `LICENSE`. In published
work, cite the papers whose estimators you use, listed below, and the
package:

```bibtex
@software{grahed_prodest,
  author  = {Grahed, Anton},
  title   = {{ProdEst.jl}: production functions, productivity and markups in {Julia}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/angrahed/ProdEst.jl}
}
```

The logo draws three isoquants of a Cobb–Douglas technology, with the Julia
dots at the input mixes a firm that minimises cost would choose; the dotted
ray is its expansion path.

## References

- Ackerberg, D. A., K. Caves and G. Frazer (2015). Identification properties of recent production function estimators. *Econometrica* 83(6), 2411–2451.
- Arellano, M. and S. Bond (1991). Some tests of specification for panel data: Monte Carlo evidence and an application to employment equations. *Review of Economic Studies* 58(2), 277–297.
- Arellano, M. and O. Bover (1995). Another look at the instrumental variable estimation of error-components models. *Journal of Econometrics* 68(1), 29–51.
- Ackerberg, D., X. Chen and J. Hahn (2012). A practical asymptotic variance estimator for two-step semiparametric estimators. *Review of Economics and Statistics* 94(2), 481–498.
- Blundell, R. and S. Bond (1998). Initial conditions and moment restrictions in dynamic panel data models. *Journal of Econometrics* 87(1), 115–143.
- Blundell, R. and S. Bond (2000). GMM estimation with persistent panel data: an application to production functions. *Econometric Reviews* 19(3), 321–340.
- Bond, S. and M. Söderbom (2005). Adjustment costs and the identification of Cobb Douglas production functions. Working Paper W05/04, Institute for Fiscal Studies.
- Bond, S., A. Hashemi, G. Kaplan and P. Zoch (2021). Some unpleasant markup arithmetic: production function elasticities and their estimation from production data. *Journal of Monetary Economics* 121, 1–14.
- De Loecker, J., J. Eeckhout and G. Unger (2020). The rise of market power and the macroeconomic implications. *Quarterly Journal of Economics* 135(2), 561–644.
- De Loecker, J. and P. T. Scott (2016). Estimating market power: evidence from the US brewing industry. Working Paper 22957, National Bureau of Economic Research.
- De Loecker, J. and F. Warzynski (2012). Markups and firm-level export status. *American Economic Review* 102(6), 2437–2471.
- De Ridder, M., B. Grassi and G. Morzenti (2026). The hitchhiker's guide to markup estimation: assessing estimates from financial data. *Econometrica* 94(1), 137–168.
- Dennis, J. E., D. M. Gay and R. E. Welsch (1981). An adaptive nonlinear least-squares algorithm. *ACM Transactions on Mathematical Software* 7(3), 348–368.
- Edmond, C., V. Midrigan and D. Y. Xu (2023). How costly are markups? *Journal of Political Economy* 131(7), 1619–1675.
- Gandhi, A., S. Navarro and D. A. Rivers (2020). On the identification of gross output production functions. *Journal of Political Economy* 128(8), 2973–3016.
- Haltiwanger, J. (1997). Measuring and analyzing aggregate fluctuations: the importance of building from microeconomic evidence. *Federal Reserve Bank of St. Louis Review* 79(3), 55–78.
- Kim, K. il, Y. Luo and Y. Su (2019). A robust approach to estimating production functions: replication of the ACF procedure. *Journal of Applied Econometrics* 34(4), 612–619.
- Levinsohn, J. and A. Petrin (2003). Estimating production functions using inputs to control for unobservables. *Review of Economic Studies* 70(2), 317–341.
- Manjón, M. and J. Mañez (2016). Production function estimation in Stata using the Ackerberg–Caves–Frazer method. *Stata Journal* 16(4).
- Olley, G. S. and A. Pakes (1996). The dynamics of productivity in the telecommunications equipment industry. *Econometrica* 64(6), 1263–1297.
- Petrin, A., B. P. Poi and J. Levinsohn (2004). Production function estimation in Stata using inputs to control for unobservables. *Stata Journal* 4(2), 113–123.
- Raval, D. (2023). Testing the production approach to markup estimation. *Review of Economic Studies* 90(5), 2592–2611.
- Roodman, D. (2009a). How to do xtabond2: an introduction to difference and system GMM in Stata. *Stata Journal* 9(1), 86–136.
- Roodman, D. (2009b). A note on the theme of too many instruments. *Oxford Bulletin of Economics and Statistics* 71(1), 135–158.
- Rovigatti, G. (2020). MARKUPEST: Stata module for markup estimation via micro and macro approaches. Statistical Software Components S458820, Boston College.
- Rovigatti, G. and V. Mollisi (2018). Theory and practice of total-factor productivity estimation: the control function approach using Stata. *Stata Journal* 18(3), 618–662.
- Windmeijer, F. (2005). A finite sample correction for the variance of linear efficient two-step GMM estimators. *Journal of Econometrics* 126(1), 25–51.
- Yeh, C., C. Macaluso and B. Hershbein (2022). Monopsony in the US labor market. *American Economic Review* 112(7), 2099–2138.
- Yasar, M., R. Raciborski and B. Poi (2008). Production function estimation in Stata using the Olley and Pakes method. *Stata Journal* 8(2), 221–231.
