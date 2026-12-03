# The panel behind the Stata fixtures. Run from this directory, before make_fixtures.do:
#   julia --project=../.. make_panel.jl
# Writes ../fixtures/panel.csv: firms that exit, age as a second state variable, a control,
# investment (missing in some rows) and materials as proxies, and gaps in some firms' histories.
# The last four columns are a gross-output panel for the same firms, with the same capital: output
# q, labour lg with a persistent shock, materials mg that are an input, and their price pm.
using ProdEst, Random, Printf

setup = (; firms = 600, periods = 9, seed = 20261127, exit = true, age = true, βa = -0.01, missing_proxy = 0.06)
d = simulate_panel(; setup...)
g = simulate_panel(; setup..., β0 = 1.5, βl = 0.3, βk = 0.2, βm = 0.5, σm = 0.3, ρl = 0.5)
(g.id, g.year, g.k) == (d.id, d.year, d.k) || error("the two panels differ in their firms or their capital")
rng = Xoshiro(7)
n = length(d.y)
x = [Float64((id % 3 == 0) + (rand(rng) < 0.2)) for id in d.id]       # a control that shifts output
y = d.y .+ 0.15 .* x
keep = [rand(rng) > 0.03 for _ in 1:n]                                 # dropped rows leave gaps

open(joinpath(@__DIR__, "..", "fixtures", "panel.csv"), "w") do io
    println(io, "id,year,y,l,k,age,i,exit,x,m,q,lg,mg,pm")
    for r in 1:n
        keep[r] || continue
        inv = ismissing(d.i[r]) ? "" : @sprintf("%.17g", d.i[r])
        @printf(io, "%d,%d,%.17g,%.17g,%.17g,%d,%s,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n", d.id[r], d.year[r], y[r],
                d.l[r], d.k[r], d.age[r], inv, d.exit[r], x[r], d.m[r], g.y[r], g.l[r], g.m[r], g.pm[r])
    end
end
